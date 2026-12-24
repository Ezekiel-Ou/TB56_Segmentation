"""Plan, train, infer and compare the TB56 E0–E3 experiments."""
import argparse
import os
from pathlib import Path
from pickle import UnpicklingError
import random
import subprocess
import sys
from uuid import uuid4

import numpy as np
import SimpleITK as sitk

from prepare_tb56 import (
    DATASET, DEFAULT_RELEASE, LABELS, check_geometry, label_counts, normalize_image,
    read_json, save_image_atomic, write_json,
)
from experiment_config import (
    TRAINERS, RARE_PATCH_FRACTION, TOPOLOGY_WEIGHT, SKELETON_ITERATIONS,
    TOPOLOGY_CLASSES_PER_PATCH, TOPOLOGY_ROI_MARGIN, CONFIDENCE_THRESHOLD, training_profiles,
)


CONFIG = "3d_fullres"
PLANS = "nnUNetPlans"


def nnunet_environment(run, raw="raw", results="results"):
    return {
        "nnUNet_raw": str(run / raw),
        "nnUNet_preprocessed": str(run / "preprocessed"),
        "nnUNet_results": str(run / results),
    }


def nnunet_command(command, *args, env):
    executable = Path(sys.executable).parent / command
    subprocess.run([str(executable), *args], env={**os.environ, **env}, check=True)


def preprocess(run, processes, gpu_memory_target=None):
    # The planner sees only training cases. The generated plans then transform the
    # entire fold so nnU-Net can evaluate its held-out patients without replanning.
    memory_options = [] if gpu_memory_target is None else ["-gpu_memory_target", str(gpu_memory_target)]
    nnunet_command("nnUNetv2_plan_and_preprocess", "-d", "56", "--no_pp",
                   "-npfp", str(processes), "--verify_dataset_integrity",
                   *memory_options,
                   env=nnunet_environment(run, raw="planning_raw"))
    plans_path = run / "preprocessed" / DATASET / f"{PLANS}.json"
    plans = read_json(plans_path)
    # Explicitly use nearest-neighbor interpolation for the anatomical label map.
    plans["configurations"][CONFIG]["resampling_fn_seg_kwargs"]["order"] = 0
    plans["configurations"][CONFIG]["resampling_fn_seg_kwargs"]["order_z"] = 0
    write_json(plans_path, plans)
    write_json(plans_path.parent / "dataset.json", read_json(run / "raw" / DATASET / "dataset.json"))
    nnunet_command("nnUNetv2_preprocess", "-d", "56", "-c", CONFIG, "-np", str(processes),
                   env=nnunet_environment(run))


def trainer_folder(run, results="results", experiment="e0"):
    return run / results / DATASET / f"{TRAINERS[experiment]}__{PLANS}__{CONFIG}"


def trainer_class(experiment):
    # Import only after nnU-Net environment variables have been configured.
    from tb56_trainers import nnUNetTrainerNoMirroring, TB56RareTrainer, TB56TopologyTrainer

    return {"e0": nnUNetTrainerNoMirroring, "e1": TB56RareTrainer,
            "e2": TB56TopologyTrainer}[experiment]


def fold_manifest(path, settings):
    manifest = read_json(path)
    split = manifest["splits"][settings["fold"]]
    if any(set(split[key]) != set(settings[key]) for key in ("train", "val")):
        raise ValueError("Manifest does not match the prepared patient fold")
    return manifest


def experiment_settings(experiment, manifest, settings):
    profiles = training_profiles(manifest, settings["train"])
    if experiment == "e1":
        return {"rare_labels": {mod: item["rare_labels"] for mod, item in profiles.items()},
                "rare_patch_fraction": RARE_PATCH_FRACTION}
    if experiment == "e2":
        return {"topology_labels": sorted({label for item in profiles.values()
                                           for label in item["thin_labels"]}),
                "topology_labels_by_modality": {mod: item["thin_labels"] for mod, item in profiles.items()},
                "topology_weight": TOPOLOGY_WEIGHT, "skeleton_iterations": SKELETON_ITERATIONS,
                "classes_per_patch": TOPOLOGY_CLASSES_PER_PATCH, "roi_margin": TOPOLOGY_ROI_MARGIN}
    return {}


def export_training_artifacts(folder, fold, experiment, history, *, smoke=False):
    from plot_results import plot_training, write_training_history

    rows = write_training_history(history, folder / "training_history.csv")
    title = f"{experiment.upper()} · Fold {fold}"
    if smoke:
        title += " · Smoke test"
    plot_training(rows, folder / "figures", title)


def plot_checkpoint_training(run, fold, experiment, results):
    import torch

    folder = trainer_folder(run, results, experiment) / f"fold_{fold}"
    checkpoints = []
    for name in ("checkpoint_final.pth", "checkpoint_latest.pth", "checkpoint_best.pth"):
        path = folder / name
        try:
            checkpoints.append((path.stat().st_mtime_ns, path))
        except FileNotFoundError:
            continue
    if not checkpoints:
        raise ValueError(f"No training checkpoint saved yet in {folder}")

    for _, path in sorted(checkpoints, reverse=True):
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        except (EOFError, OSError, RuntimeError, UnpicklingError) as error:
            print(f"Could not read {path.name}: {error}. Trying the next checkpoint.", file=sys.stderr)
            continue
        history = checkpoint["logging"]
        epoch = checkpoint["current_epoch"]
        del checkpoint
        print(f"Plotting {path.name} after {epoch} epochs")
        export_training_artifacts(folder / "training_snapshot", fold, experiment, history,
                                  smoke=results == "smoke_results")
        return
    raise ValueError(f"No readable training checkpoint in {folder}; retry after checkpoint saving finishes")


def prepare_extension_run(run, source):
    source = source.resolve()
    if run == source:
        raise ValueError("Use a separate --run directory when extending a completed training")
    settings = read_json(source / "baseline.json")
    for name in ("raw", "preprocessed"):
        if not (source / name).is_dir():
            raise ValueError(f"Missing source data directory: {source / name}")
        destination = run / name
        if (destination.exists() or destination.is_symlink()) and destination.resolve() != (source / name).resolve():
            raise ValueError(f"Extension must reuse the source data: {destination}")
    settings_path = run / "baseline.json"
    if settings_path.exists() and read_json(settings_path) != settings:
        raise ValueError("Extension run belongs to a different patient fold or preprocessing configuration")
    write_json(settings_path, settings)
    for name in ("raw", "preprocessed"):
        destination = run / name
        if not destination.exists():
            destination.symlink_to((source / name).resolve(), target_is_directory=True)


def train(run, settings, args):
    splits_path = run / "preprocessed" / DATASET / "splits_final.json"
    split = read_json(splits_path)[settings["fold"]]
    if any(split[key] != settings[key] for key in ("train", "val")):
        raise ValueError(f"Patient split changed since fold preparation: {splits_path}")
    results = "smoke_results" if args.smoke_steps else "results"
    folder = trainer_folder(run, results, args.experiment) / f"fold_{settings['fold']}"
    training_file = folder / "tb56_training.json"
    training = {"epochs": 1 if args.smoke_steps else args.epochs,
                "seed": args.seed, "smoke_steps": args.smoke_steps}
    if args.experiment != "e0":
        manifest = fold_manifest(args.manifest, settings)
        training["method"] = experiment_settings(args.experiment, manifest, settings)
    source_checkpoint = None
    if args.extend_from is not None:
        source = args.extend_from.resolve()
        source_folder = trainer_folder(source, experiment=args.experiment) / f"fold_{settings['fold']}"
        source_training = read_json(source_folder / "tb56_training.json")
        source_epochs = source_training["epochs"]
        if args.smoke_steps or source_training.get("smoke_steps") or not 0 < source_epochs < args.epochs:
            raise ValueError("Extension requires a completed formal training with fewer epochs than the new target")
        if any(source_training.get(key) != training.get(key) for key in ("seed", "method")):
            raise ValueError("Extension requires the same seed, experiment and training method")
        source_checkpoint = source_folder / "checkpoint_final.pth"
        if not source_checkpoint.is_file():
            raise ValueError(f"Missing completed source checkpoint: {source_checkpoint}")
        training["extension"] = {
            "source_run": os.path.relpath(source, run),
            "source_epochs": source_epochs,
            "restart_lr": args.extension_lr if args.extension_lr is not None else 1e-3,
        }
    if args.resume:
        if not training_file.exists() or read_json(training_file) != training:
            raise ValueError("Resume requires the original epochs, seed and smoke settings")
        if (folder / "checkpoint_final.pth").exists():
            os.environ.setdefault("MPLCONFIGDIR", str(run / ".matplotlib"))
            import torch

            checkpoint = torch.load(folder / "checkpoint_final.pth", map_location="cpu",
                                    weights_only=False)
            export_training_artifacts(folder, settings["fold"], args.experiment, checkpoint["logging"],
                                      smoke=bool(args.smoke_steps))
            print(f"Training already complete: {folder / 'checkpoint_final.pth'}")
            return
        if not any(folder.glob("checkpoint_*.pth")) and source_checkpoint is None:
            raise ValueError(f"No checkpoint to resume in {folder}")
    elif any(folder.glob("checkpoint_*.pth")):
        raise ValueError(f"{folder} already contains a checkpoint. Use --resume to continue.")

    os.environ.update(nnunet_environment(run, results=results))
    os.environ["nnUNet_n_proc_DA"] = str(args.workers)
    os.environ.setdefault("nnUNet_compile", "false")
    os.environ.setdefault("MPLCONFIGDIR", str(run / ".matplotlib"))
    import torch
    from nnunetv2.run.run_training import maybe_load_checkpoint

    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use a CUDA training host or --device cpu for a smoke run.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    directory = run / "preprocessed" / DATASET
    trainer = trainer_class(args.experiment)(
        plans=read_json(directory / f"{PLANS}.json"), configuration=CONFIG,
        fold=settings["fold"], dataset_json=read_json(directory / "dataset.json"),
        device=torch.device(args.device),
    )
    if args.experiment == "e1":
        trainer.rare_labels = training["method"]["rare_labels"]
    elif args.experiment == "e2":
        trainer.topology_labels = training["method"]["topology_labels"]
    trainer.num_epochs = training["epochs"]
    if source_checkpoint is not None:
        # nnU-Net's polynomial scheduler uses the absolute epoch counter. Scale
        # its initial rate so it starts at restart_lr on the first added epoch
        # and decays over the remaining epochs, including on subsequent resumes.
        extension = training["extension"]
        remaining_fraction = (trainer.num_epochs - extension["source_epochs"]) / trainer.num_epochs
        trainer.initial_lr = extension["restart_lr"] / remaining_fraction ** 0.9
    if args.smoke_steps:
        trainer.num_iterations_per_epoch = args.smoke_steps
        trainer.num_val_iterations_per_epoch = min(args.smoke_steps, 5)
    if source_checkpoint is not None and not any(folder.glob("checkpoint_*.pth")):
        checkpoint = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
        if checkpoint["current_epoch"] != training["extension"]["source_epochs"]:
            raise ValueError("Source checkpoint epoch does not match the completed training budget")
        if checkpoint["trainer_name"] != trainer.__class__.__name__ or checkpoint["init_args"]["fold"] != settings["fold"]:
            raise ValueError("Source checkpoint belongs to a different trainer or fold")
        del checkpoint
        # nnU-Net v2.6.2's load_checkpoint expects a filename in practice,
        # even though its signature also advertises an in-memory dictionary.
        trainer.load_checkpoint(str(source_checkpoint))
        # The original run retains its best checkpoint. Select a new best only
        # among the added epochs, while retaining the original training history.
        trainer._best_ema = None
    else:
        maybe_load_checkpoint(trainer, args.resume, False)
    write_json(training_file, training)

    def export_progress():
        export_training_artifacts(folder, settings["fold"], args.experiment, trainer.logger.get_checkpoint(),
                                  smoke=bool(args.smoke_steps))

    original_epoch_end = trainer.on_epoch_end
    first_epoch = trainer.current_epoch + 1

    def on_epoch_end():
        original_epoch_end()
        epoch = trainer.current_epoch
        if epoch < trainer.num_epochs and (epoch == first_epoch or epoch % trainer.save_every == 0):
            try:
                export_progress()
            except (OSError, ValueError) as error:
                trainer.print_to_log_file(f"Could not export training figures at epoch {epoch}: {error}")

    trainer.on_epoch_end = on_epoch_end
    trainer.run_training()
    print(f"Checkpoint: {folder / 'checkpoint_final.pth'}")
    export_progress()


def load_predictor(run, fold, args):
    os.environ.update(nnunet_environment(run, results=args.results))
    os.environ.setdefault("nnUNet_compile", "false")
    os.environ.setdefault("MPLCONFIGDIR", str(run / ".matplotlib"))
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. For CPU inference use --device cpu.")
    folder = trainer_folder(run, args.results, args.experiment)
    if not (folder / f"fold_{fold}" / args.checkpoint).is_file():
        raise ValueError(f"Missing {args.checkpoint} in {folder / f'fold_{fold}'}")

    from inference import initialize_predictor

    predictor = nnUNetPredictor(use_mirroring=False, perform_everything_on_device=False,
                              device=torch.device(args.device))
    initialize_predictor(predictor, folder, fold, args.checkpoint, trainer_class(args.experiment))
    return predictor


def predict(predictor, image_path, output, modality, stats, confidence_path=None):
    if not output.name.endswith((".nii.gz", ".mha")):
        raise ValueError("Prediction output must end in .nii.gz or .mha")
    if image_path.resolve() == output.resolve():
        raise ValueError("Prediction output must be different from the input image")
    if confidence_path is not None:
        if not confidence_path.name.endswith((".nii.gz", ".mha")):
            raise ValueError("Confidence output must end in .nii.gz or .mha")
        if confidence_path.resolve() in (image_path.resolve(), output.resolve()):
            raise ValueError("Confidence output must have a separate path")
    from inference import predict_volume

    source = sitk.ReadImage(str(image_path))
    image = normalize_image(source, modality, stats)
    segmentation, confidence = predict_volume(
        predictor, sitk.GetArrayFromImage(image), image.GetSpacing()[::-1],
        LABELS[modality], confidence=confidence_path is not None,
    )
    mask = sitk.GetImageFromArray(segmentation.astype(np.uint8, copy=False))
    mask.CopyInformation(image)
    orientation = sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(source.GetDirection())
    mask = sitk.DICOMOrient(mask, orientation)
    check_geometry(source, mask, image_path.name)
    # Restore the exact original metadata after orientation round-trip.
    mask.CopyInformation(source)
    label_counts(mask, modality, image_path.name)
    save_image_atomic(mask, output)
    if confidence is not None:
        strength = sitk.GetImageFromArray(confidence)
        strength.CopyInformation(image)
        strength = sitk.DICOMOrient(strength, orientation)
        check_geometry(source, strength, image_path.name)
        strength.CopyInformation(source)
        save_image_atomic(strength, confidence_path)
    print(output, flush=True)


def dice_for_case(prediction_path, truth_path, case):
    from evaluation import evaluate_case

    row = evaluate_case(prediction_path, truth_path, case, topology=False)
    return {key: row[key] for key in ("case", "modality", "dice", "by_label")}


def score(fold_cases, release, predictions, manifest, profiles, fold, topology=True):
    from evaluation import evaluate_case, summarize

    metadata_path = predictions / "tb56_prediction.json"
    metadata = read_json(metadata_path) if metadata_path.exists() else {}
    case_ids = sorted(case["id"] for case in fold_cases)
    if metadata and (not metadata.get("complete") or metadata["fold"] != fold
                     or sorted(metadata["cases"]) != case_ids):
        raise ValueError("Predictions are incomplete or belong to a different fold")
    cases = []
    for case in fold_cases:
        cases.append(evaluate_case(
            predictions / f"{case['id']}.nii.gz", release / case["mask"], case,
            rare_labels=profiles[case["modality"]]["rare_labels"], topology=topology,
        ))
        print(f"Scored {case['id']}", flush=True)
    groups = {}
    for group in ("all", "ct", "mr"):
        values = [case["dice"] for case in cases if group in ("all", case["modality"])]
        groups[group] = {"scans": len(values), "mean_dice": float(np.mean(values)) if values else None}
    report = predictions / "local_dice.json"
    write_json(report, {"summary": groups, "cases": cases})
    print(f"Local Dice: {groups}\n{report}")
    write_json(predictions / "local_metrics.json", {
        "fold": fold, "prediction": metadata, "topology": topology,
        "rare_labels": {mod: item["rare_labels"] for mod, item in profiles.items()},
        "summary": summarize(cases), "cases": cases,
    })
    from plot_results import plot_validation

    title = "Smoke-test validation" if metadata.get("smoke") or predictions.name.startswith("smoke_") else "Held-out validation"
    if metadata.get("experiment"):
        title = f"{metadata['experiment'].upper()} · {title}"
    plot_validation(cases, manifest, predictions / "figures", title)


def predictions_folder(run, experiment, results):
    prefix = "smoke_predictions" if results == "smoke_results" else "predictions"
    return run / (prefix if experiment == "e0" else f"{prefix}_{experiment}")


def postprocess_fold(cases, settings, profiles, source, output, cutoff, experiment, results):
    from postprocess import process_file

    if source.resolve() == output.resolve():
        raise ValueError("E3 predictions must be stored in a separate directory")
    metadata_path = source / "tb56_prediction.json"
    metadata = read_json(metadata_path) if metadata_path.is_file() else {}
    ids = sorted(case["id"] for case in cases)
    if metadata and (not metadata.get("complete") or metadata["fold"] != settings["fold"]
                     or sorted(metadata["cases"]) != ids or metadata["experiment"] == "e3"
                     or not metadata.get("confidence")):
        raise ValueError("Source predictions are incomplete or not from this held-out model")
    provenance = {
        "experiment": "e3", "source_experiment": metadata.get("experiment", experiment),
        "source_checkpoint": metadata.get("checkpoint"),
        "prediction_id": uuid4().hex, "source_prediction_id": metadata.get("prediction_id"),
        "training": metadata.get("training"),
        "smoke": metadata.get("smoke", results == "smoke_results"),
        "fold": settings["fold"], "cases": ids, "complete": False,
        "confidence_threshold": cutoff,
        "component_threshold_mm3": {mod: item["component_threshold_mm3"]
                                    for mod, item in profiles.items()},
    }
    # Check all required inputs up front before modifying the E3 output.
    for case_id in ids:
        for path in (source / f"{case_id}.nii.gz", source / "confidence" / f"{case_id}.mha"):
            if not path.is_file():
                raise ValueError(f"Missing {path}; run predict-fold with confidence enabled")
    write_json(output / "tb56_prediction.json", provenance)
    report = {}
    for case in cases:
        case_id, modality = case["id"], case["modality"]
        report[case_id] = process_file(
            source / f"{case_id}.nii.gz", source / "confidence" / f"{case_id}.mha",
            output / f"{case_id}.nii.gz", modality,
            profiles[modality]["component_threshold_mm3"], cutoff,
        )
    write_json(output / "postprocess_report.json", report)
    provenance["complete"] = True
    write_json(output / "tb56_prediction.json", provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/e0-fold0"))
    parser.add_argument("--experiment", choices=TRAINERS, default="e0",
                        help="Select E0, E1 or E2 model; E3 uses postprocess-fold")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("preprocess")
    plan.add_argument("--processes", type=int, default=1)
    plan.add_argument("--gpu-memory-target", type=float,
                      help="Optional nnU-Net planning target in GB; keep it fixed across experiments")
    training = commands.add_parser("train")
    training.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cuda")
    training.add_argument("--epochs", type=int, default=1000)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--workers", type=int, default=2)
    training.add_argument("--resume", action="store_true")
    training.add_argument("--extend-from", type=Path,
                          help="Continue from the completed checkpoint in another prepared run")
    training.add_argument("--extension-lr", type=float,
                          help="Learning rate at the first added epoch (default: 0.001)")
    training.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    training.add_argument("--smoke-steps", type=int, default=0,
                          help="Run one short epoch and write separate smoke_results checkpoints")
    training_plot = commands.add_parser("plot-training", help="Export figures from a saved training checkpoint")
    training_plot.add_argument("--results", choices=["results", "smoke_results"], default="results")
    single = commands.add_parser("predict")
    single.add_argument("image", type=Path)
    single.add_argument("output", type=Path)
    single.add_argument("--modality", choices=LABELS, required=True)
    single.add_argument("--confidence", type=Path, help="Optional native-space top-1 probability image")
    batch = commands.add_parser("predict-fold")
    batch.add_argument("--skip-confidence", action="store_true",
                       help="Save only labels; E3 requires the default confidence output")
    evaluation = commands.add_parser("score-fold")
    evaluation.add_argument("--dice-only", action="store_true",
                            help="Skip potentially slow centerline, HD95 and component metrics")
    postprocess = commands.add_parser("postprocess-fold")
    postprocess.add_argument("--output", type=Path)
    postprocess.add_argument("--confidence-threshold", type=float, default=CONFIDENCE_THRESHOLD)
    individual = commands.add_parser("postprocess")
    individual.add_argument("prediction", type=Path)
    individual.add_argument("confidence", type=Path)
    individual.add_argument("output", type=Path)
    individual.add_argument("--modality", choices=LABELS, required=True)
    individual.add_argument("--confidence-threshold", type=float, default=CONFIDENCE_THRESHOLD)
    individual.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    for command in (batch, evaluation):
        command.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    for command in (batch, evaluation, postprocess):
        command.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
        command.add_argument("--predictions", type=Path)
        command.add_argument("--results", choices=["results", "smoke_results"], default="results")
    for command in (single, batch):
        command.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cuda")
        command.add_argument("--checkpoint", choices=["checkpoint_final.pth", "checkpoint_best.pth"],
                             default="checkpoint_final.pth")
    single.add_argument("--results", choices=["results", "smoke_results"], default="results")

    args = parser.parse_args()
    try:
        run = args.run.resolve()
        if args.command == "train":
            if args.extension_lr is not None and (args.extend_from is None or not np.isfinite(args.extension_lr)
                                                  or args.extension_lr <= 0):
                raise ValueError("--extension-lr requires --extend-from and a positive finite learning rate")
            if args.extend_from is not None:
                prepare_extension_run(run, args.extend_from)
        settings = read_json(run / "baseline.json")
        if args.command == "preprocess":
            if args.processes < 1:
                raise ValueError("--processes must be positive")
            if args.gpu_memory_target is not None and (
                not np.isfinite(args.gpu_memory_target) or args.gpu_memory_target <= 0
            ):
                raise ValueError("--gpu-memory-target must be positive and finite")
            preprocess(run, args.processes, args.gpu_memory_target)
        elif args.command == "train":
            if args.epochs < 1 or args.workers < 0 or args.smoke_steps < 0:
                raise ValueError("Invalid training schedule")
            train(run, settings, args)
        elif args.command == "plot-training":
            os.environ.setdefault("MPLCONFIGDIR", str(run / ".matplotlib"))
            plot_checkpoint_training(run, settings["fold"], args.experiment, args.results)
        elif args.command == "predict":
            predictor = load_predictor(run, settings["fold"], args)
            predict(predictor, args.image, args.output, args.modality, settings["ct_intensity"],
                    args.confidence)
        elif args.command == "postprocess":
            from postprocess import process_file

            manifest = fold_manifest(args.manifest, settings)
            profiles = training_profiles(manifest, settings["train"])
            process_file(args.prediction, args.confidence, args.output, args.modality,
                         profiles[args.modality]["component_threshold_mm3"], args.confidence_threshold)
        else:
            validation_ids = set(settings["val"])
            manifest = fold_manifest(args.manifest, settings)
            cases = [case for case in manifest["cases"] if case["id"] in validation_ids]
            if {case["id"] for case in cases} != validation_ids:
                raise ValueError("Manifest and the run's held-out case IDs differ")
            outputs = args.predictions or predictions_folder(run, args.experiment, args.results)
            if args.command == "score-fold":
                profiles = training_profiles(manifest, settings["train"])
                score(cases, args.release, outputs, manifest, profiles, settings["fold"],
                      topology=not args.dice_only)
            elif args.command == "postprocess-fold":
                profiles = training_profiles(manifest, settings["train"])
                destination = args.output or predictions_folder(
                    run, f"e3_from_{args.experiment}", args.results
                )
                postprocess_fold(cases, settings, profiles, outputs, destination,
                                 args.confidence_threshold, args.experiment, args.results)
            else:
                predictor = load_predictor(run, settings["fold"], args)
                training_path = trainer_folder(run, args.results, args.experiment) / (
                    f"fold_{settings['fold']}"
                ) / "tb56_training.json"
                training = read_json(training_path) if training_path.is_file() else None
                metadata = {
                    "experiment": args.experiment, "fold": settings["fold"],
                    "prediction_id": uuid4().hex,
                    "training": training,
                    "checkpoint": args.checkpoint, "smoke": args.results == "smoke_results",
                    "cases": sorted(validation_ids), "confidence": not args.skip_confidence,
                    "complete": False,
                }
                write_json(outputs / "tb56_prediction.json", metadata)
                for case in cases:
                    confidence = None if args.skip_confidence else outputs / "confidence" / f"{case['id']}.mha"
                    predict(predictor, args.release / case["image"], outputs / f"{case['id']}.nii.gz",
                            case["modality"], settings["ct_intensity"], confidence)
                metadata["complete"] = True
                write_json(outputs / "tb56_prediction.json", metadata)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
