"""Render TB56 figures from the data manifest, epoch history and held-out predictions."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import SimpleITK as sitk

from prepare_tb56 import DEFAULT_RELEASE, LABELS, check_geometry, read_json


MODALITIES = {"ct": ("CTA", "#28679b"), "mr": ("MRA", "#b65420")}
PLANES = {"axial": 0, "coronal": 1, "sagittal": 2}
PRESENTATION = Path("runs/presentation")


def save_figure(figure, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        destination = output.with_suffix(f".{extension}")
        figure.savefig(destination, dpi=220, facecolor="white")
        print(destination)
    plt.close(figure)


def save_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def write_training_history(history, output):
    keys = ("train_losses", "val_losses", "mean_fg_dice", "ema_fg_dice", "lrs",
            "epoch_start_timestamps", "epoch_end_timestamps")
    completed = min(len(history[key]) for key in keys)
    if not completed:
        raise ValueError("No complete epoch available for export")
    rows = [
        {
            "epoch": index + 1,
            "train_loss": float(history["train_losses"][index]),
            "validation_loss": float(history["val_losses"][index]),
            "patch_pseudo_dice": float(history["mean_fg_dice"][index]),
            "patch_pseudo_dice_ema": float(history["ema_fg_dice"][index]),
            "learning_rate": float(history["lrs"][index]),
            "epoch_seconds": float(
                history["epoch_end_timestamps"][index] - history["epoch_start_timestamps"][index]
            ),
        }
        for index in range(completed)
    ]
    save_table(output, rows)
    return rows


def set_epoch_axis(axis, epoch):
    axis.set_xlabel("Epoch")
    if len(epoch) <= 12:
        axis.set_xticks(epoch)
        axis.set_xlim(min(epoch) - 0.25, max(epoch) + 0.25)
    else:
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(axis="y", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)


@plt.style.context("default")
def plot_training(rows, output, title):
    if not rows:
        raise ValueError("Training history has no complete epochs")
    epoch = [int(row["epoch"]) for row in rows]
    marker = "." if len(epoch) <= 30 else None

    fig, axis = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for key, label, color in [
        ("train_loss", "Training", "#28679b"), ("validation_loss", "Validation patches", "#b65420")
    ]:
        axis.plot(epoch, [float(row[key]) for row in rows], marker=marker, lw=2, label=label, color=color)
    axis.set(title=f"{title} | Loss by epoch", ylabel="Total loss")
    set_epoch_axis(axis, epoch)
    axis.legend(frameon=False)
    save_figure(fig, output / "loss_vs_epoch")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    fig.suptitle(f"{title} | Training diagnostics")
    for key, name, label, axis in [
        ("patch_pseudo_dice", "Validation patches", "Pseudo Dice", axes[0]),
        ("learning_rate", "Learning rate", "Learning rate", axes[1]),
        ("epoch_seconds", "Training time", "Seconds per epoch", axes[2]),
    ]:
        axis.plot(epoch, [float(row[key]) for row in rows], marker=marker, color="#28679b", lw=2)
        axis.set(title=name, ylabel=label)
        set_epoch_axis(axis, epoch)
    axes[0].plot(epoch, [float(row["patch_pseudo_dice_ema"]) for row in rows],
                 color="#b65420", linestyle="--", marker=marker, label="Moving average")
    axes[0].set_ylim(0, 1.03)
    axes[0].legend(loc="lower right", frameon=False, fontsize=9)
    save_figure(fig, output / "training_diagnostics")


def label_names(labels):
    return [name for name, index in sorted(labels.items(), key=lambda item: item[1]) if index]


def profile_figure(values, names, output, title, ylabel, top, bars=False):
    figure, axes = plt.subplots(2, 1, figsize=(15, 7.2), layout="constrained")
    figure.suptitle(title, fontsize=16)
    for axis, indices in zip(axes, np.array_split(np.arange(len(names)), 2)):
        positions = np.arange(len(indices))
        for offset, (modality, (label, color)) in zip((-0.18, 0.18), MODALITIES.items()):
            group = values[modality][indices]
            if bars:
                axis.bar(positions + offset, group, width=0.34, color=color, label=label)
            else:
                axis.scatter(positions + offset, group, s=26, color=color, label=label, zorder=3)
        axis.set_xticks(positions, [names[index] for index in indices], rotation=50, ha="right", fontsize=9)
        axis.set(xlim=(-0.55, len(indices) - 0.45), ylim=(0, top), ylabel=ylabel)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper right", frameon=False, ncol=2)
    caption = ("TB56 vein and sinus labels apply to CTA. External carotid labels apply to MRA."
               if bars else "A missing point indicates no applicable scored scans.")
    axes[-1].set_xlabel(caption, labelpad=5, fontsize=9)
    save_figure(figure, output)


def plot_dataset(manifest, output):
    names = label_names(manifest["labels"])
    cases = manifest["cases"]
    counts = {
        modality: np.count_nonzero([case["voxel_counts"][1:] for case in cases
                                    if case["modality"] == modality], axis=0)
        for modality in MODALITIES
    }
    patients = {case["patient_id"] for case in cases}
    modalities = ", ".join(f"{sum(case['modality'] == key for case in cases)} {label}"
                           for key, (label, _) in MODALITIES.items())
    title = f"TB56 ground-truth class coverage | {len(patients)} patients, {modalities}"
    maximum = max(sum(case["modality"] == key for case in cases) for key in MODALITIES)
    profile_figure(counts, names, output / "dataset_class_coverage", title,
                   "Scans with class present", maximum * 1.12, bars=True)
    save_table(output / "dataset_class_coverage.csv", [
        {
            "label_id": index + 1, "vessel": name,
            "cta_present": counts["ct"][index] if index + 1 in LABELS["ct"] else "",
            "mra_present": counts["mr"][index] if index + 1 in LABELS["mr"] else "",
        }
        for index, name in enumerate(names)
    ])


def plot_validation(cases, manifest, output, title="Held-out validation"):
    if not cases:
        raise ValueError("No held-out case scores found")
    names = label_names(manifest["labels"])
    manifest_cases = {case["id"]: case for case in manifest["cases"]}
    subjects = {}
    seen = set()
    rows = []
    for case in cases:
        case_id, modality = case["case"], case["modality"]
        if case_id in seen:
            raise ValueError(f"Duplicate validation score for {case_id}; combine disjoint folds only")
        if case_id not in manifest_cases or manifest_cases[case_id]["modality"] != modality:
            raise ValueError(f"Score case or modality does not match the manifest: {case_id}")
        seen.add(case_id)
        patient = manifest_cases[case_id]["patient_id"]
        subjects.setdefault(patient, {})[modality] = case["dice"]
        rows.append({"case": case_id, "patient_id": patient, "modality": modality, "dice": case["dice"]})

    figure, axis = plt.subplots(figsize=(7, 4.8), layout="constrained")
    for jitter, scores in zip(np.linspace(-0.10, 0.10, len(subjects)), subjects.values()):
        if set(scores) == set(MODALITIES):
            axis.plot([jitter, 1 + jitter], [scores["ct"], scores["mr"]], color="#a9b4bc", alpha=0.65)
        for index, (modality, (_, color)) in enumerate(MODALITIES.items()):
            if modality in scores:
                axis.scatter(index + jitter, scores[modality], color=color, zorder=3)
    summaries = []
    for modality in ("all", *MODALITIES):
        scores = [row["dice"] for row in rows if modality in ("all", row["modality"])]
        summaries.append({
            "modality": modality, "scans": len(scores),
            "mean_dice": float(np.mean(scores)) if scores else None,
            "sample_sd": float(np.std(scores, ddof=1)) if len(scores) > 1 else None,
        })
    captions = []
    for index, summary in enumerate(summaries[1:]):
        name = MODALITIES[summary["modality"]][0]
        mean = summary["mean_dice"]
        caption = f"{name} · n = {summary['scans']}"
        captions.append(f"{caption}\nMean = {mean:.3f}" if mean is not None else caption)
        if mean is not None:
            axis.hlines(mean, index - 0.19, index + 0.19,
                        color="#26313a", linewidth=2.5, zorder=4)
    axis.set_xticks([0, 1], captions)
    axis.set(title=f"{title} | Full-volume Dice", ylabel="Per-scan mean foreground Dice",
             xlim=(-0.35, 1.35), ylim=(-0.025, 1.035))
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_xlabel("Thin lines connect paired scans. Dark bars show modality means.",
                    labelpad=12, fontsize=9)
    save_figure(figure, output / "dice_by_modality")
    save_table(output / "dice_by_case.csv", rows)
    save_table(output / "dice_summary.csv", summaries)

    values = {modality: np.full(len(names), np.nan) for modality in MODALITIES}
    label_rows = []
    for index, name in enumerate(names):
        label = str(index + 1)
        for modality in MODALITIES:
            scores = [case["by_label"][label] for case in cases
                      if modality == case["modality"] and label in case["by_label"]]
            if scores:
                values[modality][index] = np.mean(scores)
            label_rows.append({
                "label_id": index + 1, "vessel": name, "modality": modality,
                "applicable": index + 1 in LABELS[modality],
                "scans_present_in_truth_or_prediction": len(scores),
                "mean_dice": float(np.mean(scores)) if scores else "",
            })
    profile_figure(values, names, output / "dice_by_vessel", f"{title} | Dice by vessel",
                   "Mean Dice across scans", 1.14)
    save_table(output / "dice_by_vessel.csv", label_rows)


def compare_experiments(reports, output):
    """Pool disjoint folds within each method and compare on identical held-out cases."""
    from evaluation import summarize

    methods = {}
    for specification in reports:
        name, separator, folder = specification.partition("=")
        if not separator or not name or not folder:
            raise ValueError("--report expects NAME=prediction_directory")
        report = read_json(Path(folder) / "local_metrics.json")
        metadata_path = Path(folder) / "tb56_prediction.json"
        if metadata_path.exists() and read_json(metadata_path) != report.get("prediction"):
            raise ValueError(f"{name}: scores are stale; run score-fold again")
        methods.setdefault(name, []).append(report)
    if len(methods) < 2:
        raise ValueError("Provide at least two experiment names to compare")

    reference = None
    known_budgets = {}
    predictions_by_fold = {}
    summaries = {}
    rows = []
    for name, reports in methods.items():
        cases = []
        folds = {}
        seen = set()
        for report in reports:
            fold = report["fold"]
            if fold in folds:
                raise ValueError(f"{name}: duplicated fold {fold}")
            ids = {case["case"] for case in report["cases"]}
            if len(ids) != len(report["cases"]) or seen & ids:
                raise ValueError(f"{name}: duplicated validation scans")
            seen.update(ids)
            folds[fold] = (ids, report["rare_labels"], report["topology"],
                           report.get("prediction", {}).get("smoke", False))
            prediction = report.get("prediction", {})
            training = prediction.get("training")
            if training:
                budget = tuple(training[key] for key in ("epochs", "seed", "smoke_steps"))
                if fold in known_budgets and known_budgets[fold] != budget:
                    raise ValueError(f"{name}: inconsistent training budget or seed on fold {fold}")
                known_budgets[fold] = budget
            predictions_by_fold.setdefault(fold, []).append(prediction)
            cases.extend(report["cases"])
        if reference is None:
            reference = folds
        elif reference != folds:
            raise ValueError("Compare the same held-out folds, rare-label definitions, "
                             "metric settings and smoke/formal run type for every method")
        summaries[name] = summarize(cases)
        rows.extend({"experiment": name, "modality": group,
                     **{key: value for key, value in stats.items() if key != "rare_detection"}}
                    for group, stats in summaries[name].items())
    for predictions in predictions_by_fold.values():
        for prediction in predictions:
            source_id = prediction.get("source_prediction_id")
            if not source_id:
                continue
            parents = [item for item in predictions
                       if item.get("experiment") == prediction.get("source_experiment")]
            if parents and not any(item.get("prediction_id") == source_id for item in parents):
                raise ValueError("E3 must be compared with the exact source predictions")
    save_table(output / "experiment_comparison.csv", rows)

    metrics = [
        ("mean_dice", "Dice ↑"),
        ("mean_cldice", "Centerline Dice ↑"),
        ("mean_hd95_mm", "HD95 (mm) ↓"),
        ("mean_component_error", "Connected-component count error ↓"),
        ("rare_detection_f1", "Rare-vessel detection F1 ↑"),
        ("mean_background_fp_voxels", "Background FP voxels ↓"),
        ("mean_foreground_fn_voxels", "Foreground FN voxels ↓"),
        ("mean_wrong_class_voxels", "Wrong-class voxels ↓"),
    ]
    metrics = [(key, label) for key, label in metrics
               if any(result["all"][key] is not None for result in summaries.values())]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), layout="constrained")
    mode = "Smoke-test comparison" if any(row[-1] for row in reference.values()) else "Held-out comparison"
    fig.suptitle(f"{mode} | Local TB56 metrics")
    names = list(methods)
    colors = plt.get_cmap("tab10").colors
    for axis, (key, title) in zip(axes.flat, metrics):
        for index, name in enumerate(names):
            value = summaries[name]["all"][key]
            if value is not None:
                axis.bar(index, value, width=0.65, color=colors[index % len(colors)])
                axis.annotate(f"{value:.3g}", (index, value), xytext=(0, 3),
                              textcoords="offset points", ha="center", fontsize=9)
        axis.set_xticks(range(len(names)), names, rotation=20, ha="right")
        axis.set_title(title, fontsize=11)
        axis.margins(y=0.15)
        axis.set_ylim(bottom=0)
        if key in ("mean_dice", "mean_cldice", "rare_detection_f1"):
            axis.set_ylim(0, 1.12)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    for axis in list(axes.flat)[len(metrics):]:
        axis.set_axis_off()
    save_figure(fig, output / "experiment_comparison")


def plot_case(case, release, predictions, plane, slice_index, output):
    image = sitk.ReadImage(str(release / case["image"]))
    truth = sitk.ReadImage(str(release / case["mask"]))
    check_geometry(image, truth, case["id"])
    prediction = None
    if predictions is not None:
        prediction = sitk.ReadImage(str(predictions / f"{case['id']}.nii.gz"))
        check_geometry(image, prediction, case["id"])

    image = sitk.DICOMOrient(image, "LPS")
    truth = sitk.DICOMOrient(truth, "LPS")
    truth_array = sitk.GetArrayViewFromImage(truth)
    axis = PLANES[plane]
    remaining = tuple(index for index in range(3) if index != axis)
    if slice_index is None:
        slice_index = int(np.argmax(np.count_nonzero(truth_array, axis=remaining)))
    if not 0 <= slice_index < truth_array.shape[axis]:
        raise ValueError(f"{plane} slice must be in 0..{truth_array.shape[axis] - 1}")
    pixels = np.take(sitk.GetArrayViewFromImage(image), slice_index, axis=axis)
    actual = np.take(truth_array, slice_index, axis=axis)
    finite_signal = pixels[np.isfinite(pixels) & (pixels != 0)]
    intensity = finite_signal if finite_signal.size else pixels.ravel()
    low, high = np.percentile(intensity, (1, 99.5))
    spacing = image.GetSpacing()[::-1]
    aspect = spacing[remaining[0]] / spacing[remaining[1]]
    vessel_colors = ListedColormap(
        [(0, 0, 0, 0)] + [color for palette in ("tab20", "tab20b", "tab20c")
                           for color in plt.get_cmap(palette).colors][:56]
    )
    vessel_norm = BoundaryNorm(np.arange(-0.5, 57), 57)
    panels = ["Input", "Ground truth"]

    if prediction is not None:
        prediction = sitk.DICOMOrient(prediction, "LPS")
        estimated = np.take(sitk.GetArrayViewFromImage(prediction), slice_index, axis=axis)
        different = actual != estimated
        errors = np.zeros(actual.shape, dtype=np.uint8)
        errors[different & (actual == 0)] = 1
        errors[different & (estimated == 0)] = 2
        errors[different & (actual != 0) & (estimated != 0)] = 3
        error_colors = ["#e45d43", "#37b7e0", "#f5ce58"]
        error_map = ListedColormap([(0, 0, 0, 0), *error_colors])
        panels.extend(["Prediction", "Segmentation errors"])
        figure, axes = plt.subplots(2, 2, figsize=(9.5, 8.2), layout="constrained")
    else:
        figure, axes = plt.subplots(1, 2, figsize=(9, 4.7), layout="constrained")

    axes = axes.ravel()
    label = MODALITIES[case["modality"]][0]
    figure.suptitle(f"{label} {case['id']} | {plane.capitalize()} slice {slice_index} (LPS)",
                    fontsize=15)
    for panel, title in zip(axes, panels):
        panel.imshow(pixels, cmap="gray", vmin=low, vmax=high, aspect=aspect, interpolation="nearest")
        panel.set_title(title)
        panel.set_axis_off()
    axes[1].imshow(np.ma.masked_equal(actual, 0), cmap=vessel_colors, norm=vessel_norm,
                   alpha=0.72, aspect=aspect, interpolation="nearest")
    if prediction is not None:
        axes[2].imshow(np.ma.masked_equal(estimated, 0), cmap=vessel_colors, norm=vessel_norm,
                       alpha=0.72, aspect=aspect, interpolation="nearest")
        axes[3].imshow(np.ma.masked_equal(errors, 0), cmap=error_map, vmin=0, vmax=3,
                       alpha=0.80, aspect=aspect, interpolation="nearest")
        figure.legend(handles=[Patch(color=color, label=name) for color, name in zip(
            error_colors, ("False positive", "Missed vessel", "Wrong vessel class")
        )], loc="outside lower center", frameon=False, ncol=3, fontsize=9)
    stem = "segmentation" if prediction is not None else "ground_truth"
    save_figure(figure, output / f"{stem}_{case['id']}_{plane}_{slice_index:03d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dataset = commands.add_parser("dataset")
    training = commands.add_parser("training")
    validation = commands.add_parser("validation")
    case = commands.add_parser("case")
    compare = commands.add_parser("compare")
    compare.add_argument("--report", action="append", required=True,
                         help="NAME=prediction_directory; repeat a name to pool disjoint folds")
    compare.add_argument("--output", type=Path, default=PRESENTATION / "comparison")
    for command in (dataset, validation, case):
        command.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    dataset.add_argument("--output", type=Path, default=PRESENTATION / "dataset")
    training.add_argument("--history", type=Path, required=True)
    training.add_argument("--output", type=Path)
    training.add_argument("--title", default="E0")
    validation.add_argument("--predictions", type=Path, action="append", required=True,
                            help="Prediction folder containing local_dice.json; repeat for disjoint folds")
    validation.add_argument("--output", type=Path, default=PRESENTATION / "validation")
    validation.add_argument("--title", default="Held-out validation")
    case.add_argument("--case", required=True)
    case.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    case.add_argument("--predictions", type=Path, help="Prediction folder; omit for a ground-truth overview")
    case.add_argument("--plane", choices=PLANES, default="axial")
    case.add_argument("--slice-index", type=int, help="Zero-based index after orientation to LPS")
    case.add_argument("--output", type=Path, default=PRESENTATION / "cases")
    args = parser.parse_args()
    try:
        if args.command == "compare":
            compare_experiments(args.report, args.output)
        elif args.command == "training":
            with args.history.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            plot_training(rows, args.output or args.history.parent / "figures", args.title)
        else:
            manifest = read_json(args.manifest)
            if args.command == "dataset":
                plot_dataset(manifest, args.output)
            elif args.command == "validation":
                scores = [row for folder in args.predictions
                          for row in read_json(folder / "local_dice.json")["cases"]]
                plot_validation(scores, manifest, args.output, args.title)
            else:
                record = next((entry for entry in manifest["cases"] if entry["id"] == args.case), None)
                if record is None:
                    raise ValueError(f"No manifest entry for {args.case}")
                plot_case(record, args.release, args.predictions, args.plane, args.slice_index, args.output)
    except (KeyError, ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
