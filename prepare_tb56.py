"""Audit the official TB56 release and prepare one patient-level nnU-Net fold."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import shutil
import tempfile

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from fetch_tb56 import ARCHIVE_NAME


DEFAULT_RELEASE = Path("data") / Path(ARCHIVE_NAME).stem
DATASET = "Dataset056_TB56"
IMAGE_PATTERN = re.compile(r"(topcow_(ct|mr)_([0-9]+))_0000\.nii\.gz")
MASK_PATTERN = re.compile(r"(topcow_(ct|mr)_([0-9]+))\.nii\.gz")
LABELS = {
    "ct": frozenset(range(49)),
    "mr": frozenset(range(37)) | frozenset(range(49, 57)),
}
FOLD_COUNT = 5
SPLIT_SEED = 42


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def release_files(release, folder, pattern):
    directory = release / folder
    if not directory.is_dir():
        raise ValueError(f"Missing official TB56 directory: {directory}")
    cases = {}
    for path in sorted(directory.glob("*.nii.gz")):
        match = pattern.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unexpected TB56 filename: {path}")
        cases[match[1]] = (match[2], match[3], path.relative_to(release).as_posix())
    return cases


def check_geometry(image, mask, case):
    if image.GetDimension() != 3 or mask.GetDimension() != 3:
        raise ValueError(f"{case}: expected 3D scalar volumes")
    image_components = (image.GetNumberOfComponents() if isinstance(image, sitk.ImageFileReader)
                        else image.GetNumberOfComponentsPerPixel())
    if image_components != 1 or mask.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f"{case}: expected one channel")
    if image.GetSize() != mask.GetSize():
        raise ValueError(f"{case}: image and mask sizes differ")
    for field in ("GetSpacing", "GetOrigin", "GetDirection"):
        if not np.allclose(getattr(image, field)(), getattr(mask, field)(), rtol=0, atol=1e-4):
            raise ValueError(f"{case}: image and mask geometry differs ({field[3:]})")


def label_counts(mask, modality, case):
    array = sitk.GetArrayViewFromImage(mask)
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{case}: mask must contain integer labels")
    counts = np.zeros(57, dtype=np.int64)
    for slab in np.array_split(array, max(1, (array.shape[0] + 7) // 8)):
        if slab.min() < 0 or slab.max() > 56:
            raise ValueError(f"{case}: label IDs outside 0–56")
        counts += np.bincount(slab.ravel(), minlength=57)
    invalid = set(np.flatnonzero(counts)) - LABELS[modality]
    if invalid:
        raise ValueError(f"{case}: label IDs not applicable to {modality}: {sorted(invalid)}")
    return counts.tolist()


def folds_for(cases):
    by_patient = defaultdict(list)
    for case in cases:
        by_patient[case["patient_id"]].append(case)

    rng = random.Random(SPLIT_SEED)
    patients = sorted(by_patient)
    rng.shuffle(patients)
    if len(patients) < FOLD_COUNT:
        raise ValueError("Five-fold validation requires at least five patients")

    # Balance rare labels in each modality while keeping paired scans together.
    features = {
        patient: {(case["modality"], label) for case in by_patient[patient]
                  for label, count in enumerate(case["voxel_counts"]) if label and count}
        for patient in patients
    }
    frequency = np.zeros(114, dtype=np.int64)
    encoded = {p: np.array(sorted(label + (57 if mod == "mr" else 0)
                                  for mod, label in features[p]), dtype=int)
               for p in patients}
    for labels in encoded.values():
        frequency[labels] += 1
    patients.sort(key=lambda patient: sum(1 / frequency[encoded[patient]]), reverse=True)
    members = [[] for _ in range(FOLD_COUNT)]
    loads = np.zeros((FOLD_COUNT, len(frequency)), dtype=np.int64)
    for patient in patients:
        labels = encoded[patient]
        fold = min(range(FOLD_COUNT), key=lambda i: (
            len(members[i]), sum(loads[i, labels] / frequency[labels]),
        ))
        members[fold].append(patient)
        loads[fold, labels] += 1

    all_ids = {case["id"] for case in cases}
    splits = []
    for member in members:
        validation = {case["id"] for p in member for case in by_patient[p]}
        splits.append({"train": sorted(all_ids - validation), "val": sorted(validation)})
    return splits


def audit(release, manifest_path):
    label_map = read_json(release / "labelmap" / "labels_topbrain_v2_TB56.json")["labels"]
    if label_map.get("background") != 0 or sorted(label_map.values()) != list(range(57)):
        raise ValueError("Expected the official TB56 label dictionary with IDs 0–56")
    images = release_files(release, "imagesTr_topbrain", IMAGE_PATTERN)
    masks = release_files(release, "labelsTr_TB56", MASK_PATTERN)
    if not images or images.keys() != masks.keys():
        raise ValueError(f"Unpaired cases: images only {sorted(images.keys() - masks.keys())}, "
                         f"masks only {sorted(masks.keys() - images.keys())}")
    cases = []
    for case_id, (modality, patient, image_path) in images.items():
        label_path = masks[case_id][2]
        # Metadata-only image read. Labels must be decoded to audit their values.
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(release / image_path))
        reader.ReadImageInformation()
        mask = sitk.ReadImage(str(release / label_path))
        check_geometry(reader, mask, case_id)
        storage_dtype = nib.load(str(release / image_path)).get_data_dtype()
        if storage_dtype.kind != "i" or storage_dtype.itemsize != 2:
            raise ValueError(f"{case_id}: expected signed 16-bit storage in the NIfTI header")
        cases.append({
            "id": case_id, "patient_id": patient, "modality": modality,
            "image": image_path, "mask": label_path, "storage_dtype": str(storage_dtype),
            "size_xyz": list(reader.GetSize()), "spacing_xyz": list(reader.GetSpacing()),
            "direction": list(reader.GetDirection()), "origin_xyz": list(reader.GetOrigin()),
            "voxel_counts": label_counts(mask, modality, case_id),
        })
        print(f"Checked {case_id}", flush=True)
    groups = defaultdict(set)
    for case in cases:
        groups[case["patient_id"]].add(case["modality"])
    if len(groups) != 25 or any(modalities != LABELS.keys() for modalities in groups.values()):
        raise ValueError("Zenodo record 25041249 must contain 25 complete CTA/MRA patient pairs")
    write_json(manifest_path, {
        "zenodo_record": 25041249, "labels": label_map, "cases": cases,
        "splits": folds_for(cases), "split_seed": SPLIT_SEED,
    })
    print(f"{len(cases)} scans, {len(groups)} patients, {len(label_map) - 1} foreground labels: "
          f"{manifest_path}")


def sample_intensity(array):
    flat = array.ravel()
    sample = flat[::max(1, (flat.size + 65535) // 65536)]
    return sample[(sample != 0) & np.isfinite(sample)]


def intensity_fit(sample):
    if not sample.size:
        raise ValueError("Image intensity sample is empty")
    low, high = np.percentile(sample, (0.5, 99.5))
    clipped = np.clip(sample.astype(np.float64), low, high)
    return {
        "low": float(low), "high": float(high), "mean": float(clipped.mean()),
        "std": max(float(clipped.std()), 1e-6),
    }


def normalize_image(image, modality, ct_stats):
    image = sitk.DICOMOrient(image, "LPS")
    data = sitk.GetArrayFromImage(image).astype(np.float32, copy=False)
    if not np.isfinite(data).all():
        raise ValueError("Image contains nonfinite intensities")
    background = data == 0
    stats = ct_stats if modality == "ct" else intensity_fit(sample_intensity(data))
    np.clip(data, stats["low"], stats["high"], out=data)
    data -= stats["mean"]
    data /= stats["std"]
    data[background] = 0
    output = sitk.GetImageFromArray(data)
    output.CopyInformation(image)
    return output


def save_image(image, path):
    writer = sitk.ImageFileWriter()
    writer.SetFileName(str(path))
    writer.SetUseCompression(True)
    writer.SetCompressionLevel(1)
    writer.Execute(image)


def save_image_atomic(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        temporary = Path(stage) / path.name
        save_image(image, temporary)
        temporary.replace(path)


def prepare(release, manifest_path, run, fold):
    if run.exists():
        raise ValueError(f"{run} already exists. Use a new run directory or continue that run.")
    manifest = read_json(manifest_path)
    splits = manifest["splits"]
    cases = manifest["cases"]
    training_ids = set(splits[fold]["train"])
    ct_samples = []
    for case in cases:
        if case["id"] in training_ids and case["modality"] == "ct":
            image = sitk.ReadImage(str(release / case["image"]))
            ct_samples.append(sample_intensity(sitk.GetArrayViewFromImage(image)))
    ct_stats = intensity_fit(np.concatenate(ct_samples))
    dataset_json = {
        "channel_names": {"0": "noNorm"},
        "labels": manifest["labels"], "numTraining": len(cases),
        "file_ending": ".nii.gz", "overwrite_image_reader_writer": "SimpleITKIO",
    }
    run.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=run.parent) as stage:
        staged_run = Path(stage) / run.name
        dataset = staged_run / "raw" / DATASET
        planning_dataset = staged_run / "planning_raw" / DATASET
        for root in (dataset, planning_dataset):
            (root / "imagesTr").mkdir(parents=True)
            (root / "labelsTr").mkdir()
        write_json(dataset / "dataset.json", dataset_json)
        write_json(planning_dataset / "dataset.json", dict(dataset_json, numTraining=len(training_ids)))
        for case in cases:
            case_id = case["id"]
            image_path = dataset / "imagesTr" / f"{case_id}_0000.nii.gz"
            mask_path = dataset / "labelsTr" / f"{case_id}.nii.gz"
            image = sitk.ReadImage(str(release / case["image"]))
            save_image(normalize_image(image, case["modality"], ct_stats), image_path)
            del image
            mask = sitk.ReadImage(str(release / case["mask"]))
            save_image(sitk.DICOMOrient(mask, "LPS"), mask_path)
            if case_id in training_ids:
                for path in (image_path, mask_path):
                    (planning_dataset / path.parent.name / path.name).symlink_to(
                        Path("../../../raw") / DATASET / path.parent.name / path.name
                    )
            print(f"Prepared {case_id}", flush=True)
        write_json(staged_run / "preprocessed" / DATASET / "splits_final.json", splits)
        write_json(staged_run / "baseline.json", {
            "fold": fold, "ct_intensity": ct_stats, "labels": manifest["labels"],
            "train": splits[fold]["train"], "val": splits[fold]["val"],
        })
        shutil.move(staged_run, run)
    print(f"Prepared fold {fold}: {run}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit")
    setup = commands.add_parser("prepare")
    setup.add_argument("--fold", type=int, choices=range(FOLD_COUNT), default=0)
    setup.add_argument("--run", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "audit":
            audit(args.release, args.manifest)
        else:
            run = args.run or Path(f"runs/e0-fold{args.fold}")
            prepare(args.release, args.manifest, run, args.fold)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
