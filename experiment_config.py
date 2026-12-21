"""Shared TB56 ablation settings derived only from a fold's training patients."""
import math

import numpy as np

from prepare_tb56 import LABELS


TRAINERS = {
    "e0": "nnUNetTrainerNoMirroring",
    "e1": "TB56RareTrainer",
    "e2": "TB56TopologyTrainer",
}
RARE_PATCH_FRACTION = 0.20
TOPOLOGY_WEIGHT = 0.10
SKELETON_ITERATIONS = 5
TOPOLOGY_CLASSES_PER_PATCH = 2
TOPOLOGY_ROI_MARGIN = 8
CONFIDENCE_THRESHOLD = 0.60


def training_profiles(manifest, train_ids):
    """Select rare and thin vessels, and set physical component thresholds."""
    training = [case for case in manifest["cases"] if case["id"] in train_ids]
    if {case["id"] for case in training} != set(train_ids):
        raise ValueError("Manifest does not contain all of the fold's training cases")
    profiles = {}
    for modality, applicable in LABELS.items():
        cases = [case for case in training if case["modality"] == modality]
        if not cases:
            raise ValueError(f"No training scans for modality {modality}")
        volumes = {}
        presence = {}
        for label in sorted(applicable - {0}):
            positive = [case["voxel_counts"][label] * math.prod(case["spacing_xyz"])
                        for case in cases if case["voxel_counts"][label]]
            presence[label] = len(positive) / len(cases)
            if positive:
                volumes[label] = float(np.median(positive))
        if not volumes:
            raise ValueError(f"No annotated foreground labels for {modality}")
        by_size = sorted(volumes, key=lambda label: (volumes[label], label))
        thin = by_size[:math.ceil(len(by_size) / 4)]
        rare = set(thin) | {label for label in volumes if presence[label] <= 0.50}
        profiles[modality] = {
            "rare_labels": sorted(rare),
            "thin_labels": sorted(thin),
            "presence_fraction": {str(label): value for label, value in presence.items()},
            "median_volume_mm3": {str(label): volume for label, volume in volumes.items()},
            "component_threshold_mm3": {
                str(label): float(np.clip(volume * 0.01, 0.5, 5.0))
                for label, volume in volumes.items()
            },
        }
    return profiles
