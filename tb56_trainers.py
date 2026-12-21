"""Local extensions of the nnU-Net v2.6.2 no-mirroring trainer."""
from collections import defaultdict
from pathlib import Path

from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgenerators.utilities.file_and_folder_operations import load_pickle
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import (
    nnUNetTrainerNoMirroring,
)
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA

from experiment_config import (
    RARE_PATCH_FRACTION, SKELETON_ITERATIONS, TOPOLOGY_CLASSES_PER_PATCH,
    TOPOLOGY_ROI_MARGIN, TOPOLOGY_WEIGHT,
)


class RareVesselLoader(nnUNetDataLoader):
    """Replace a fraction of the stock samples with rare-class-centred patches."""

    def __init__(self, *args, rare_labels, fraction=RARE_PATCH_FRACTION, **kwargs):
        super().__init__(*args, **kwargs)
        self.fraction = fraction
        self.case_pool = defaultdict(list)
        for case in self.indices:
            modality = case.split("_")[1]
            props = load_pickle(str(Path(self._data.source_folder) / f"{case}.pkl"))
            for label in rare_labels[modality]:
                if len(props["class_locations"].get(label, [])):
                    self.case_pool[(modality, label)].append(case)
        self.targets = sorted(self.case_pool)
        if not self.targets:
            raise ValueError("No rare vessel remains after training-fold resampling")
        self.selected_labels = iter(())

    def get_indices(self):
        keys = list(super().get_indices())
        selected_labels = [None] * len(keys)
        for index in range(len(keys)):
            if np.random.random() < self.fraction:
                group = self.targets[np.random.randint(len(self.targets))]
                keys[index] = np.random.choice(self.case_pool[group])
                selected_labels[index] = group[1]
        self.selected_labels = iter(selected_labels)
        return keys

    def get_bbox(self, data_shape, force_fg, class_locations, overwrite_class=None, verbose=False):
        label = next(self.selected_labels, None)
        if label is not None:
            return super().get_bbox(data_shape, True, class_locations, overwrite_class=label,
                                    verbose=verbose)
        return super().get_bbox(data_shape, force_fg, class_locations,
                                overwrite_class=overwrite_class, verbose=verbose)


class TB56RareTrainer(nnUNetTrainerNoMirroring):
    """E1 keeps E0's network, loss, transforms and validation loader."""

    def get_dataloaders(self):
        # Match the pinned v2.6.2 get_dataloaders API. Only dl_tr is specialized.
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        patch_size = self.configuration_manager.patch_size
        scales = self._get_deep_supervision_scales()
        rotation, dummy_2d, initial_patch, mirror_axes = (
            self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        )
        shared = dict(
            is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
            regions=None, ignore_label=self.label_manager.ignore_label,
        )
        train_transforms = self.get_training_transforms(
            patch_size, rotation, scales, mirror_axes, dummy_2d,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm, **shared,
        )
        val_transforms = self.get_validation_transforms(scales, **shared)
        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        loader_kwargs = dict(
            oversample_foreground_percent=self.oversample_foreground_percent,
            probabilistic_oversampling=self.probabilistic_oversampling,
        )
        dl_tr = RareVesselLoader(
            dataset_tr, self.batch_size, initial_patch, patch_size, self.label_manager,
            transforms=train_transforms, rare_labels=self.rare_labels, **loader_kwargs,
        )
        dl_val = nnUNetDataLoader(
            dataset_val, self.batch_size, patch_size, patch_size, self.label_manager,
            transforms=val_transforms, **loader_kwargs,
        )
        self.print_to_log_file(f"Rare sampling: {RARE_PATCH_FRACTION:.0%} of patches, "
                               f"{len(dl_tr.targets)} modality/class pairs after resampling")
        workers = get_allowed_n_proc_DA()
        if workers == 0:
            train = SingleThreadedAugmenter(dl_tr, None)
            val = SingleThreadedAugmenter(dl_val, None)
        else:
            train = NonDetMultiThreadedAugmenter(
                dl_tr, None, workers, max(6, workers // 2), seeds=None,
                pin_memory=self.device.type == "cuda", wait_time=0.002,
            )
            val = NonDetMultiThreadedAugmenter(
                dl_val, None, max(1, workers // 2), max(3, workers // 4), seeds=None,
                pin_memory=self.device.type == "cuda", wait_time=0.002,
            )
        next(train)
        next(val)
        return train, val


def soft_erode(image):
    axis_pools = [
        -F.max_pool3d(-image, kernel_size=kernel, stride=1, padding=padding)
        for kernel, padding in [((3, 1, 1), (1, 0, 0)), ((1, 3, 1), (0, 1, 0)),
                                ((1, 1, 3), (0, 0, 1))]
    ]
    return torch.minimum(torch.minimum(axis_pools[0], axis_pools[1]), axis_pools[2])


def soft_open(image):
    return F.max_pool3d(soft_erode(image), kernel_size=3, stride=1, padding=1)


def soft_skeleton(image, iterations=SKELETON_ITERATIONS):
    """Differentiable morphology described by Shit et al., CVPR 2021."""
    skeleton = F.relu(image - soft_open(image))
    for _ in range(iterations):
        image = soft_erode(image)
        delta = F.relu(image - soft_open(image))
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


def soft_cldice(probability, target, iterations=SKELETON_ITERATIONS):
    prediction_skeleton = soft_skeleton(probability, iterations)
    with torch.no_grad():
        target_skeleton = soft_skeleton(target, iterations)
        if not torch.any(target_skeleton > 0):
            target_skeleton = target
    eps = 1e-5
    precision = ((prediction_skeleton * target).sum() + eps) / (prediction_skeleton.sum() + eps)
    sensitivity = ((target_skeleton * probability).sum() + eps) / (target_skeleton.sum() + eps)
    return 1 - 2 * precision * sensitivity / (precision + sensitivity + eps)


class TopologyLoss(nn.Module):
    """Add a class-specific topology term on the highest-resolution output."""

    def __init__(self, base_loss, labels, weight=TOPOLOGY_WEIGHT,
                 iterations=SKELETON_ITERATIONS, max_classes=TOPOLOGY_CLASSES_PER_PATCH):
        super().__init__()
        self.base_loss = base_loss
        self.labels = set(labels)
        self.weight = weight
        self.iterations = iterations
        self.max_classes = max_classes

    def forward(self, outputs, targets):
        base = self.base_loss(outputs, targets)
        logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
        truth = targets[0] if isinstance(targets, (tuple, list)) else targets
        terms = []
        for batch in range(logits.shape[0]):
            label_map = truth[batch, 0]
            present = sorted(self.labels.intersection(torch.unique(label_map).tolist()))
            if len(present) > self.max_classes:
                # Limit the extra 3D morphology graph to fit a single training GPU.
                present = [present[i] for i in np.random.choice(
                    len(present), self.max_classes, replace=False
                )]
            for label in present:
                mask = label_map == label
                points = torch.nonzero(mask, as_tuple=False)
                lower = points.min(dim=0).values.tolist()
                upper = points.max(dim=0).values.tolist()
                roi = tuple(slice(max(0, a - TOPOLOGY_ROI_MARGIN),
                                  min(n, b + TOPOLOGY_ROI_MARGIN + 1))
                            for a, b, n in zip(lower, upper, mask.shape))
                # Evaluate softmax for the relevant class in its padded region only.
                # The full-volume Dice+CE term continues to penalize errors elsewhere.
                local_logits = logits[(batch, slice(None), *roi)].float()
                probability = torch.exp(local_logits[label] - torch.logsumexp(local_logits, dim=0))
                target = mask[roi].float()
                terms.append(soft_cldice(probability[None, None], target[None, None], self.iterations))
        if terms:
            base = base + self.weight * torch.stack(terms).mean()
        return base


class TB56TopologyTrainer(nnUNetTrainerNoMirroring):
    """E2 changes the loss only, keeping E0's default sampling."""

    def _build_loss(self):
        return TopologyLoss(super()._build_loss(), self.topology_labels)
