"""E3 filtering of small, low-confidence connected components."""
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import SimpleITK as sitk

from prepare_tb56 import check_geometry, label_counts, save_image_atomic


def filter_islands(segmentation, confidence, spacing_xyz, thresholds_mm3, cutoff=0.60):
    """Keep each class's largest component; filter other small, uncertain islands."""
    if segmentation.shape != confidence.shape:
        raise ValueError("Confidence geometry does not match the segmentation")
    if not np.isfinite(confidence).all() or confidence.min() < 0 or confidence.max() > 1:
        raise ValueError("Expected finite probabilities in [0, 1]")
    if not 0 <= cutoff <= 1:
        raise ValueError("Confidence threshold must be in [0, 1]")
    result = segmentation.copy()
    voxel_volume = float(np.prod(spacing_xyz))
    structure = ndi.generate_binary_structure(3, 3)
    boxes = ndi.find_objects(segmentation, max_label=56)
    removed = {}
    for label, box in enumerate(boxes, start=1):
        threshold = thresholds_mm3.get(str(label))
        if box is None or threshold is None:
            continue
        components, number = ndi.label(segmentation[box] == label, structure=structure)
        if number <= 1:
            continue
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        largest = int(np.argmax(sizes))
        small = np.flatnonzero((sizes > 0) & (sizes * voxel_volume < threshold))
        small = small[small != largest]
        if not len(small):
            continue
        # Compute confidence only for foreground; background is irrelevant.
        sums = np.bincount(components.ravel(), weights=confidence[box].ravel(),
                           minlength=number + 1)
        discard = small[sums[small] / sizes[small] < cutoff]
        if len(discard):
            lookup = np.zeros(number + 1, dtype=bool)
            lookup[discard] = True
            result[box][lookup[components]] = 0
            removed[str(label)] = {"components": int(len(discard)),
                                   "voxels": int(sizes[discard].sum())}
    return result, removed


def process_file(prediction, confidence_path, output, modality, thresholds, cutoff):
    prediction, confidence_path, output = map(Path, (prediction, confidence_path, output))
    if not output.name.endswith((".nii.gz", ".mha")):
        raise ValueError("E3 output must end in .nii.gz or .mha")
    if output.resolve() in (prediction.resolve(), confidence_path.resolve()):
        raise ValueError("E3 must use a separate output path")
    mask = sitk.ReadImage(str(prediction))
    confidence = sitk.ReadImage(str(confidence_path))
    check_geometry(mask, confidence, prediction.name)
    label_counts(mask, modality, prediction.name)
    array, removed = filter_islands(
        sitk.GetArrayViewFromImage(mask), sitk.GetArrayViewFromImage(confidence),
        mask.GetSpacing(), thresholds, cutoff,
    )
    result = sitk.GetImageFromArray(array)
    result.CopyInformation(mask)
    save_image_atomic(result, output)
    print(f"{output}: removed {sum(item['voxels'] for item in removed.values())} voxels")
    return removed
