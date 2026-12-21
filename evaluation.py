"""Local TB56 comparison metrics in native physical space.

These diagnostics use explicit conventions and do not replace the official
TopBrain evaluation package.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import SimpleITK as sitk

from prepare_tb56 import check_geometry, label_counts


HD95_MISSING_MM = 290.0
DETECTION_IOU = 0.25
COMPONENT_STRUCTURE = ndi.generate_binary_structure(3, 3)
SURFACE_STRUCTURE = ndi.generate_binary_structure(3, 1)


def centerline_dice(prediction, truth):
    if not prediction.any() or not truth.any():
        return 0.0
    pred_skeleton = skeletonize(prediction, method="lee")
    true_skeleton = skeletonize(truth, method="lee")
    # Lee thinning can erase very small even-sized objects.
    pred_skeleton = pred_skeleton if pred_skeleton.any() else prediction
    true_skeleton = true_skeleton if true_skeleton.any() else truth
    precision = np.count_nonzero(pred_skeleton & truth) / np.count_nonzero(pred_skeleton)
    recall = np.count_nonzero(true_skeleton & prediction) / np.count_nonzero(true_skeleton)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def hd95(prediction, truth, spacing_zyx):
    if not prediction.any() or not truth.any():
        return HD95_MISSING_MM
    if np.array_equal(prediction, truth):
        return 0.0
    pred_surface = prediction & ~ndi.binary_erosion(prediction, structure=SURFACE_STRUCTURE)
    true_surface = truth & ~ndi.binary_erosion(truth, structure=SURFACE_STRUCTURE)
    p = np.argwhere(pred_surface) * spacing_zyx
    t = np.argwhere(true_surface) * spacing_zyx
    forward = cKDTree(t).query(p)[0]
    backward = cKDTree(p).query(t)[0]
    return float(max(np.percentile(forward, 95), np.percentile(backward, 95)))


def union_box(first, second):
    if first is None:
        return second
    if second is None:
        return first
    return tuple(slice(min(a.start, b.start), max(a.stop, b.stop)) for a, b in zip(first, second))


def evaluate_case(prediction_path, truth_path, case, rare_labels=(), topology=True):
    prediction = sitk.ReadImage(str(prediction_path))
    truth = sitk.ReadImage(str(truth_path))
    check_geometry(truth, prediction, case["id"])
    pred_count = np.asarray(label_counts(prediction, case["modality"], case["id"]))
    truth_count = label_counts(truth, case["modality"], case["id"])
    if truth_count != case["voxel_counts"]:
        raise ValueError(f"{case['id']}: ground truth differs from the audited manifest")
    truth_count = np.asarray(truth_count)
    predicted = sitk.GetArrayViewFromImage(prediction)
    actual = sitk.GetArrayViewFromImage(truth)
    intersections = np.zeros(57, dtype=np.int64)
    wrong_class = 0
    background_fp = 0
    foreground_fn = 0
    for start in range(0, len(actual), 8):
        a, p = actual[start:start + 8], predicted[start:start + 8]
        same = a == p
        intersections += np.bincount(a[same], minlength=57)
        wrong_class += np.count_nonzero(~same & (a > 0) & (p > 0))
        background_fp += np.count_nonzero((a == 0) & (p > 0))
        foreground_fn += np.count_nonzero((a > 0) & (p == 0))

    supported = np.flatnonzero((pred_count + truth_count)[1:]) + 1
    if not len(supported):
        raise ValueError(f"{case['id']}: no foreground in either mask")
    dice = 2 * intersections[supported] / (pred_count + truth_count)[supported]
    result = {
        "case": case["id"], "modality": case["modality"], "dice": float(dice.mean()),
        "by_label": {int(label): float(value) for label, value in zip(supported, dice)},
        "background_fp_voxels": int(background_fp),
        "foreground_fn_voxels": int(foreground_fn),
        "wrong_class_voxels": int(wrong_class),
        "rare_detection": {"tp": 0, "fp": 0, "fn": 0},
    }
    for label in rare_labels:
        present = truth_count[label] > 0
        detected = pred_count[label] > 0
        union = truth_count[label] + pred_count[label] - intersections[label]
        hit = present and detected and intersections[label] / union >= DETECTION_IOU
        result["rare_detection"]["tp"] += int(hit)
        result["rare_detection"]["fp"] += int(detected and not hit)
        result["rare_detection"]["fn"] += int(present and not hit)

    if topology:
        true_boxes = ndi.find_objects(actual, max_label=56)
        pred_boxes = ndi.find_objects(predicted, max_label=56)
        spacing = np.asarray(truth.GetSpacing()[::-1])
        per_label = {}
        for label in supported:
            index = int(label)
            box = union_box(true_boxes[index - 1], pred_boxes[index - 1])
            a = actual[box] == label
            p = predicted[box] == label
            components_true = ndi.label(a, structure=COMPONENT_STRUCTURE)[1]
            components_pred = ndi.label(p, structure=COMPONENT_STRUCTURE)[1]
            per_label[index] = {
                "cldice": float(centerline_dice(p, a)), "hd95_mm": hd95(p, a, spacing),
                "component_error": abs(components_pred - components_true),
            }
        result["topology_by_label"] = per_label
        for metric in ("cldice", "hd95_mm", "component_error"):
            result[metric] = float(np.mean([row[metric] for row in per_label.values()]))
    return result


def summarize(cases):
    groups = {}
    for group in ("all", "ct", "mr"):
        rows = [case for case in cases if group in ("all", case["modality"])]
        counts = {key: sum(row["rare_detection"][key] for row in rows)
                  for key in ("tp", "fp", "fn")}
        denominator = 2 * counts["tp"] + counts["fp"] + counts["fn"]
        summary = {"scans": len(rows), "rare_detection": counts,
                   "rare_detection_f1": 2 * counts["tp"] / denominator if denominator else None}
        for metric in ("dice", "cldice", "hd95_mm", "component_error",
                       "background_fp_voxels", "foreground_fn_voxels", "wrong_class_voxels"):
            values = [row[metric] for row in rows if metric in row]
            summary[f"mean_{metric}"] = float(np.mean(values)) if values else None
        groups[group] = summary
    return groups
