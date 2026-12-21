"""Memory-efficient export of class labels and top-1 softmax confidence."""
import numpy as np
import torch

from nnunetv2.inference.data_iterators import PreprocessAdapterFromNpy
from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

from prepare_tb56 import read_json


def initialize_predictor(predictor, folder, fold, checkpoint_name, trainer_class):
    """Use nnU-Net's public manual initialization for our local trainer subclasses."""
    checkpoint = torch.load(folder / f"fold_{fold}" / checkpoint_name,
                            map_location="cpu", weights_only=False)
    if checkpoint["trainer_name"] != trainer_class.__name__:
        raise ValueError("Checkpoint trainer does not match the selected experiment")
    dataset = read_json(folder / "dataset.json")
    manager = PlansManager(read_json(folder / "plans.json"))
    configuration = manager.get_configuration(checkpoint["init_args"]["configuration"])
    network = trainer_class.build_network_architecture(
        configuration.network_arch_class_name, configuration.network_arch_init_kwargs,
        configuration.network_arch_init_kwargs_req_import,
        determine_num_input_channels(manager, configuration, dataset),
        manager.get_label_manager(dataset).num_segmentation_heads,
        enable_deep_supervision=False,
    )
    weights = checkpoint["network_weights"]
    network.load_state_dict(weights)
    predictor.manual_initialization(
        network, manager, configuration, [weights], dataset,
        checkpoint["trainer_name"], checkpoint.get("inference_allowed_mirroring_axes"),
    )


def export_labels(logits, configuration, manager, properties, applicable, confidence):
    """Resize one logit channel at a time with the nnU-Net interpolation rule.

    Argmax ties are resolved in increasing label order, as in nnU-Net. A running
    log-sum-exp produces the top-1 posterior without allocating 57 probability maps.
    """
    shape = tuple(properties["shape_after_cropping_and_before_resampling"])
    original_spacing = [properties["spacing"][i] for i in manager.transpose_forward]
    current_spacing = configuration.spacing
    if len(current_spacing) != len(shape):
        current_spacing = [original_spacing[0], *current_spacing]
    best = np.full(shape, -np.inf, dtype=np.float32)
    segmentation = np.zeros(shape, dtype=np.uint8)
    lse = np.full(shape, -np.inf, dtype=np.float32) if confidence else None
    for label in sorted(applicable):
        # v2.6.2 resampling is independent for each channel.
        channel = configuration.resampling_fn_probabilities(
            logits[label:label + 1], shape, current_spacing, original_spacing,
        )[0]
        if isinstance(channel, torch.Tensor):
            channel = channel.cpu().numpy()
        channel = np.asarray(channel, dtype=np.float32)
        change = channel > best
        segmentation[change] = label
        np.maximum(best, channel, out=best)
        if lse is not None:
            np.logaddexp(lse, channel, out=lse)
    if not np.isfinite(best).all():
        raise ValueError("Nonfinite segmentation logits")

    crop = tuple(slice(a, b) for a, b in properties["bbox_used_for_cropping"])
    original_shape = properties["shape_before_cropping"]
    mask = np.zeros(original_shape, dtype=np.uint8)
    mask[crop] = segmentation
    mask = mask.transpose(manager.transpose_backward)
    if lse is None:
        return mask, None
    # Values outside the cropped input are confidently assigned to background.
    strength = np.ones(original_shape, dtype=np.float32)
    np.subtract(best, lse, out=best)
    np.exp(best, out=best)
    strength[crop] = np.clip(best, 0, 1)
    return mask, strength.transpose(manager.transpose_backward)


def predict_volume(predictor, image_array, spacing_zyx, applicable, confidence=False):
    adapter = PreprocessAdapterFromNpy(
        [image_array[None]], None, [{"spacing": list(spacing_zyx)}], None,
        predictor.plans_manager, predictor.dataset_json, predictor.configuration_manager,
        num_threads_in_multithreaded=1, verbose=predictor.verbose,
    )
    result = next(adapter)
    logits = predictor.predict_logits_from_preprocessed_data(result["data"]).cpu()
    return export_labels(logits, predictor.configuration_manager, predictor.plans_manager,
                         result["data_properties"], applicable, confidence)
