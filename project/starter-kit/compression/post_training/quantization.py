"""
UdaciSense Project: Post-Training Quantization Module

This module provides utilities for applying post-training quantization to PyTorch models,
supporting both static and dynamic quantization methods.
"""

import os
import copy
from typing import Dict, Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.ao.quantization.quantize_fx as quantize_fx
from torch.ao.quantization.observer import MovingAverageMinMaxObserver
from torch.utils.data import DataLoader
from tqdm import tqdm


class ClippedMovingAverageMinMaxObserver(MovingAverageMinMaxObserver):
    """MinMax observer that ignores extreme activation outliers.

    The trained baseline has rare but huge activation spikes (e.g. one stem
    channel peaks at ~570 while the 99.9th percentile of all activations is
    ~8). A plain min/max observer stretches the int8 range over the spike,
    which collapses every normal activation into a handful of quantization
    levels and destroys accuracy. Clamping observed values to a high percentile
    is accuracy-neutral in FP32 (verified: 88.2% -> 88.1% with a hard +/-16
    clamp), so the observer measures ranges on percentile-clipped values; the
    quantized kernels then saturate the rare spikes at the range boundary.
    """

    PERCENTILE = 0.999
    MAX_SAMPLES = 100_000

    def forward(self, x_orig):
        x = x_orig.detach()
        if x.numel() > 0:
            flat = x.flatten().float()
            # Deterministic strided subsample keeps quantile cheap on big tensors
            if flat.numel() > self.MAX_SAMPLES:
                step = flat.numel() // self.MAX_SAMPLES
                flat = flat[::step]
            bounds = torch.quantile(
                flat, torch.tensor([1 - self.PERCENTILE, self.PERCENTILE])
            )
            super().forward(x.clamp(bounds[0].item(), bounds[1].item()))
        return x_orig

# Make MobileNetV3_Household model quantizable using stubs
# The whole model is wrapped between a QuantStub (float -> int8 at the input) and
# a DeQuantStub (int8 -> float at the output), so every layer in between can be
# converted to its quantized counterpart by the eager-mode workflow.
class QuantizableMobileNetV3_Household(nn.Module):
    """Wrapper that makes MobileNetV3_Household compatible with eager-mode
    static quantization by inserting Quant/DeQuant stubs around the network.

    NOTE: The vanilla torchvision MobileNetV3 uses functional skip-connections
    (`+`) and SE-multiplications (`*`) that eager mode cannot quantize without
    rewriting the blocks with FloatFunctional. For that reason the default
    static path in `_apply_static_quantization` uses FX graph mode, which
    handles those ops automatically. This wrapper is kept for eager-mode
    experiments (e.g. quantizing only the classifier head).
    """

    def __init__(self, original_model):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.model = copy.deepcopy(original_model)
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        # Quantize the input, run the wrapped model, dequantize the output
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x

    def fuse_model(self) -> None:
        """
        Fuse conv, bn, relu layers for better quantization results
        """
        print("Fusing layers...")

        # Get list of modules to fuse
        modules_to_fuse = []

        # Identify patterns to fuse (Conv+BN, Conv+BN+ReLU) by scanning
        # consecutive children inside every Sequential container
        for name, module in self.named_modules():
            children = list(module.named_children())
            for idx in range(len(children) - 1):
                first_name, first = children[idx]
                second_name, second = children[idx + 1]

                if isinstance(first, nn.Conv2d) and isinstance(second, nn.BatchNorm2d):
                    prefix = f"{name}." if name else ""
                    pattern = [f"{prefix}{first_name}", f"{prefix}{second_name}"]

                    # Extend to Conv+BN+ReLU when a ReLU directly follows
                    if idx + 2 < len(children) and isinstance(children[idx + 2][1], nn.ReLU):
                        pattern.append(f"{prefix}{children[idx + 2][0]}")

                    modules_to_fuse.append(pattern)

        print(f"Found {len(modules_to_fuse)} fusable patterns")
        if modules_to_fuse:
            torch.ao.quantization.fuse_modules(self, modules_to_fuse, inplace=True)


def quantize_model(
    model: nn.Module,
    calibration_data_loader: Optional[DataLoader] = None,
    calibration_num_batches: Optional[int] = None,
    quantization_type: str = "dynamic",
    backend: str = "fbgemm",
) -> nn.Module:
    """Apply post-training quantization to a PyTorch model.
    
    Args:
        model: The original model to quantize
        calibration_data_loader: DataLoader for calibration data,
            required for static quantization
        calibration_num_batches: Number of batches to run calibration on
        quantization_type: Type of quantization to apply:
            - "dynamic": Dynamic quantization (weights are quantized, activations quantized during inference)
            - "static": Static quantization (weights and activations are pre-quantized)
        backend: Quantization backend, either "fbgemm" (x86) or "qnnpack" (ARM)
            
    Returns:
        Quantized model
        
    Raises:
        ValueError: If an unsupported backend or quantization type is specified,
                   or if static quantization is requested without calibration data
    """
    # Verify backend
    if backend not in ["fbgemm", "qnnpack"]:
        raise ValueError("Backend must be either 'fbgemm' (x86) or 'qnnpack' (ARM)")
    
    # Create a copy of the model for quantization
    model_to_quantize = copy.deepcopy(model)
    
    # Set model to evaluation mode
    model_to_quantize.eval()
    
    # NOTE: Feel free to not implement all quantization types
    # Apply quantization based on type
    if quantization_type.lower() == "dynamic":
        return _apply_dynamic_quantization(model_to_quantize)
    elif quantization_type.lower() == "static":
        if calibration_data_loader is None:
            raise ValueError("Static quantization requires a calibration_data_loader")
        return _apply_static_quantization(model_to_quantize, calibration_data_loader, calibration_num_batches, backend)
    else:
        raise ValueError(f"Unsupported quantization type: {quantization_type}")

# Implement dynamic quantization
# Uses the built-in torch.ao.quantization.quantize_dynamic API
def _apply_dynamic_quantization(
    model: nn.Module
) -> nn.Module:
    """Apply dynamic quantization to a model.

    Dynamic quantization quantizes weights ahead of time but quantizes activations
    dynamically during inference.

    Args:
        model: Model to quantize (in eval mode)

    Returns:
        Dynamically quantized model
    """
    print("Applying dynamic quantization...")

    # Dynamic quantization only supports a subset of layer types; for a CNN
    # like MobileNetV3 the nn.Linear layers of the classifier head are the
    # ones that benefit (Conv2d is not supported by dynamic quantization).
    quantized_model = torch.ao.quantization.quantize_dynamic(
        model,
        qconfig_spec={nn.Linear},  # Layer types to quantize
        dtype=torch.qint8,         # 8-bit integer weights
    )

    return quantized_model


# Implement static quantization
# Uses FX graph mode quantization (prepare_fx -> calibrate -> convert_fx), which
# automatically handles MobileNetV3's functional adds/multiplies that eager mode
# cannot quantize without rewriting the blocks.
def _apply_static_quantization(
    model: nn.Module,
    calibration_data_loader: DataLoader,
    calibration_num_batches: Optional[int] = None,
    backend: str = "fbgemm",
) -> nn.Module:
    """Apply static quantization to a model using provided calibration data.

    Static quantization quantizes both weights and activations ahead of time.

    Args:
        model: Model to quantize (in eval mode)
        calibration_data_loader: DataLoader for calibration data
        calibration_num_batches: Number of batches to use for calibration
        backend: Quantization backend, either "fbgemm" (x86) or "qnnpack" (ARM)

    Returns:
        Statically quantized model
    """
    print("Applying static quantization...")

    # If calibration_num_batches is not specified, use all available batches
    if calibration_num_batches is None:
        calibration_num_batches = len(calibration_data_loader)

    # Make sure the chosen backend/engine is used for the quantized kernels
    torch.backends.quantized.engine = backend

    # 1. Prepare: insert observers everywhere activations statistics are needed.
    #    Activations use the outlier-clipping observer (see
    #    ClippedMovingAverageMinMaxObserver): the default histogram/minmax
    #    observers stretch the int8 range over rare huge spikes in this model
    #    and accuracy collapses to near-chance.
    qconfig = torch.ao.quantization.QConfig(
        activation=ClippedMovingAverageMinMaxObserver.with_args(
            dtype=torch.quint8,
            qscheme=torch.per_tensor_affine,
            reduce_range=True,  # fbgemm kernels need 7-bit activations to avoid overflow
        ),
        weight=torch.ao.quantization.default_per_channel_weight_observer,
    )
    qconfig_mapping = (
        torch.ao.quantization.get_default_qconfig_mapping(backend).set_global(qconfig)
    )

    # Keep the stem (features.0) and first block (features.1) in FP32. The stem
    # output has per-channel ranges spanning three orders of magnitude (one
    # channel peaks ~94x above the median channel range), so ANY per-tensor
    # quantization of that tensor - inside the stem or at the boundary into the
    # next block - collapses accuracy to near-chance. The first well-conditioned
    # tensor (max/median channel-range ratio ~2.7) is the output of features.1,
    # so the int8 region starts there. These two layers are a tiny fraction of
    # the network, so leaving them float costs ~nothing in size/speed.
    import re
    for module_name, _ in model.named_modules():
        if re.search(r"features\.[01]$", module_name):
            qconfig_mapping.set_module_name(module_name, None)
    example_inputs = (next(iter(calibration_data_loader))[0][:1],)
    prepared_model = quantize_fx.prepare_fx(model, qconfig_mapping, example_inputs)

    # 2. Calibrate: run representative data through the model so the observers
    #    can record activation ranges (no backprop needed)
    print(f"Calibrating on {calibration_num_batches} batch(es)...")
    prepared_model.eval()
    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(
            tqdm(calibration_data_loader, total=calibration_num_batches, desc="Calibration")
        ):
            if batch_idx >= calibration_num_batches:
                break
            prepared_model(images)

    # 3. Convert: replace observed modules with quantized (int8) implementations
    quantized_model = quantize_fx.convert_fx(prepared_model)

    return quantized_model