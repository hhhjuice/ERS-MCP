"""SatMAE-local CUDA capability check for the frozen numerical runtime."""

import torch

from rs_tool_contracts.execution import ToolFailure, check_cancelled
from rs_tool_contracts.method_runtime import select_device as _select_device


def _probe_cuda(device):
    """Run bounded float32 patch convolution and matrix kernels, then wait.

    Tensor storage is under 32 KiB; no model/checkpoint or backend flags change.
    Local tensors are released on return or unwinding a failed probe.
    """
    with torch.no_grad():
        image = torch.ones((1, 3, 16, 16), dtype=torch.float32, device=device)
        patches = torch.ones((8, 3, 16, 16), dtype=torch.float32, device=device)
        features = torch.nn.functional.conv2d(image, patches, stride=16)
        projection = torch.ones((8, 8), dtype=torch.float32, device=device)
        torch.mm(features.reshape(1, 8), projection)
        torch.cuda.synchronize(device)


def select_device(requested, cancel=None):
    """Return (actual device, optional reason), before any model is loaded.

    Only known kernel/runtime compatibility failures in this fixed probe permit
    auto to use CPU. OOM, cancellation, arbitrary errors and all later model or
    input failures retain their normal failure paths.
    """
    check_cancelled(cancel)
    device = _select_device(requested)
    if device.type != "cuda":
        return device, None
    try:
        _probe_cuda(device)
    except RuntimeError as error:
        check_cancelled(cancel)
        message = str(error).lower()
        # Initialization errors can include an underlying allocation failure.
        if "out of memory" in message or "cudnn_status_alloc_failed" in message:
            raise
        known = ("cudnn_status_not_initialized", "cudnn_status_arch_mismatch",
                 "no kernel image is available for execution on the device",
                 "cuda error: invalid device function")
        if not any(marker in message for marker in known):
            raise
        reason = f"SatMAE CUDA capability probe failed on {device}: {error}"
        if requested != "auto":
            raise ToolFailure("DEVICE_UNAVAILABLE", reason,
                              "Choose CPU or deploy a compatible CUDA runtime.") from error
        return torch.device("cpu"), reason
    check_cancelled(cancel)
    return device, None
