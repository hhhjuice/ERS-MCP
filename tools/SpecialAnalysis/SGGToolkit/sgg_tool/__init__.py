"""SGG-ToolKit inference package (CUDA-only STAR engine)."""
import os

# The vendored engine pins tensors to the default CUDA stream/device, so a
# requested cuda:N must become cuda:0 before torch initializes CUDA. Package
# import runs ahead of any torch import in api/cli/server.
_requested = os.environ.get("RS_TOOL_DEVICE", "")
if _requested.startswith("cuda:"):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", _requested.split(":", 1)[1])
    os.environ["RS_TOOL_DEVICE"] = "cuda:0"
del _requested

__version__ = "0.2.0"
