"""Minimal inference-time compatibility shim for the removed apex.amp import.

The vendored maskrcnn_benchmark layers import ``amp.float_function`` from
NVIDIA apex, which only matters for mixed-precision training. This deployment
runs frozen fp32 inference, so the decorator is the identity. Upgrading to a
real apex build remains an option recorded in SOURCE.md; this shim keeps the
vendored sources byte-faithful otherwise.
"""


def float_function(fn):
    return fn


def half_function(fn):
    return fn
