"""Run configuration: compute device selection.

Choose with the --device flag on experiment scripts or the NNDL_DEVICE environment variable:
  auto (default) -> cuda if available, else mps (Apple GPU), else cpu
  cpu | mps | cuda | cuda:1 ...
"""
from __future__ import annotations

import os

import torch


def get_device(pref: str | None = None) -> torch.device:
    pref = (pref or os.environ.get("NNDL_DEVICE", "auto")).lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if pref == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    return torch.device(pref)


def add_device_arg(parser):
    parser.add_argument("--device", default=None,
                        help="auto | cpu | mps | cuda (default: $NNDL_DEVICE or auto)")
    return parser
