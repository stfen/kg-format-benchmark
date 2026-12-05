"""Pick where a model runs and in which precision."""

import torch


def pick_device() -> str:
    """The fastest available device: an NVIDIA GPU ('cuda'), an Apple GPU ('mps'), else 'cpu'."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def dtype_for(device: str) -> torch.dtype:
    """Half precision on GPUs (fits small GPUs, as in legacy), full precision on the CPU."""
    return torch.float32 if device == "cpu" else torch.float16


DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def resolve_dtype(name: str) -> torch.dtype | None:
    """A configured precision by name; None for 'auto' (then `dtype_for(device)` decides)."""
    return None if name == "auto" else DTYPES[name]


def empty_cache(device: str) -> None:
    """Release memory the device's allocator keeps cached after a model is deleted."""
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
