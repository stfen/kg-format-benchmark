"""Pick where a model runs and in which precision, and place its parts on devices."""

from collections.abc import Iterable
from typing import Any, Literal

import torch
from torch import nn

type Offload = Literal["per_layer_embeddings"]
type DeviceMap = dict[str, str]  # module name -> device; "" is every module not listed

PER_LAYER_EMBEDDING_MODULE = "embed_tokens_per_layer"  # Gemma 4's per-layer embedding table in `transformers`
UNUSED_TOWERS = frozenset({"vision_tower", "audio_tower"})  # encoders of image/audio inputs; prompts are text only


def pick_device() -> str:
    """The fastest available device: an NVIDIA GPU ('cuda'), an Apple GPU ('mps'), else 'cpu'."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def dtype_for(device: str) -> torch.dtype:
    """bfloat16 on NVIDIA GPUs, float16 on Apple GPUs, full precision on the CPU."""
    return {"cpu": torch.float32, "mps": torch.float16}.get(device, torch.bfloat16)


DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def resolve_dtype(name: str) -> torch.dtype | None:
    """A configured precision by name; None for 'auto' (then `dtype_for(device)` decides)."""
    return None if name == "auto" else DTYPES[name]


def effective_dtype(name: str, device: str) -> torch.dtype:
    """The precision a model is loaded in: the configured one, or for 'auto' the device's default."""
    return resolve_dtype(name) or dtype_for(device)


def offload_device_map(module_names: Iterable[str], device: str, offload: Offload | None) -> DeviceMap:
    """Where each part of a model goes: everything on `device`, except the modules kept on the CPU.

    Image and audio encoders (`UNUSED_TOWERS`) always stay on the CPU, since text prompts never run them.
    `per_layer_embeddings` also keeps every per-layer embedding table (`embed_tokens_per_layer`) on the CPU.
    """
    names = list(module_names)
    towers = [name for name in names if name.rpartition(".")[2] in UNUSED_TOWERS]
    device_map = {"": device} | dict.fromkeys(towers, "cpu")
    if offload is None:
        return device_map
    offloaded = [name for name in names if name.rpartition(".")[2] == PER_LAYER_EMBEDDING_MODULE]
    if not offloaded:
        raise ValueError(f"offload {offload!r}: the model has no `{PER_LAYER_EMBEDDING_MODULE}` module")
    return device_map | dict.fromkeys(offloaded, "cpu")


def place_modules(model: nn.Module, device_map: DeviceMap) -> nn.Module:
    """Move the model to `device_map[""]` and every listed module to its own device.

    A listed module runs on its own device: its inputs are moved there and its output back to the main
    device, so only the looked-up rows cross devices, never its weights. The listed modules become the last ones of
    their parents: `transformers` takes the device of a model's first parameter for the model's device, and in
    Gemma 4 the image encoder comes first.
    """
    main_device = device_map[""]
    offloaded = {name: model.get_submodule(name) for name in device_map if name}
    for name in offloaded:
        delattr(*_slot(model, name))
    model.to(main_device)
    for name, module in offloaded.items():
        setattr(*_slot(model, name), module.to(device_map[name]))
        _run_on(module, device_map[name], main_device)
    return model


def empty_cache(device: str) -> None:
    """Release memory the device's allocator keeps cached after a model is deleted."""
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def _slot(model: nn.Module, name: str) -> tuple[nn.Module, str]:
    """Where the submodule called `name` (a dotted path) is attached: its parent module and its attribute name there."""
    parent, _, child = name.rpartition(".")
    return model.get_submodule(parent), child


def _run_on(module: nn.Module, device: str, output_device: str) -> None:
    """Make `module` take its tensor inputs on `device` and hand its output to `output_device`."""

    def inputs_to_device(_module: nn.Module, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
        """The positional inputs, with tensors moved to the module's device."""
        return tuple(value.to(device) if isinstance(value, torch.Tensor) else value for value in inputs)

    def output_to_device(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
        """The output, moved to the device of the rest of the model if it is a tensor."""
        return output.to(output_device) if isinstance(output, torch.Tensor) else output

    module.register_forward_pre_hook(inputs_to_device)
    module.register_forward_hook(output_to_device)
