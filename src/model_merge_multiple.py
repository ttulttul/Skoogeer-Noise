import math
import re
from os import PathLike
from pathlib import PureWindowsPath

_WEIGHT = ("FLOAT", {"default": 1.0, "min": 0.0, "step": 0.01})


class _OptionalInputs(dict):
    """Advertise one spare socket and recognize additional inputs during execution."""

    def __contains__(self, key):
        return bool(re.fullmatch(r"(MODEL|WEIGHT)_([3-9]|[1-9]\d+)", key))

    def __missing__(self, key):
        if key not in self:
            raise KeyError(key)
        return _WEIGHT if key.startswith("WEIGHT_") else ("MODEL",)


def _filename(value):
    if isinstance(value, (str, PathLike)):
        return PureWindowsPath(str(value)).name.strip()
    return ""


def _loader_name(prompt, unique_id, socket):
    """Trace this socket only, stopping at a loader or an ambiguous model branch."""
    if not isinstance(prompt, dict):
        return ""
    node = prompt.get(str(unique_id))
    seen = set()
    while isinstance(node, dict):
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            break
        if socket is not None:
            link = inputs.get(socket)
            socket = None
        elif node.get("class_type") == "UNETLoader":
            return _filename(inputs.get("unet_name"))
        else:
            links = {key: value for key, value in inputs.items()
                     if isinstance(value, (list, tuple)) and len(value) == 2}
            models = [value for key, value in links.items() if key.lower().startswith("model")]
            candidates = models or list(links.values())
            if len(candidates) != 1:
                break
            link = candidates[0]
        if not isinstance(link, (list, tuple)) or len(link) != 2:
            break
        source = str(link[0])
        if source in seen:
            break
        seen.add(source)
        node = prompt.get(source)
    return ""


def _model_name(model, prompt, unique_id, socket):
    # ComfyUI keeps the loader and its positional arguments on cloned patchers.
    init = getattr(model, "cached_patcher_init", None)
    if isinstance(init, tuple) and len(init) >= 2:
        args = init[1]
        if isinstance(args, (tuple, list)) and args:
            name = _filename(args[0])
            if name:
                return name
    for attr in ("unet_name", "model_name", "model_path"):
        name = _filename(getattr(model, attr, None))
        if name:
            return name
    return _loader_name(prompt, unique_id, socket) or "Unknown"


def _weight_table(pairs, total, prompt, unique_id):
    rows = ["| Model | Normalized weight |", "| --- | ---: |"]
    for socket, model, weight in sorted(pairs, key=lambda pair: int(pair[0][6:])):
        name = _model_name(model, prompt, unique_id, socket)
        name = " ".join(name.splitlines()).replace("|", r"\|")
        rows.append(f"| {name} | {weight / total:.8g} |")
    return "\n".join(rows)


class ModelMergeMultiple:
    CATEGORY = "model/merging"
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("MODEL", "markdown")
    FUNCTION = "merge"
    DESCRIPTION = "Blend diffusion models using relative weights. Connect the last MODEL to add another."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "MODEL_1": ("MODEL",),
                "WEIGHT_1": _WEIGHT,
                "MODEL_2": ("MODEL",),
                "WEIGHT_2": _WEIGHT,
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
            "optional": _OptionalInputs(MODEL_3=("MODEL",)),
        }

    def merge(self, MODEL_1, WEIGHT_1, MODEL_2, WEIGHT_2, prompt=None, unique_id=None, **optional):
        pairs = [("MODEL_1", MODEL_1, WEIGHT_1), ("MODEL_2", MODEL_2, WEIGHT_2)]
        for name, model in optional.items():
            if re.fullmatch(r"MODEL_\d+", name) and model is not None:
                pairs.append((name, model, optional.get("WEIGHT_" + name[6:], 1.0)))

        merged = MODEL_1.clone()
        total = 0.0
        for index, (_, model, weight) in enumerate(pairs):
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("Model weights must be finite and non-negative.")
            if not weight:
                continue
            # Scale the previous blend by its share of the new total.
            previous = total
            total += weight
            if index:
                patches = model.get_key_patches("diffusion_model.")
                merged.add_patches(patches, weight / total, previous / total)

        if not total:
            raise ValueError("At least one model weight must be positive.")
        return merged, _weight_table(pairs, total, prompt, unique_id)


NODE_CLASS_MAPPINGS = {"ModelMergeMultiple": ModelMergeMultiple}
NODE_DISPLAY_NAME_MAPPINGS = {"ModelMergeMultiple": "Model Merge Multiple"}
