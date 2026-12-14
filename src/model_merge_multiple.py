import math
import re

_WEIGHT = ("FLOAT", {"default": 1.0, "min": 0.0, "step": 0.01})


class _OptionalInputs(dict):
    """Advertise one spare socket and recognize additional inputs during execution."""

    def __contains__(self, key):
        return bool(re.fullmatch(r"(MODEL|WEIGHT)_([3-9]|[1-9]\d+)", key))

    def __missing__(self, key):
        if key not in self:
            raise KeyError(key)
        return _WEIGHT if key.startswith("WEIGHT_") else ("MODEL",)


class ModelMergeMultiple:
    CATEGORY = "model/merging"
    RETURN_TYPES = ("MODEL",)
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
            "optional": _OptionalInputs(MODEL_3=("MODEL",)),
        }

    def merge(self, MODEL_1, WEIGHT_1, MODEL_2, WEIGHT_2, **optional):
        pairs = [(MODEL_1, WEIGHT_1), (MODEL_2, WEIGHT_2)]
        for name, model in optional.items():
            if name.startswith("MODEL_") and model is not None:
                pairs.append((model, optional.get("WEIGHT_" + name[6:], 1.0)))

        merged = MODEL_1.clone()
        total = 0.0
        for index, (model, weight) in enumerate(pairs):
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
        return (merged,)


NODE_CLASS_MAPPINGS = {"ModelMergeMultiple": ModelMergeMultiple}
NODE_DISPLAY_NAME_MAPPINGS = {"ModelMergeMultiple": "Model Merge Multiple"}
