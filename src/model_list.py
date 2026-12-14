from __future__ import annotations

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

_MAX_MODELS = 50


class ModelsList:
    CATEGORY = "model/batch"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "models_list"
    DESCRIPTION = "Combines multiple MODEL inputs into a list for downstream list-mapped nodes such as KSampler."

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Dict[str, tuple]]:
        required = {
            "model_1": ("MODEL", {"tooltip": "First model patcher object to include in the output list."}),
            "model_2": ("MODEL", {"tooltip": "Second model patcher object to include in the output list."}),
        }
        optional = {
            f"model_{index}": (
                "MODEL",
                {"tooltip": f"Optional model patcher object #{index} to append to the output list."},
            )
            for index in range(3, _MAX_MODELS + 1)
        }
        return {"required": required, "optional": optional}

    def models_list(self, model_1: Any, model_2: Any, **optional_models: Any):
        models = [model_1, model_2]
        for index in range(3, _MAX_MODELS + 1):
            key = f"model_{index}"
            if key in optional_models and optional_models[key] is not None:
                models.append(optional_models[key])

        if not models:
            raise ValueError("Models List requires at least one MODEL input.")

        logger.info("ModelsList emitted %d MODEL objects as a list output.", len(models))
        return (models,)


NODE_CLASS_MAPPINGS = {
    "ModelsList": ModelsList,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ModelsList": "Models List",
}


_SKIP_MODEL = "(skip)"
_UNET_INPUTS = [f"unet_name_{index}" for index in range(1, _MAX_MODELS + 1)]


def _ordered_names(names: dict[str, str]) -> list[str]:
    return [names[key] for key in _UNET_INPUTS if key in names and names[key] != _SKIP_MODEL]


try:
    import folder_paths
    from comfy_api.latest import io
except ImportError:  # Standalone tests can still use ModelsList without ComfyUI.
    pass
else:
    class _DiffusionModelCombo(str):
        # ComfyUI compares linked types with !=. UNETLoader still declares its
        # combo as a filename list, while V3 nodes declare the string "COMBO".
        def __ne__(self, other):
            if isinstance(other, list):
                return other != folder_paths.get_filename_list("diffusion_models")
            return super().__ne__(other)

    class _DiffusionModelOutput(io.Combo.Output):
        io_type = _DiffusionModelCombo("COMBO")

    class DiffusionModelNames(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            options = folder_paths.get_filename_list("diffusion_models")
            template = io.Autogrow.TemplateNames(
                input=io.Combo.Input(
                    "unet_name", options=[_SKIP_MODEL, *options], default=_SKIP_MODEL
                ),
                names=_UNET_INPUTS,
                # ComfyUI adds one spare socket. Start with only that socket so
                # restoring the first link does not create a duplicate second widget.
                min=0,
            )
            # Autogrow forces sockets only. Primitive needs a backing combo widget
            # both to discover the choices and to send its value in the prompt.
            template.input.force_input = False
            return io.Schema(
                node_id="SkoogeerDiffusionModelNames",
                display_name="Diffusion Model Names",
                category="model/batch",
                description="Connect the list to Load Diffusion Model to load each model in order.",
                inputs=[io.Autogrow.Input("names", template=template)],
                outputs=[_DiffusionModelOutput("unet_name", options=options, is_output_list=True)],
            )

        @classmethod
        def execute(cls, names: io.Autogrow.Type) -> io.NodeOutput:
            selected = _ordered_names(names)
            if not selected:
                raise ValueError("Select at least one diffusion model.")
            return io.NodeOutput(selected)

    NODE_CLASS_MAPPINGS["SkoogeerDiffusionModelNames"] = DiffusionModelNames
    NODE_DISPLAY_NAME_MAPPINGS["SkoogeerDiffusionModelNames"] = "Diffusion Model Names"
