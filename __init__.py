from __future__ import annotations

import importlib.util
import pathlib
import sys
from types import ModuleType
from typing import Any, Dict


def _load_module_from_path(module_name: str, path: pathlib.Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"Unable to load module '{module_name}' from '{path}'.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


if __package__:
    from .src.latent_channel_stats_preview import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as STATS_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as STATS_DISPLAY_NAME_MAPPINGS,
    )
    from .src.latent_mesh_drag import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as DRAG_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as DRAG_DISPLAY_NAME_MAPPINGS,
    )
    from .src.seeded_noise import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as NOISE_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as NOISE_DISPLAY_NAME_MAPPINGS,
    )
    from .src.mustache_templates import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as MUSTACHE_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as MUSTACHE_DISPLAY_NAME_MAPPINGS,
    )
    from .src.fluid_advection import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as FLUID_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as FLUID_DISPLAY_NAME_MAPPINGS,
    )
    from .src.latent_frequency_domain import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as FREQ_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as FREQ_DISPLAY_NAME_MAPPINGS,
    )
    from .src.latent_channel_space_ops import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as CHANNEL_OP_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as CHANNEL_OP_DISPLAY_NAME_MAPPINGS,
    )
    from .src.latent_to_image import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as LATENT_TO_IMAGE_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as LATENT_TO_IMAGE_DISPLAY_NAME_MAPPINGS,
    )
    from .src.qwen_noise_nodes import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as QWEN_NOISE_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as QWEN_NOISE_DISPLAY_NAME_MAPPINGS,
    )
    from .src.rotorquant_attention import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as ROTORQUANT_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as ROTORQUANT_DISPLAY_NAME_MAPPINGS,
    )
    from .src.turboquant_attention import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as TURBOQUANT_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as TURBOQUANT_DISPLAY_NAME_MAPPINGS,
    )
    from .src.model_list import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as MODEL_LIST_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as MODEL_LIST_DISPLAY_NAME_MAPPINGS,
    )
    from .src.model_merge_multiple import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as MODEL_MERGE_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as MODEL_MERGE_DISPLAY_NAME_MAPPINGS,
    )
    from .src.float_range import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as FLOAT_RANGE_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as FLOAT_RANGE_DISPLAY_NAME_MAPPINGS,
    )
    from .src.random_float import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as RANDOM_FLOAT_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as RANDOM_FLOAT_DISPLAY_NAME_MAPPINGS,
    )
    from .src.image_compare import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as IMAGE_COMPARE_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as IMAGE_COMPARE_DISPLAY_NAME_MAPPINGS,
    )
    from .src.mask_bounding_box import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as BOUNDING_BOX_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as BOUNDING_BOX_DISPLAY_NAME_MAPPINGS,
    )
    from .src.image_channel_match import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as IMAGE_CHANNEL_MATCH_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as IMAGE_CHANNEL_MATCH_DISPLAY_NAME_MAPPINGS,
    )
    from .src.text_overlay import (  # type: ignore[attr-defined] # noqa: F401
        NODE_CLASS_MAPPINGS as TEXT_OVERLAY_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as TEXT_OVERLAY_DISPLAY_NAME_MAPPINGS,
    )
else:  # pragma: no cover - direct execution fallback
    _ROOT_DIR = pathlib.Path(__file__).resolve().parent
    _load_module_from_path("masking", _ROOT_DIR / "src" / "masking.py")
    stats_module = _load_module_from_path(
        "latent_channel_stats_preview", _ROOT_DIR / "src" / "latent_channel_stats_preview.py"
    )
    drag_module = _load_module_from_path("latent_mesh_drag", _ROOT_DIR / "src" / "latent_mesh_drag.py")
    noise_module = _load_module_from_path("seeded_noise", _ROOT_DIR / "src" / "seeded_noise.py")
    mustache_module = _load_module_from_path("mustache_templates", _ROOT_DIR / "src" / "mustache_templates.py")
    fluid_module = _load_module_from_path("fluid_advection", _ROOT_DIR / "src" / "fluid_advection.py")
    freq_module = _load_module_from_path(
        "latent_frequency_domain", _ROOT_DIR / "src" / "latent_frequency_domain.py"
    )
    channel_op_module = _load_module_from_path(
        "latent_channel_space_ops", _ROOT_DIR / "src" / "latent_channel_space_ops.py"
    )
    latent_to_image_module = _load_module_from_path("latent_to_image", _ROOT_DIR / "src" / "latent_to_image.py")
    qwen_noise_module = _load_module_from_path("qwen_noise_nodes", _ROOT_DIR / "src" / "qwen_noise_nodes.py")
    rotorquant_module = _load_module_from_path("rotorquant_attention", _ROOT_DIR / "src" / "rotorquant_attention.py")
    turboquant_module = _load_module_from_path("turboquant_attention", _ROOT_DIR / "src" / "turboquant_attention.py")
    model_list_module = _load_module_from_path("model_list", _ROOT_DIR / "src" / "model_list.py")
    merge_module = _load_module_from_path("model_merge_multiple", _ROOT_DIR / "src" / "model_merge_multiple.py")
    float_range_module = _load_module_from_path("float_range", _ROOT_DIR / "src" / "float_range.py")
    random_float_module = _load_module_from_path("random_float", _ROOT_DIR / "src" / "random_float.py")
    image_compare_module = _load_module_from_path("image_compare", _ROOT_DIR / "src" / "image_compare.py")
    bounding_box_module = _load_module_from_path("mask_bounding_box", _ROOT_DIR / "src" / "mask_bounding_box.py")
    image_channel_match_module = _load_module_from_path(
        "image_channel_match", _ROOT_DIR / "src" / "image_channel_match.py"
    )
    text_overlay_module = _load_module_from_path(
        "text_overlay", _ROOT_DIR / "src" / "text_overlay.py"
    )

    STATS_NODE_CLASS_MAPPINGS = getattr(stats_module, "NODE_CLASS_MAPPINGS")
    STATS_DISPLAY_NAME_MAPPINGS = getattr(stats_module, "NODE_DISPLAY_NAME_MAPPINGS")
    DRAG_NODE_CLASS_MAPPINGS = getattr(drag_module, "NODE_CLASS_MAPPINGS")
    DRAG_DISPLAY_NAME_MAPPINGS = getattr(drag_module, "NODE_DISPLAY_NAME_MAPPINGS")
    NOISE_NODE_CLASS_MAPPINGS = getattr(noise_module, "NODE_CLASS_MAPPINGS")
    NOISE_DISPLAY_NAME_MAPPINGS = getattr(noise_module, "NODE_DISPLAY_NAME_MAPPINGS")
    MUSTACHE_NODE_CLASS_MAPPINGS = getattr(mustache_module, "NODE_CLASS_MAPPINGS")
    MUSTACHE_DISPLAY_NAME_MAPPINGS = getattr(mustache_module, "NODE_DISPLAY_NAME_MAPPINGS")
    FLUID_NODE_CLASS_MAPPINGS = getattr(fluid_module, "NODE_CLASS_MAPPINGS")
    FLUID_DISPLAY_NAME_MAPPINGS = getattr(fluid_module, "NODE_DISPLAY_NAME_MAPPINGS")
    FREQ_NODE_CLASS_MAPPINGS = getattr(freq_module, "NODE_CLASS_MAPPINGS")
    FREQ_DISPLAY_NAME_MAPPINGS = getattr(freq_module, "NODE_DISPLAY_NAME_MAPPINGS")
    CHANNEL_OP_NODE_CLASS_MAPPINGS = getattr(channel_op_module, "NODE_CLASS_MAPPINGS")
    CHANNEL_OP_DISPLAY_NAME_MAPPINGS = getattr(channel_op_module, "NODE_DISPLAY_NAME_MAPPINGS")
    LATENT_TO_IMAGE_NODE_CLASS_MAPPINGS = getattr(latent_to_image_module, "NODE_CLASS_MAPPINGS")
    LATENT_TO_IMAGE_DISPLAY_NAME_MAPPINGS = getattr(latent_to_image_module, "NODE_DISPLAY_NAME_MAPPINGS")
    QWEN_NOISE_NODE_CLASS_MAPPINGS = getattr(qwen_noise_module, "NODE_CLASS_MAPPINGS")
    QWEN_NOISE_DISPLAY_NAME_MAPPINGS = getattr(qwen_noise_module, "NODE_DISPLAY_NAME_MAPPINGS")
    ROTORQUANT_NODE_CLASS_MAPPINGS = getattr(rotorquant_module, "NODE_CLASS_MAPPINGS")
    ROTORQUANT_DISPLAY_NAME_MAPPINGS = getattr(rotorquant_module, "NODE_DISPLAY_NAME_MAPPINGS")
    TURBOQUANT_NODE_CLASS_MAPPINGS = getattr(turboquant_module, "NODE_CLASS_MAPPINGS")
    TURBOQUANT_DISPLAY_NAME_MAPPINGS = getattr(turboquant_module, "NODE_DISPLAY_NAME_MAPPINGS")
    MODEL_LIST_NODE_CLASS_MAPPINGS = getattr(model_list_module, "NODE_CLASS_MAPPINGS")
    MODEL_LIST_DISPLAY_NAME_MAPPINGS = getattr(model_list_module, "NODE_DISPLAY_NAME_MAPPINGS")
    MODEL_MERGE_NODE_CLASS_MAPPINGS = getattr(merge_module, "NODE_CLASS_MAPPINGS")
    MODEL_MERGE_DISPLAY_NAME_MAPPINGS = getattr(merge_module, "NODE_DISPLAY_NAME_MAPPINGS")
    FLOAT_RANGE_NODE_CLASS_MAPPINGS = getattr(float_range_module, "NODE_CLASS_MAPPINGS")
    FLOAT_RANGE_DISPLAY_NAME_MAPPINGS = getattr(float_range_module, "NODE_DISPLAY_NAME_MAPPINGS")
    RANDOM_FLOAT_NODE_CLASS_MAPPINGS = getattr(random_float_module, "NODE_CLASS_MAPPINGS")
    RANDOM_FLOAT_DISPLAY_NAME_MAPPINGS = getattr(random_float_module, "NODE_DISPLAY_NAME_MAPPINGS")
    IMAGE_COMPARE_NODE_CLASS_MAPPINGS = getattr(image_compare_module, "NODE_CLASS_MAPPINGS")
    IMAGE_COMPARE_DISPLAY_NAME_MAPPINGS = getattr(image_compare_module, "NODE_DISPLAY_NAME_MAPPINGS")
    BOUNDING_BOX_NODE_CLASS_MAPPINGS = getattr(bounding_box_module, "NODE_CLASS_MAPPINGS")
    BOUNDING_BOX_DISPLAY_NAME_MAPPINGS = getattr(bounding_box_module, "NODE_DISPLAY_NAME_MAPPINGS")
    IMAGE_CHANNEL_MATCH_NODE_CLASS_MAPPINGS = getattr(image_channel_match_module, "NODE_CLASS_MAPPINGS")
    TEXT_OVERLAY_NODE_CLASS_MAPPINGS = getattr(text_overlay_module, "NODE_CLASS_MAPPINGS")
    IMAGE_CHANNEL_MATCH_DISPLAY_NAME_MAPPINGS = getattr(image_channel_match_module, "NODE_DISPLAY_NAME_MAPPINGS")
    TEXT_OVERLAY_DISPLAY_NAME_MAPPINGS = getattr(text_overlay_module, "NODE_DISPLAY_NAME_MAPPINGS")

NODE_CLASS_MAPPINGS: Dict[str, Any] = {
    **DRAG_NODE_CLASS_MAPPINGS,
    **CHANNEL_OP_NODE_CLASS_MAPPINGS,
    **FLUID_NODE_CLASS_MAPPINGS,
    **FREQ_NODE_CLASS_MAPPINGS,
    **MUSTACHE_NODE_CLASS_MAPPINGS,
    **NOISE_NODE_CLASS_MAPPINGS,
    **LATENT_TO_IMAGE_NODE_CLASS_MAPPINGS,
    **QWEN_NOISE_NODE_CLASS_MAPPINGS,
    **ROTORQUANT_NODE_CLASS_MAPPINGS,
    **TURBOQUANT_NODE_CLASS_MAPPINGS,
    **MODEL_LIST_NODE_CLASS_MAPPINGS,
    **MODEL_MERGE_NODE_CLASS_MAPPINGS,
    **FLOAT_RANGE_NODE_CLASS_MAPPINGS,
    **RANDOM_FLOAT_NODE_CLASS_MAPPINGS,
    **IMAGE_COMPARE_NODE_CLASS_MAPPINGS,
    **BOUNDING_BOX_NODE_CLASS_MAPPINGS,
    **IMAGE_CHANNEL_MATCH_NODE_CLASS_MAPPINGS,
    **TEXT_OVERLAY_NODE_CLASS_MAPPINGS,
    **STATS_NODE_CLASS_MAPPINGS,
}
NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {
    **DRAG_DISPLAY_NAME_MAPPINGS,
    **CHANNEL_OP_DISPLAY_NAME_MAPPINGS,
    **FLUID_DISPLAY_NAME_MAPPINGS,
    **FREQ_DISPLAY_NAME_MAPPINGS,
    **MUSTACHE_DISPLAY_NAME_MAPPINGS,
    **NOISE_DISPLAY_NAME_MAPPINGS,
    **LATENT_TO_IMAGE_DISPLAY_NAME_MAPPINGS,
    **QWEN_NOISE_DISPLAY_NAME_MAPPINGS,
    **ROTORQUANT_DISPLAY_NAME_MAPPINGS,
    **TURBOQUANT_DISPLAY_NAME_MAPPINGS,
    **MODEL_LIST_DISPLAY_NAME_MAPPINGS,
    **MODEL_MERGE_DISPLAY_NAME_MAPPINGS,
    **FLOAT_RANGE_DISPLAY_NAME_MAPPINGS,
    **RANDOM_FLOAT_DISPLAY_NAME_MAPPINGS,
    **IMAGE_COMPARE_DISPLAY_NAME_MAPPINGS,
    **BOUNDING_BOX_DISPLAY_NAME_MAPPINGS,
    **IMAGE_CHANNEL_MATCH_DISPLAY_NAME_MAPPINGS,
    **TEXT_OVERLAY_DISPLAY_NAME_MAPPINGS,
    **STATS_DISPLAY_NAME_MAPPINGS,
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
