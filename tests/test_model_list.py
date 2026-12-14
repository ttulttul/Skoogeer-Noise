import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_list import ModelsList  # noqa: E402


def test_models_list_declares_list_valued_model_output():
    node = ModelsList()
    inputs = node.INPUT_TYPES()

    assert node.RETURN_TYPES == ("MODEL",)
    assert node.OUTPUT_IS_LIST == (True,)
    assert inputs["required"]["model_1"][0] == "MODEL"
    assert inputs["required"]["model_2"][0] == "MODEL"
    assert inputs["optional"]["model_50"][0] == "MODEL"


def test_models_list_returns_models_in_socket_order_and_skips_missing_optionals():
    node = ModelsList()
    model_1 = object()
    model_2 = object()
    model_4 = object()

    (models,) = node.models_list(model_1, model_2, model_4=model_4)

    assert models == [model_1, model_2, model_4]


def test_comfyui_ksampler_model_input_is_list_mappable():
    comfyui_root = PROJECT_ROOT.parent / "ComfyUI"
    execution_source = (comfyui_root / "execution.py").read_text(encoding="utf-8")
    nodes_source = (comfyui_root / "nodes.py").read_text(encoding="utf-8")

    assert 'input_is_list = getattr(obj, "INPUT_IS_LIST", False)' in execution_source
    assert "for i in range(max_len_input):" in execution_source
    assert "input_dict = slice_dict(input_data_all, i)" in execution_source
    assert "output_is_list = obj.OUTPUT_IS_LIST" in execution_source
    assert '"model": ("MODEL"' in nodes_source
    assert "class KSampler:" in nodes_source
    assert "INPUT_IS_LIST" not in nodes_source[
        nodes_source.index("class KSampler:"):nodes_source.index("class KSamplerAdvanced:")
    ]

    models = ["model-a", "model-b", "model-c"]
    input_data_all = {
        "model": models,
        "seed": [123],
        "steps": [20],
    }
    max_len_input = max(len(values) for values in input_data_all.values())

    def slice_dict(values_by_name, index):
        return {
            key: values[index if len(values) > index else -1]
            for key, values in values_by_name.items()
        }

    ksampler_calls = [slice_dict(input_data_all, index) for index in range(max_len_input)]

    assert [call["model"] for call in ksampler_calls] == models
    assert [call["seed"] for call in ksampler_calls] == [123, 123, 123]
    assert [call["steps"] for call in ksampler_calls] == [20, 20, 20]


def test_diffusion_model_names_preserve_numeric_socket_order_gaps_and_duplicates():
    from src.model_list import _ordered_names

    assert _ordered_names({"unet_name_1": "a"}) == ["a"]
    assert _ordered_names({
        "unet_name_50": "a",
        "unet_name_10": "subfolder/b",
        "unet_name_2": "c",
        "unet_name_1": "a",
    }) == ["a", "c", "subfolder/b", "a"]


def test_diffusion_model_names_comfy_schema_and_loader_link(monkeypatch):
    import pytest

    folder_paths = pytest.importorskip("folder_paths")
    from comfy_execution.validation import validate_node_input
    from src.model_list import NODE_CLASS_MAPPINGS

    options = ["a.safetensors", "folder/b.safetensors"]
    monkeypatch.setattr(folder_paths, "get_filename_list", {"diffusion_models": options}.__getitem__)
    node = NODE_CLASS_MAPPINGS["SkoogeerDiffusionModelNames"]
    template = node.INPUT_TYPES()["required"]["names"][1]["template"]
    assert template["min"] == 0
    assert template["names"][0] == "unet_name_1"
    assert template["names"][-1] == "unet_name_50"
    combo, config = template["input"]["required"]["unet_name"]
    assert combo == "COMBO"
    assert config["forceInput"] is False
    assert config["default"] == "(skip)"
    assert config["options"] == ["(skip)", *options]
    assert node.execute({
        "unet_name_1": options[0],
        "unet_name_2": "(skip)",
        "unet_name_3": options[1],
        "unet_name_4": "(skip)",
    }).result == (options,)
    with pytest.raises(ValueError, match="at least one"):
        node.execute({"unet_name_1": "(skip)"})
    assert node.OUTPUT_IS_LIST == [True]
    assert node.RETURN_NAMES == ["unet_name"]
    output = node.RETURN_TYPES[0]
    assert validate_node_input(output, options)
    assert validate_node_input(output, "COMBO")
    assert not validate_node_input(output, ["default", "fp8_e4m3fn"])
    assert not validate_node_input(output, "MODEL")
    assert node.execute({"unet_name_1": options[1]}).result == ([options[1]],)
