import pathlib
import sys

import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_merge_multiple import ModelMergeMultiple


class Model:
    def __init__(self, value):
        self.value = value

    def clone(self):
        return Model(self.value)

    def get_key_patches(self, prefix):
        assert prefix == "diffusion_model."
        return {prefix + "weight": self.value}

    def add_patches(self, patches, strength_patch, strength_model):
        self.value = self.value * strength_model + patches["diffusion_model.weight"] * strength_patch


def test_initial_inputs_and_dynamic_lookup():
    inputs = ModelMergeMultiple.INPUT_TYPES()
    assert list(inputs["required"]) == ["MODEL_1", "WEIGHT_1", "MODEL_2", "WEIGHT_2"]
    optional = inputs["optional"]
    assert list(optional) == ["MODEL_3"]
    assert "WEIGHT_3" in optional
    assert optional["WEIGHT_3"] == inputs["required"]["WEIGHT_1"]
    assert "MODEL_51" in optional and optional["MODEL_51"] == ("MODEL",)


def test_two_models_match_simple_merge_and_leave_inputs_unchanged():
    a, b = Model(4), Model(8)
    (result,) = ModelMergeMultiple().merge(a, 3, b, 1)
    assert result.value == 5
    assert (a.value, b.value) == (4, 8)


def test_sparse_inputs_normalize_only_connected_weights():
    (result,) = ModelMergeMultiple().merge(
        Model(4), 2, Model(8), 1, WEIGHT_3=100, MODEL_4=Model(12), WEIGHT_4=1
    )
    assert result.value == pytest.approx(7)


def test_zero_weights_and_default_optional_weight():
    (result,) = ModelMergeMultiple().merge(Model(4), 0, Model(8), 0, MODEL_3=Model(12))
    assert result.value == 12


@pytest.mark.parametrize("weight", [0, -1, float("nan"), float("inf")])
def test_invalid_weights(weight):
    with pytest.raises(ValueError, match="weight"):
        ModelMergeMultiple().merge(Model(4), 0, Model(8), weight)
