"""Tests for the Image Channel Match node."""

import pathlib
import sys

import pytest
import torch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.image_channel_match import COLOR_SPACES, ImageChannelMatch  # noqa: E402


def _random_image(seed: int, batch: int = 1, height: int = 16, width: int = 16) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.rand((batch, height, width, 3), generator=generator)


def test_inputs_and_outputs() -> None:
    """The node mirrors Latent Channel Match with an extra color_space choice."""
    inputs = ImageChannelMatch.INPUT_TYPES()
    assert list(inputs["required"]) == ["target", "reference", "color_space", "mix"]
    assert list(inputs["optional"]) == ["mask"]
    assert ImageChannelMatch.RETURN_TYPES == ("IMAGE",)
    assert set(inputs["required"]["color_space"][0]) == {
        "oklab", "oklch", "cielab", "cielch", "xyz", "srgb",
        "display_p3", "adobe_rgb", "cmyk", "acescg", "linear_srgb",
    }


@pytest.mark.parametrize("key", list(COLOR_SPACES))
def test_round_trip_is_lossless(key: str) -> None:
    """Converting into each space and back returns the original sRGB pixels."""
    space = COLOR_SPACES[key]
    image = _random_image(1).movedim(-1, 1).double()
    restored = space.inverse(space.forward(image))
    assert torch.allclose(restored, image, atol=1e-6)


def test_known_values() -> None:
    """Spot-check white and primaries against published conversions."""
    white = torch.ones(1, 3, 1, 1, dtype=torch.float64)
    lab = COLOR_SPACES["cielab"].forward(white).flatten()
    assert torch.allclose(lab, torch.tensor([100.0, 0.0, 0.0], dtype=torch.float64), atol=1e-6)
    oklab = COLOR_SPACES["oklab"].forward(white).flatten()
    assert torch.allclose(oklab, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64), atol=1e-4)

    red = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).view(1, 3, 1, 1)
    lab_red = COLOR_SPACES["cielab"].forward(red).flatten()
    assert torch.allclose(lab_red, torch.tensor([53.24, 80.09, 67.20], dtype=torch.float64), atol=0.05)
    acescg_red = COLOR_SPACES["acescg"].forward(red).flatten()
    assert torch.allclose(acescg_red, torch.tensor([0.6131, 0.0702, 0.0206], dtype=torch.float64), atol=1e-3)
    p3_red = COLOR_SPACES["display_p3"].forward(red).flatten()
    assert torch.allclose(p3_red, torch.tensor([0.9175, 0.2003, 0.1386], dtype=torch.float64), atol=1e-3)


@pytest.mark.parametrize("key", [k for k, s in COLOR_SPACES.items() if s.hue_channel is None and k != "cmyk"])
def test_matched_stats_equal_reference_in_space(key: str) -> None:
    """With clamping out of the way, matched channel stats equal the reference's in that space."""
    target = _random_image(2) * 0.5 + 0.25
    reference = _random_image(3) * 0.4 + 0.3
    (out,) = ImageChannelMatch().match(target=target, reference=reference, color_space=key, mix=1.0)

    space = COLOR_SPACES[key]
    out_values = space.forward(out.movedim(-1, 1).double())
    ref_values = space.forward(reference.movedim(-1, 1).double())
    assert torch.allclose(out_values.mean(dim=(2, 3)), ref_values.mean(dim=(2, 3)), atol=2e-3 * ref_values.abs().max())
    assert torch.allclose(
        out_values.std(dim=(2, 3), unbiased=False),
        ref_values.std(dim=(2, 3), unbiased=False),
        atol=2e-3 * ref_values.abs().max(),
    )


def test_cmyk_moves_stats_toward_reference() -> None:
    """CMYK has four channels for three RGB values, so matching is approximate but close."""
    target = _random_image(2) * 0.5 + 0.25
    reference = _random_image(3) * 0.4 + 0.3
    (out,) = ImageChannelMatch().match(target=target, reference=reference, color_space="cmyk", mix=1.0)

    space = COLOR_SPACES["cmyk"]
    out_mean = space.forward(out.movedim(-1, 1).double()).mean(dim=(2, 3))
    ref_mean = space.forward(reference.movedim(-1, 1).double()).mean(dim=(2, 3))
    tgt_mean = space.forward(target.movedim(-1, 1).double()).mean(dim=(2, 3))
    assert (out_mean - ref_mean).abs().max() < 0.01
    assert (out_mean - ref_mean).abs().max() < (tgt_mean - ref_mean).abs().max()


@pytest.mark.parametrize("key", ["oklch", "cielch"])
def test_polar_spaces_move_hue_toward_reference(key: str) -> None:
    """A reddish target matched to a bluish reference ends up bluish."""
    target = torch.zeros(1, 8, 8, 3)
    target[..., 0] = 0.8
    target[..., 1] = 0.3 + 0.1 * torch.rand(1, 8, 8)
    target[..., 2] = 0.2
    reference = torch.zeros(1, 8, 8, 3)
    reference[..., 0] = 0.2
    reference[..., 1] = 0.3 + 0.1 * torch.rand(1, 8, 8)
    reference[..., 2] = 0.8

    (out,) = ImageChannelMatch().match(target=target, reference=reference, color_space=key, mix=1.0)
    mean = out.mean(dim=(0, 1, 2))
    assert mean[2] > mean[0]


def test_identical_images_are_unchanged() -> None:
    """Matching an image to itself is a no-op in every space."""
    image = _random_image(4)
    for key in COLOR_SPACES:
        (out,) = ImageChannelMatch().match(target=image, reference=image, color_space=key, mix=1.0)
        assert torch.allclose(out, image, atol=1e-4), key


def test_mix_mask_alpha_and_broadcast() -> None:
    """mix=0 keeps the target, the mask limits changes, alpha passes through, one reference broadcasts."""
    target = torch.cat([_random_image(5, batch=2), torch.full((2, 16, 16, 1), 0.5)], dim=-1)
    reference = _random_image(6, height=8, width=12)

    (unchanged,) = ImageChannelMatch().match(target=target, reference=reference, color_space="cielab", mix=0.0)
    assert torch.allclose(unchanged, target, atol=1e-6)

    mask = torch.zeros(16, 16)
    mask[:, :8] = 1.0
    (out,) = ImageChannelMatch().match(
        target=target, reference=reference, color_space="cielab", mix=1.0, mask=mask
    )
    assert out.shape == target.shape
    assert torch.equal(out[..., 3], target[..., 3])
    assert torch.allclose(out[:, :, 8:, :3], target[:, :, 8:, :3])
    assert not torch.allclose(out[:, :, :8, :3], target[:, :, :8, :3])
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_rejects_mismatched_reference_batch() -> None:
    with pytest.raises(ValueError, match="batch"):
        ImageChannelMatch().match(
            target=_random_image(7, batch=3), reference=_random_image(8, batch=2), color_space="oklab", mix=1.0
        )
