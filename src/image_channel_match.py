"""Image Channel Match: transfer per-channel mean/std from a reference image in a chosen colour space."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Dict, Optional, Tuple

import torch

try:
    from .masking import blend_with_mask, prepare_mask_nchw
except ImportError:  # pragma: no cover - fallback for direct module loading
    from masking import blend_with_mask, prepare_mask_nchw

logger = logging.getLogger(__name__)

_EPS = 1e-6

# ---------------------------------------------------------------------------
# Matrix construction from primaries and white points
# ---------------------------------------------------------------------------

_Chromaticity = Tuple[float, float]

_D65: _Chromaticity = (0.3127, 0.3290)
_ACES_WHITE: _Chromaticity = (0.32168, 0.33767)

_BRADFORD = (
    (0.8951, 0.2664, -0.1614),
    (-0.7502, 1.7135, 0.0367),
    (0.0389, -0.0685, 1.0296),
)


def _xy_to_xyz(xy: _Chromaticity) -> torch.Tensor:
    x, y = xy
    return torch.tensor([x / y, 1.0, (1.0 - x - y) / y], dtype=torch.float64)


def _rgb_to_xyz_matrix(
    red: _Chromaticity, green: _Chromaticity, blue: _Chromaticity, white: _Chromaticity
) -> torch.Tensor:
    """Standard RGB->XYZ matrix from primary chromaticities and the reference white."""
    primaries = torch.stack([_xy_to_xyz(red), _xy_to_xyz(green), _xy_to_xyz(blue)], dim=1)
    scale = torch.linalg.solve(primaries, _xy_to_xyz(white))
    return primaries * scale.unsqueeze(0)


def _bradford_adaptation(source: _Chromaticity, dest: _Chromaticity) -> torch.Tensor:
    bradford = torch.tensor(_BRADFORD, dtype=torch.float64)
    src_cone = bradford @ _xy_to_xyz(source)
    dst_cone = bradford @ _xy_to_xyz(dest)
    return torch.linalg.inv(bradford) @ torch.diag(dst_cone / src_cone) @ bradford


@lru_cache(maxsize=None)
def _matrices() -> Dict[str, torch.Tensor]:
    """Linear-sRGB-relative conversion matrices (float64, CPU)."""
    srgb_to_xyz = _rgb_to_xyz_matrix((0.64, 0.33), (0.30, 0.60), (0.15, 0.06), _D65)
    p3_to_xyz = _rgb_to_xyz_matrix((0.680, 0.320), (0.265, 0.690), (0.150, 0.060), _D65)
    adobe_to_xyz = _rgb_to_xyz_matrix((0.64, 0.33), (0.21, 0.71), (0.15, 0.06), _D65)
    ap1_to_xyz_aces = _rgb_to_xyz_matrix((0.713, 0.293), (0.165, 0.830), (0.128, 0.044), _ACES_WHITE)
    ap1_to_xyz_d65 = _bradford_adaptation(_ACES_WHITE, _D65) @ ap1_to_xyz_aces

    xyz_to_srgb = torch.linalg.inv(srgb_to_xyz)
    oklab_m1 = torch.tensor(
        [
            [0.4122214708, 0.5363325363, 0.0514459929],
            [0.2119034982, 0.6806995451, 0.1073969566],
            [0.0883024619, 0.2817188376, 0.6299787005],
        ],
        dtype=torch.float64,
    )
    oklab_m2 = torch.tensor(
        [
            [0.2104542553, 0.7936177850, -0.0040720468],
            [1.9779984951, -2.4285922050, 0.4505937099],
            [0.0259040371, 0.7827717662, -0.8086757660],
        ],
        dtype=torch.float64,
    )
    return {
        "srgb_to_xyz": srgb_to_xyz,
        "xyz_to_srgb": xyz_to_srgb,
        "srgb_to_p3": torch.linalg.inv(p3_to_xyz) @ srgb_to_xyz,
        "srgb_to_adobe": torch.linalg.inv(adobe_to_xyz) @ srgb_to_xyz,
        "srgb_to_acescg": torch.linalg.inv(ap1_to_xyz_d65) @ srgb_to_xyz,
        "oklab_m1": oklab_m1,
        "oklab_m2": oklab_m2,
        # D65 white in XYZ, taken from the sRGB matrix so Lab round-trips exactly.
        "white_xyz": srgb_to_xyz.sum(dim=1),
    }


def _matrix(name: str, like: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    mat = _matrices()[name]
    if inverse:
        mat = torch.linalg.inv(mat)
    return mat.to(device=like.device, dtype=like.dtype)


def _apply_matrix(tensor: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
    """Multiply each pixel of a (B,3,H,W) tensor by a 3x3 matrix."""
    return torch.einsum("ij,bjhw->bihw", mat, tensor)


# ---------------------------------------------------------------------------
# Transfer functions (sign-preserving so out-of-gamut values survive round trips)
# ---------------------------------------------------------------------------


def _srgb_decode(encoded: torch.Tensor) -> torch.Tensor:
    mag = encoded.abs()
    linear = torch.where(mag <= 0.04045, mag / 12.92, ((mag + 0.055) / 1.055) ** 2.4)
    return torch.sign(encoded) * linear


def _srgb_encode(linear: torch.Tensor) -> torch.Tensor:
    mag = linear.abs()
    encoded = torch.where(mag <= 0.0031308, mag * 12.92, 1.055 * mag.clamp_min(1e-12) ** (1.0 / 2.4) - 0.055)
    return torch.sign(linear) * encoded


_ADOBE_GAMMA = 563.0 / 256.0


def _gamma_decode(encoded: torch.Tensor, gamma: float) -> torch.Tensor:
    return torch.sign(encoded) * encoded.abs() ** gamma


def _gamma_encode(linear: torch.Tensor, gamma: float) -> torch.Tensor:
    return torch.sign(linear) * linear.abs() ** (1.0 / gamma)


def _cbrt(tensor: torch.Tensor) -> torch.Tensor:
    return torch.sign(tensor) * tensor.abs() ** (1.0 / 3.0)


# ---------------------------------------------------------------------------
# Colour spaces. Every forward function takes gamma-encoded sRGB (B,3,H,W) and
# every inverse returns gamma-encoded sRGB.
# ---------------------------------------------------------------------------


def _xyz_forward(srgb: torch.Tensor) -> torch.Tensor:
    return _apply_matrix(_srgb_decode(srgb), _matrix("srgb_to_xyz", srgb))


def _xyz_inverse(xyz: torch.Tensor) -> torch.Tensor:
    return _srgb_encode(_apply_matrix(xyz, _matrix("xyz_to_srgb", xyz)))


_LAB_DELTA = 6.0 / 29.0


def _lab_f(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t > _LAB_DELTA**3, _cbrt(t), t / (3.0 * _LAB_DELTA**2) + 4.0 / 29.0)


def _lab_f_inv(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t > _LAB_DELTA, t**3, 3.0 * _LAB_DELTA**2 * (t - 4.0 / 29.0))


def _lab_forward(srgb: torch.Tensor) -> torch.Tensor:
    xyz = _xyz_forward(srgb)
    white = _matrices()["white_xyz"].to(device=xyz.device, dtype=xyz.dtype).view(1, 3, 1, 1)
    fx, fy, fz = _lab_f(xyz / white).unbind(dim=1)
    return torch.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], dim=1)


def _lab_inverse(lab: torch.Tensor) -> torch.Tensor:
    lightness, a, b = lab.unbind(dim=1)
    fy = (lightness + 16.0) / 116.0
    f = torch.stack([fy + a / 500.0, fy, fy - b / 200.0], dim=1)
    white = _matrices()["white_xyz"].to(device=lab.device, dtype=lab.dtype).view(1, 3, 1, 1)
    return _xyz_inverse(_lab_f_inv(f) * white)


def _oklab_forward(srgb: torch.Tensor) -> torch.Tensor:
    lms = _apply_matrix(_srgb_decode(srgb), _matrix("oklab_m1", srgb))
    return _apply_matrix(_cbrt(lms), _matrix("oklab_m2", srgb))


def _oklab_inverse(oklab: torch.Tensor) -> torch.Tensor:
    lms = _apply_matrix(oklab, _matrix("oklab_m2", oklab, inverse=True)) ** 3
    return _srgb_encode(_apply_matrix(lms, _matrix("oklab_m1", oklab, inverse=True)))


def _to_polar(rect: torch.Tensor) -> torch.Tensor:
    lightness, a, b = rect.unbind(dim=1)
    return torch.stack([lightness, torch.sqrt(a * a + b * b), torch.atan2(b, a)], dim=1)


def _from_polar(polar: torch.Tensor) -> torch.Tensor:
    lightness, chroma, hue = polar.unbind(dim=1)
    chroma = chroma.clamp_min(0.0)
    return torch.stack([lightness, chroma * torch.cos(hue), chroma * torch.sin(hue)], dim=1)


def _rgb_space(matrix_name: Optional[str], decode_linear: bool, encode, decode):
    """Build forward/inverse for an RGB working space defined relative to linear sRGB."""

    def forward(srgb: torch.Tensor) -> torch.Tensor:
        linear = _srgb_decode(srgb)
        if matrix_name is not None:
            linear = _apply_matrix(linear, _matrix(matrix_name, srgb))
        return linear if decode_linear else encode(linear)

    def inverse(values: torch.Tensor) -> torch.Tensor:
        linear = values if decode_linear else decode(values)
        if matrix_name is not None:
            linear = _apply_matrix(linear, _matrix(matrix_name, values, inverse=True))
        return _srgb_encode(linear)

    return forward, inverse


def _cmyk_forward(srgb: torch.Tensor) -> torch.Tensor:
    rgb = srgb.clamp(0.0, 1.0)
    key = 1.0 - rgb.max(dim=1, keepdim=True).values
    denom = (1.0 - key).clamp_min(_EPS)
    cmy = (1.0 - rgb - key) / denom
    return torch.cat([cmy, key], dim=1)


def _cmyk_inverse(cmyk: torch.Tensor) -> torch.Tensor:
    cmyk = cmyk.clamp(0.0, 1.0)
    return (1.0 - cmyk[:, :3]) * (1.0 - cmyk[:, 3:4])


@dataclass(frozen=True)
class ColorSpace:
    """A colour space the node can match statistics in."""

    key: str
    label: str
    forward: Callable[[torch.Tensor], torch.Tensor]
    inverse: Callable[[torch.Tensor], torch.Tensor]
    hue_channel: Optional[int] = None
    chroma_channel: Optional[int] = None


def _polar(forward, inverse):
    return (lambda srgb: _to_polar(forward(srgb))), (lambda polar: inverse(_from_polar(polar)))


_srgb_fwd, _srgb_inv = _rgb_space(None, False, lambda x: x, lambda x: x)
_linear_fwd, _linear_inv = _rgb_space(None, True, None, None)
_p3_fwd, _p3_inv = _rgb_space("srgb_to_p3", False, _srgb_encode, _srgb_decode)
_adobe_fwd, _adobe_inv = _rgb_space(
    "srgb_to_adobe",
    False,
    lambda x: _gamma_encode(x, _ADOBE_GAMMA),
    lambda x: _gamma_decode(x, _ADOBE_GAMMA),
)
_acescg_fwd, _acescg_inv = _rgb_space("srgb_to_acescg", True, None, None)
_lch_fwd, _lch_inv = _polar(_lab_forward, _lab_inverse)
_oklch_fwd, _oklch_inv = _polar(_oklab_forward, _oklab_inverse)

COLOR_SPACES: Dict[str, ColorSpace] = {
    space.key: space
    for space in (
        ColorSpace("oklab", "Oklab", _oklab_forward, _oklab_inverse),
        ColorSpace("oklch", "Oklch", _oklch_fwd, _oklch_inv, hue_channel=2, chroma_channel=1),
        ColorSpace("cielab", "CIELAB (L*a*b*, D65)", _lab_forward, _lab_inverse),
        ColorSpace("cielch", "CIELCh / HCL (D65)", _lch_fwd, _lch_inv, hue_channel=2, chroma_channel=1),
        ColorSpace("xyz", "CIE 1931 XYZ (D65)", _xyz_forward, _xyz_inverse),
        ColorSpace("srgb", "sRGB", _srgb_fwd, _srgb_inv),
        ColorSpace("display_p3", "Display P3", _p3_fwd, _p3_inv),
        ColorSpace("adobe_rgb", "Adobe RGB (1998)", _adobe_fwd, _adobe_inv),
        ColorSpace("cmyk", "CMYK (naive, device)", _cmyk_forward, _cmyk_inverse),
        ColorSpace("acescg", "ACEScg (AP1, scene-linear)", _acescg_fwd, _acescg_inv),
        ColorSpace("linear_srgb", "Linear sRGB / Rec. 709", _linear_fwd, _linear_inv),
    )
}


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def _mean_std(
    values: torch.Tensor, weights: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-channel mean/std over H,W, optionally weighted by a (B,1,H,W) map."""
    if weights is None:
        mean = values.mean(dim=(2, 3), keepdim=True)
        std = values.std(dim=(2, 3), unbiased=False, keepdim=True).clamp_min(_EPS)
        return mean, std
    total = weights.sum(dim=(2, 3), keepdim=True)
    mean = (values * weights).sum(dim=(2, 3), keepdim=True) / total
    variance = (((values - mean) ** 2) * weights).sum(dim=(2, 3), keepdim=True) / total
    return mean, variance.clamp_min(0.0).sqrt().clamp_min(_EPS)


def _circular_mean(angles: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Weighted circular mean over H,W of a (B,1,H,W) angle map."""
    sin = (torch.sin(angles) * weights).sum(dim=(2, 3), keepdim=True)
    cos = (torch.cos(angles) * weights).sum(dim=(2, 3), keepdim=True)
    return torch.atan2(sin, cos)


def match_channel_stats(
    target: torch.Tensor,
    reference: torch.Tensor,
    space: ColorSpace,
    reference_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Match per-channel mean/std of ``target`` to ``reference`` inside ``space``.

    Both inputs are gamma-encoded sRGB in (B,3,H,W). Linear channels get mean/std
    transfer. A hue channel is rotated so its chroma-weighted circular mean matches the
    reference; its spread is kept, since scaling an angle's spread wraps colours around
    the hue wheel. Returns gamma-encoded sRGB, unclamped.

    ``reference_weights`` is an optional (B,1,H,W) map, with the reference's batch and
    size, that weights each reference pixel's contribution to the reference stats. Every
    sample in it must have a positive total.
    """
    if int(reference.shape[0]) not in (1, int(target.shape[0])):
        raise ValueError(
            "Reference image batch must be 1 or match the target batch size; "
            f"got {int(reference.shape[0])} vs {int(target.shape[0])}."
        )

    tgt = space.forward(target)
    ref = space.forward(reference.to(device=target.device, dtype=target.dtype))

    if reference_weights is not None:
        reference_weights = reference_weights.to(device=ref.device, dtype=ref.dtype)
    ref_mean, ref_std = _mean_std(ref, reference_weights)
    tgt_mean, tgt_std = _mean_std(tgt)
    matched = (tgt - tgt_mean) * (ref_std / tgt_std) + ref_mean

    if space.hue_channel is not None:
        hue = space.hue_channel
        chroma = space.chroma_channel
        tgt_hue = tgt[:, hue : hue + 1]
        ref_hue_weights = ref[:, chroma : chroma + 1]
        if reference_weights is not None:
            ref_hue_weights = ref_hue_weights * reference_weights
        ref_shift = _circular_mean(ref[:, hue : hue + 1], ref_hue_weights)
        tgt_shift = _circular_mean(tgt_hue, tgt[:, chroma : chroma + 1])
        matched[:, hue : hue + 1] = tgt_hue + (ref_shift - tgt_shift)
        matched[:, chroma : chroma + 1] = matched[:, chroma : chroma + 1].clamp_min(0.0)

    return space.inverse(matched)


def _reference_weights(reference_mask, reference: torch.Tensor) -> Optional[torch.Tensor]:
    """Turn a reference MASK into (B,1,H,W) weights at the reference's batch and size.

    Samples whose mask is entirely zero fall back to uniform weights (every pixel), with
    a warning, so an empty mask behaves like an unconnected one instead of dividing by zero.
    """
    if not isinstance(reference_mask, torch.Tensor):
        raise TypeError(f"reference_mask must be a torch.Tensor, got {type(reference_mask)}.")
    try:
        weights = prepare_mask_nchw(
            reference_mask,
            batch_size=int(reference.shape[0]),
            height=int(reference.shape[-2]),
            width=int(reference.shape[-1]),
            device=reference.device,
        )
    except ValueError as exc:
        raise ValueError(
            f"reference_mask must have batch 1 or the reference's batch size ({int(reference.shape[0])}): {exc}"
        ) from exc
    empty = weights.sum(dim=(1, 2, 3)) <= _EPS
    if bool(empty.any()):
        logger.warning(
            "ImageChannelMatch reference_mask is empty for reference sample(s) %s; using all pixels for those.",
            empty.nonzero().flatten().tolist(),
        )
        weights = torch.where(empty.view(-1, 1, 1, 1), torch.ones_like(weights), weights)
    return weights


class ImageChannelMatch:
    """Matches per-channel mean/std from a reference image onto a target image in a chosen colour space."""

    CATEGORY = "image/color"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "match"
    DESCRIPTION = (
        "Colour-matches the target to the reference by transferring each channel's mean and "
        "standard deviation in the chosen colour space, like Latent Channel Match for images."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Dict[str, tuple]]:
        return {
            "required": {
                "target": ("IMAGE", {"tooltip": "Image whose colours will be matched to the reference."}),
                "reference": ("IMAGE", {"tooltip": "Image providing the per-channel mean/std to transfer."}),
                "color_space": (
                    list(COLOR_SPACES),
                    {
                        "default": "oklab",
                        "tooltip": (
                            "Space to match statistics in. Perceptual: oklab, oklch, cielab, cielch (HCL), "
                            "xyz. Device/workflow: srgb, display_p3, adobe_rgb, cmyk, acescg, linear_srgb. "
                            "Inputs are treated as sRGB and converted back to sRGB."
                        ),
                    },
                ),
                "mix": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "round": 0.01,
                        "tooltip": "Blend factor between the original target and the fully matched result.",
                    },
                ),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Optional mask to limit the matched result to masked areas."}),
                "reference_mask": (
                    "MASK",
                    {
                        "tooltip": (
                            "Optional mask on the reference. When connected, the reference stats come only "
                            "from masked pixels, each weighted by its mask value. Unconnected uses every pixel."
                        )
                    },
                ),
            },
        }

    def match(self, target, reference, color_space: str, mix: float, mask=None, reference_mask=None):
        for name, image in (("target", target), ("reference", reference)):
            if not isinstance(image, torch.Tensor) or image.ndim != 4 or int(image.shape[-1]) not in (3, 4):
                shape = tuple(image.shape) if isinstance(image, torch.Tensor) else type(image)
                raise ValueError(f"Image Channel Match {name} must be an IMAGE (B,H,W,3|4), got {shape}.")
        if color_space not in COLOR_SPACES:
            raise ValueError(f"Unknown color_space '{color_space}'. Choose one of: {', '.join(COLOR_SPACES)}.")
        space = COLOR_SPACES[color_space]

        logger.debug(
            "ImageChannelMatch target_shape=%s reference_shape=%s space=%s mix=%.3f",
            tuple(target.shape),
            tuple(reference.shape),
            color_space,
            float(mix),
        )

        mix = max(0.0, min(1.0, float(mix)))
        original = target.movedim(-1, 1)
        rgb = original[:, :3].float()
        ref_rgb = reference.movedim(-1, 1)[:, :3].float()

        reference_weights = None
        if reference_mask is not None:
            reference_weights = _reference_weights(reference_mask, ref_rgb)

        with torch.no_grad():
            matched = match_channel_stats(rgb, ref_rgb, space, reference_weights)
            matched = torch.nan_to_num(matched, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            out_rgb = rgb + (matched - rgb) * mix

            if mask is not None:
                if not isinstance(mask, torch.Tensor):
                    raise TypeError(f"MASK input must be a torch.Tensor, got {type(mask)}.")
                mask_nchw = prepare_mask_nchw(
                    mask,
                    batch_size=int(rgb.shape[0]),
                    height=int(rgb.shape[-2]),
                    width=int(rgb.shape[-1]),
                    device=rgb.device,
                )
                out_rgb = blend_with_mask(rgb, out_rgb, mask_nchw)

        out = out_rgb.to(dtype=target.dtype)
        if int(original.shape[1]) == 4:
            out = torch.cat([out, original[:, 3:4]], dim=1)
        return (out.movedim(1, -1).contiguous(),)


NODE_CLASS_MAPPINGS = {"ImageChannelMatch": ImageChannelMatch}
NODE_DISPLAY_NAME_MAPPINGS = {"ImageChannelMatch": "Image Channel Match"}
