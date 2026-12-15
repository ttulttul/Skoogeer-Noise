"""Pixel-level tests for Text Overlay (Markdown)."""

import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import text_overlay
from src.text_overlay import TextOverlay


def render(image=None, **options):
    if image is None:
        image = torch.zeros(1, 140, 240, 3)
    params = {
        "markdown": "Hello",
        "font": "Pillow default",
        "font_size": 20,
        "x": 10,
        "y": 12,
        "width": 200,
        "height": 110,
        "padding": 5,
        "text_color": "white",
        "drop_shadow": False,
        "background": "transparent",
        "background_color": "#ff0000",
    }
    return TextOverlay().overlay(image, **{**params, **options})[0]


def test_node_contract():
    inputs = TextOverlay.INPUT_TYPES()["required"]
    assert inputs["markdown"][1]["multiline"]
    assert inputs["font"][0][0] == "Pillow default"
    assert TextOverlay.RETURN_TYPES == ("IMAGE",)
    assert text_overlay.NODE_CLASS_MAPPINGS["SkoogeerTextOverlay"] is TextOverlay


@pytest.mark.parametrize("channels", [3, 4])
def test_batch_padding_and_no_input_mutation(channels):
    image = torch.rand(2, 140, 240, channels, dtype=torch.float64)
    before = image.clone()
    out = render(image, markdown="**hello** " * 80, drop_shadow=True)
    assert torch.equal(image, before)
    assert out.dtype == image.dtype and out.shape == image.shape
    changed = (out != image).any(dim=-1)
    assert changed[:, 17:117, 15:205].flatten(1).any(dim=1).all()
    changed[:, 17:117, 15:205] = False
    assert not changed.any()


def test_solid_background_clips_and_fills_even_without_text_space():
    out = render(
        torch.zeros(2, 30, 40, 4), x=-5, y=16, width=20, height=20, padding=12, background="solid"
    )
    expected = torch.zeros_like(out)
    expected[:, 16:, :15] = torch.tensor([1, 0, 0, 1])
    assert torch.equal(out, expected)


def test_rgba_source_over_and_shadow():
    image = torch.zeros(1, 140, 240, 4)
    out = render(image)
    painted = out[..., 3] > 0
    assert painted.any()
    assert torch.all(out[..., :3][painted] == 1)
    assert (render(image, drop_shadow=True)[..., 3] > out[..., 3]).any()
    image[..., 3] = 0.5
    mixed = render(image)
    assert torch.allclose(mixed[..., 3], 0.5 + 0.5 * out[..., 3])
    assert torch.allclose(mixed[..., 0] * mixed[..., 3], out[..., 3])


@pytest.mark.parametrize("markup", ["# Hello", "**Hello**", "*Hello*"])
def test_markdown_styling(markup):
    assert not torch.equal(render(markdown=markup), render())
    assert torch.equal(render(markdown="[Hello](https://example.org)"), render())


def test_wrapping_newlines_and_long_words():
    assert torch.equal(
        render(markdown="Hello Hello", width=80), render(markdown="Hello\nHello", width=80)
    )
    assert render(markdown="W" * 50, width=60)[:, 70:].any()


def test_negative_position_preserves_layout():
    options = {"width": 130, "height": 100, "markdown": "One two three four five"}
    full = render(x=0, y=0, **options)
    cropped = render(x=-23, y=-10, **options)
    assert torch.equal(full[:, 10:, 23:], cropped[:, :-10, :-23])


def test_empty_and_offscreen():
    image = torch.rand(1, 140, 240, 3)
    assert torch.equal(render(image, markdown="", background_color="unused"), image)
    assert torch.equal(render(image, x=240, background="solid"), image)


def test_fallback_without_installed_fonts(monkeypatch):
    monkeypatch.setattr(text_overlay.fonts, "available_fonts", dict)
    assert render(markdown="- **Hello**").any()


def test_invalid_choices():
    with pytest.raises(ValueError, match="text_color"):
        render(text_color="invalid")
    with pytest.raises(ValueError, match="background_color"):
        render(background="solid", background_color="invalid")
    with pytest.raises(ValueError, match="Unknown font"):
        render(font="../some-file.ttf")


def test_color_and_solid_padding():
    out = render(background="solid", text_color="#00ff00")
    assert torch.equal(out[0, 12, 10], torch.tensor([1, 0, 0], dtype=out.dtype))
    assert out[..., 1].max() == 1
    assert not out[..., 2].any()


def test_table_alignment_and_header_rule():
    def cell(marker):
        table = f"| Model | Weight |\n| --- | {marker} |\n| A | 1 |"
        pixels = render(markdown=table)[0, 17:117, 15:205, 0]
        rule = torch.where((pixels > 0).all(dim=1))[0]
        assert len(rule) == 1
        body = pixels[rule.item() + 1 :]
        assert body[:, :20].any()
        return torch.where(body[:, 100:] > 0)[1].float().mean().item()

    assert cell(":---") < cell(":---:") < cell("---:")


def test_table_wraps_rows_and_preserves_following_text():
    table = "| Model | W |\n| --- | ---: |\n| {} | 1 |\n| B | 2 |"
    image = torch.zeros(1, 400, 240, 3)

    def bottom(markdown):
        pixels = render(image, markdown=markdown, height=370)[0, :, 170:205, 0]
        return torch.where(pixels > 0)[0].max().item()

    short = table.format("A")
    long = table.format("a_long_model_filename.safetensors")
    assert bottom(long) > bottom(short)
    with_text = render(image, markdown=long + "\n\nAfter", height=370)
    assert with_text[0, bottom(long) + 10 :, :100].any()


def test_table_escaped_pipe_and_formatting():
    table = r"""| Model | Weight |
| --- | ---: |
| **a\|b** | 0.5 |
| | 0.5 |
"""
    (block,) = text_overlay._blocks(table)
    assert block.align == ["", "right"]
    assert block.rows[1][0] == [("a|b", True, False, False)]
    assert block.rows[2][0] == []


def test_table_negative_position_and_padding():
    options = {"markdown": "| A | B |\n| --- | ---: |\n| name | 1 |", "drop_shadow": False}
    full = render(x=0, y=0, **options)
    cropped = render(x=-23, y=-10, **options)
    assert torch.equal(full[:, 10:, 23:], cropped[:, :-10, :-23])
    assert not full[:, :, 195:].any()


def test_remote_font_sync_preserves_face_and_warm_worker(monkeypatch, tmp_path):
    fonts = text_overlay.fonts
    name = "Helvetica Neue Regular"
    source = tmp_path / "HelveticaNeue.ttc"
    source.touch()
    monkeypatch.setattr(fonts, "_system_fonts", lambda: {name: (str(source), 4)})
    files = TextOverlay.MODAL_SYNC_FILES({"font": name})
    assert list(files.values()) == [source]
    assert not TextOverlay.MODAL_SYNC_FILES({"font": str(source)})
    assert not TextOverlay.MODAL_SYNC_FILES({"font": ["1", 0]})
    assert not TextOverlay.MODAL_SYNC_FILES({"font": fonts.BUILTIN_FONT})

    monkeypatch.setattr(fonts, "_system_fonts", dict)
    monkeypatch.setattr(fonts, "_remote_font_dir", lambda: tmp_path / fonts._REMOTE_FONTS)
    assert name not in fonts.font_choices()
    link = tmp_path / next(iter(files))
    link.parent.mkdir(parents=True)
    link.symlink_to(source)
    assert fonts.available_fonts()[name] == (str(link), 4)
    assert name in fonts.font_choices()
