"""Render Markdown into a bounded image region with Pillow."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import torch
from PIL import Image, ImageColor, ImageDraw, ImageFilter

if __package__:
    from . import image_compare as fonts
else:
    import image_compare as fonts


def _color(value, name):
    try:
        rgb = ImageColor.getrgb(value.strip())
        if len(rgb) == 3:
            return rgb
    except ValueError:
        pass
    raise ValueError(f"Use an RGB color such as #ffcc00 for {name}.")


@dataclass
class _Table:
    rows: list = field(default_factory=list)
    align: list = field(default_factory=list)


def _blocks(markdown):
    """Yield tables or pairs of heading level and styled spans. Never load link or image targets."""
    from markdown_it import MarkdownIt

    level = 0
    lists = []
    prefix = ""
    table = None
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    for token in parser.parse(markdown):
        kind = token.type
        if kind == "table_open":
            table = _Table()
        elif kind == "table_close":
            yield table
            table = None
        elif kind == "tr_open":
            table.rows.append([])
        elif kind == "th_open":
            style = token.attrGet("style") or ""
            table.align.append(style.split(":")[-1])
        elif kind == "heading_open":
            level = int(token.tag[1])
        elif kind == "heading_close":
            level = 0
        elif kind == "ordered_list_open":
            lists.append(int(token.attrGet("start") or 1))
        elif kind == "bullet_list_open":
            lists.append(None)
        elif kind in ("ordered_list_close", "bullet_list_close"):
            lists.pop()
        elif kind == "list_item_open":
            number = lists[-1]
            prefix = "  " * (len(lists) - 1) + ("• " if number is None else f"{number}. ")
            if number is not None:
                lists[-1] += 1
        elif kind in ("fence", "code_block"):
            yield 0, [(prefix + token.content.rstrip("\n"), False, False, True)]
            prefix = ""
        elif kind == "inline":
            spans = [(prefix, False, False, False)] if prefix else []
            prefix = ""
            bold = italic = 0
            for child in token.children or ():
                if child.tag == "strong":
                    bold += child.nesting
                elif child.tag == "em":
                    italic += child.nesting
                elif child.type in ("hardbreak", "softbreak"):
                    spans.append(("\n", False, False, False))
                elif child.content and child.type in ("text", "code_inline", "image"):
                    spans.append(
                        (child.content, bool(bold), bool(italic), child.type == "code_inline")
                    )
            if table is None:
                yield level, spans
            else:
                table.rows[-1].append(spans)


def _text_mask(markdown, font, font_size, width, size, offset):
    """Lay out against the full content width, drawing only the visible crop."""
    mask = Image.new("L", size)
    draw = ImageDraw.Draw(mask)
    choices = fonts.available_fonts()
    if font != fonts.BUILTIN_FONT and font not in choices:
        raise ValueError(f"Unknown font '{font}'. Select an installed font.")
    monospace = (
        "DejaVu Sans Mono Book",
        "Menlo Regular",
        "Consolas Regular",
        "Liberation Mono Regular",
        "Courier New Regular",
    )
    mono = next((name for name in monospace if name in choices), font)

    @lru_cache(maxsize=12)
    def face(px, code):
        return fonts.load_font(mono if code else font, px)

    y = -offset[1]
    for block in _blocks(markdown):
        if y >= size[1]:
            break
        if isinstance(block, _Table):
            y = _draw_table(draw, block, face, font_size, width, -offset[0], y, size[1])
        else:
            level, spans = block
            px = round(font_size * (1, 2, 1.65, 1.4, 1.25, 1.1, 1)[level])
            if font == fonts.BUILTIN_FONT and spans and spans[0][0].lstrip() == "• ":
                spans[0] = (spans[0][0].replace("•", "-"), False, False, False)
            y = _draw_block(draw, spans, face, px, width, -offset[0], y, size[1], bool(level))
        y += round(font_size * 0.3)
    return mask


def _lines(spans, face, px, width, header):
    """Wrap styled runs, keeping the line length for cell alignment."""
    line = []
    x = 0
    for text, bold, italic, code in spans:
        ft = face(px, code)
        stroke = max(1, px // 32) if bold or header else 0
        for word in re.findall(r"\n|[^\S\n]+|\S+", text.expandtabs(4)):
            if word == "\n":
                yield line, x
                line, x = [], 0
                continue
            if word.isspace():
                x += ft.getlength(word)
                continue
            length = ft.getlength(word) if len(word) <= 4096 else width + 1
            if x and x + length > width:
                yield line, x
                line, x = [], 0
            for piece in [word] if length <= width else word:
                length = ft.getlength(piece)
                if x and x + length > width:
                    yield line, x
                    line, x = [], 0
                line.append((x, piece, length, ft, stroke, italic))
                x += length
    yield line, x


def _draw_block(draw, spans, face, px, width, origin, y, bottom, header, align="left"):
    ascent, descent = face(px, False).getmetrics()
    advance = max(ascent + descent, round(px * 1.25))
    for line, used in _lines(spans, face, px, width, header):
        if y >= bottom:
            break
        spare = max(0, width - used)
        shift = spare if align == "right" else spare / 2 if align == "center" else 0
        for x, piece, length, ft, stroke, italic in line:
            left = origin + round(shift + x)
            if italic:
                # Shear the glyphs even when the selected face has no italic variant.
                slant = round(px * 0.2)
                tile = Image.new("L", (round(length) + slant + 2 * stroke, advance))
                ImageDraw.Draw(tile).text(
                    (stroke, ascent), piece, 255, font=ft, anchor="ls", stroke_width=stroke
                )
                tile = tile.transform(
                    tile.size,
                    Image.Transform.AFFINE,
                    (1, 0.2, -slant, 0, 1, 0),
                    Image.Resampling.BICUBIC,
                )
                draw.bitmap((left, y), tile, fill=255)
            else:
                draw.text(
                    (left, y + ascent),
                    piece,
                    255,
                    font=ft,
                    anchor="ls",
                    stroke_width=stroke,
                )
        y += advance
    return y


def _column_widths(table, face, px, available):
    # Fit short columns first, then share remaining space between long columns.
    widths = [1] * len(table.align)
    for row in table.rows:
        for i, spans in enumerate(row):
            if widths[i] >= available:
                continue
            natural = sum(face(px, code).getlength(text[:4096]) for text, _, _, code in spans)
            widths[i] = max(widths[i], round(natural) + 2 * max(1, px // 32))
    count = len(widths)
    for i in sorted(range(count), key=widths.__getitem__):
        widths[i] = min(widths[i], available // count)
        available -= widths[i]
        count -= 1
    # Stretch the first column to keep the last column flush with the right edge.
    widths[0] += available
    return widths


def _draw_table(draw, table, face, px, width, origin, y, bottom):
    count = len(table.align)
    gap = min(px, width // (2 * count))
    widths = _column_widths(table, face, px, width - gap * (count - 1))
    spacing = max(1, round(px * 0.25))
    for index, row in enumerate(table.rows):
        if y >= bottom:
            break
        x = origin
        end = y
        for spans, cell_width, align in zip(row, widths, table.align):
            if cell_width:
                cell_end = _draw_block(
                    draw, spans, face, px, cell_width, x, y, bottom, index == 0, align
                )
                end = max(end, cell_end)
            x += cell_width + gap
        y = end + spacing
        if index == 0:
            draw.line((origin, y, origin + width - 1, y), fill=190, width=max(1, px // 18))
            y += spacing
    return y


class TextOverlay:
    MODAL_SYNC_FILES = staticmethod(fonts.modal_font_files)
    CATEGORY = "image"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "overlay"
    DESCRIPTION = "Wrap Markdown inside a padded box. Text beyond the box is clipped."

    @classmethod
    def INPUT_TYPES(cls):
        def pixels(default, minimum=0, maximum=16384):
            return ("INT", {"default": default, "min": minimum, "max": maximum, "step": 1})

        choices = fonts.font_choices()
        return {
            "required": {
                "image": ("IMAGE",),
                "markdown": ("STRING", {"default": "", "multiline": True, "dynamicPrompts": False}),
                "font": (choices, {"default": fonts.default_font_choice(choices)}),
                "font_size": pixels(32, 1, 512),
                "x": pixels(0, -16384),
                "y": pixels(0, -16384),
                "width": pixels(512, 1),
                "height": pixels(256, 1),
                "padding": pixels(16),
                "text_color": (
                    "STRING",
                    {"default": "#ffffff", "tooltip": "RGB hex or color name"},
                ),
                "drop_shadow": ("BOOLEAN", {"default": False}),
                "background": (["transparent", "solid"],),
                "background_color": (
                    "STRING",
                    {"default": "#000000", "tooltip": "Solid mode only"},
                ),
            }
        }

    def overlay(
        self,
        image,
        markdown,
        font,
        font_size,
        x,
        y,
        width,
        height,
        padding,
        text_color,
        drop_shadow,
        background,
        background_color,
    ):
        if image.ndim != 4 or image.shape[-1] not in (3, 4):
            raise ValueError("Text Overlay requires an RGB or RGBA image batch.")
        out = image.clone()
        left, top = max(0, x), max(0, y)
        right, bottom = min(image.shape[2], x + width), min(image.shape[1], y + height)
        if left >= right or top >= bottom:
            return (out,)

        layer = Image.new("RGBA", (right - left, bottom - top))
        if background == "solid":
            layer.paste(_color(background_color, "background_color"), (0, 0, *layer.size))

        x0, y0 = max(left, x + padding), max(top, y + padding)
        x1, y1 = min(right, x + width - padding), min(bottom, y + height - padding)
        if markdown and x1 > x0 and y1 > y0:
            mask = _text_mask(
                markdown,
                font,
                font_size,
                width - 2 * padding,
                (x1 - x0, y1 - y0),
                (x0 - x - padding, y0 - y - padding),
            )
            ink = Image.new("RGBA", mask.size, _color(text_color, "text_color"))
            ink.putalpha(mask)
            if drop_shadow:
                shift = max(1, round(font_size / 14))
                shadow = Image.new("RGBA", mask.size)
                blur = mask.filter(ImageFilter.GaussianBlur(shift)).point(lambda a: a * 0.75)
                shadow.paste(
                    (0, 0, 0, 255), (shift, shift, shift + mask.width, shift + mask.height), blur
                )
                ink = Image.alpha_composite(shadow, ink)
            layer.alpha_composite(ink, (x0 - left, y0 - top))

        # Broadcast one straight-alpha overlay across the batch without quantizing the input.
        src = torch.from_numpy(np.array(layer)).to(image.device, torch.float32) / 255
        dst = out[:, top:bottom, left:right]
        alpha = src[..., 3:]
        weight = alpha
        if image.shape[-1] == 4:
            combined = alpha + dst[..., 3:] * (1 - alpha)
            dst[..., 3:] = combined
            weight = alpha / combined.clamp_min(1e-8)
        rgb = dst[..., :3]
        blended = torch.lerp(rgb.float(), src[..., :3], weight.float())
        rgb.copy_(torch.where(alpha > 0, blended, rgb))
        return (out,)


NODE_CLASS_MAPPINGS = {"SkoogeerTextOverlay": TextOverlay}
NODE_DISPLAY_NAME_MAPPINGS = {"SkoogeerTextOverlay": "Text Overlay (Markdown)"}
