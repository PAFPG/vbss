"""Colour emoji icons for the ``--wizard`` tabs, rendered with Pillow from the system emoji font.

Tk 8.6 draws emoji in widget text through GDI as small monochrome glyphs, so tab icons are rendered as images.
"""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageTk

# Colour bitmap emoji fonts (e.g. Noto Color Emoji) only rasterise at their native 109 px strike.
_EMOJI_RENDER_SIZE = 109
_EMOJI_FONT_PATHS = (
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "seguiemj.ttf",
    Path("/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"),
    Path("/usr/share/fonts/noto/NotoColorEmoji.ttf"),
)


@cache
def _emoji_font() -> ImageFont.FreeTypeFont | None:
    for path in _EMOJI_FONT_PATHS:
        try:
            return ImageFont.truetype(str(path), _EMOJI_RENDER_SIZE)
        except OSError:
            continue
    return None


def render_emoji(emoji: str, size: int) -> Image.Image | None:
    """Square RGBA image of ``emoji``; None when no colour emoji font is installed."""
    font = _emoji_font()
    if font is None or not emoji:
        return None
    canvas_size = _EMOJI_RENDER_SIZE * 2
    canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).text(
        (canvas_size // 2, canvas_size // 2),
        emoji,
        font=font,
        embedded_color=True,
        anchor="mm",
    )
    bbox = canvas.getbbox()
    if bbox is None:
        return None
    glyph = canvas.crop(bbox)
    glyph.thumbnail((size, size), Image.Resampling.LANCZOS)
    icon = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    icon.paste(glyph, ((size - glyph.width) // 2, (size - glyph.height) // 2), glyph)
    return icon


def tab_icon(master, emoji: str, size: int = 16) -> ImageTk.PhotoImage | None:
    image = render_emoji(emoji, size)
    return None if image is None else ImageTk.PhotoImage(image, master=master)
