"""Font loading with an explicit text layout engine, and the system fonts used for printed text.

HALLER_TEXT_LAYOUT selects the text layout of Pillow for every TrueType font: "basic" (ImageFont.Layout.BASIC,
default) or "raqm" (ImageFont.Layout.RAQM, requires libraqm). The two layouts place glyphs differently, so the
generated pages depend on this choice; the default reproduces the published shards, except the family of pages with
a card, which was generated with raqm (see make_shards.sh).
HALLER_PRINT_FONTS: root directory of the system fonts used for printed text (sub-directories dejavu/,
liberation/, noto/), /usr/share/fonts/truetype by default.
"""
import os

from PIL import ImageFont

LAYOUT = {"basic": ImageFont.Layout.BASIC, "raqm": ImageFont.Layout.RAQM}[os.environ.get("HALLER_TEXT_LAYOUT", "basic")]
PRINT_FONTS = os.environ.get("HALLER_PRINT_FONTS", "/usr/share/fonts/truetype")


def load_font(path, size):
    """TrueType font `path` at `size` pixels, with the layout engine of HALLER_TEXT_LAYOUT."""
    return ImageFont.truetype(path, size, layout_engine=LAYOUT)


def print_font(name):
    """Path of a system font, relative to HALLER_PRINT_FONTS (for example "dejavu/DejaVuSans.ttf")."""
    return os.path.join(PRINT_FONTS, name)
