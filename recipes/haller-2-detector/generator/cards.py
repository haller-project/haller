"""Blank official SeedSigner card templates (fronts of the 12-word and 24-word trading cards).

Templates: renderings of the SeedSigner PDFs trading_card_21x21_w12words.pdf (card12) and
trading_card_25x25_w24words.pdf (card24, 2 columns), front cropped at 400 dpi (63 x 88 mm).
"""
import os

from PIL import Image

OFFICIAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "official")
CARD_HEIGHT = (1070, 1360)  # card height in the photo (pixels)


def card_template(name):
    """Template of card `name`: image, writing lines (x0, x1, baseline y), line spacing, card height in the photo."""
    src = Image.open(os.path.join(OFFICIAL_DIR, "c12-1.png" if name == "card12" else "c24-1.png")).convert("L")
    img = src.crop((696, 400, 1700, 1801))  # cropped front (400 dpi)
    ys = [367 + 76.6 * r for r in range(12)]
    if name == "card12":
        lines = [(180 if r < 9 else 221, 812, int(ys[r])) for r in range(12)]
    else:
        lines = [(153 if r < 9 else 188, 474, int(ys[r])) for r in range(12)] + [(621, 912, int(ys[r])) for r in range(12)]
    # The card covers 55 to 70 % of the image height
    return dict(img=img, lines=lines, line_step=76.6, photo_height=CARD_HEIGHT)
