"""
Printed card templates drawn by the page generator: the 25 PNG files named in
`data/card_templates.json` of this recipe (the same list as the Haller-1 detector recipe; the generator reads
the same 25, see `cases.json`), rebuilt from the files published by their vendors and checked against the SHA-256 of that list.

    python recipes/haller-2-detector/fetch_card_templates.py OUT_DIR [--mirror DIR] [--offline]
    python recipes/haller-2-detector/fetch_card_templates.py OUT_DIR --check

OUT_DIR receives <id>.png for every template; the downloaded source files go to OUT_DIR/.sources (option --work).
--check only compares the PNG files already in OUT_DIR with the expected SHA-256.

The generator reads the card templates from HALLER_CARD_TEMPLATES: cases.json and printed.json (box and printed-text
annotations, copied from recipes/haller-2-detector/data/card_templates/) and the PNG files under png/
(`png` field of cases.json). Build that directory with:

    T=templates; mkdir -p $T && cp recipes/haller-2-detector/data/card_templates/*.json $T/
    python recipes/haller-2-detector/fetch_card_templates.py $T/png [--mirror DIR --offline]
    export HALLER_CARD_TEMPLATES=$PWD/$T

The PNG files are not redistributed: most templates have no license that allows it. Each one is rebuilt as
follows, as on the day the sources were retrieved (2026-11-20):

- PDF page: `pdftoppm -gray -r 150` (poppler), one page.
- PNG or JPEG image: transparency flattened on white, then converted to 8-bit gray (Pillow, mode "L").
- Image embedded in a PDF: extracted with `pdfimages` (poppler), stored JPEG data or image plus soft mask.
- HTML page: printed to PDF by Google Chrome through Playwright (JavaScript disabled, A4 landscape, backgrounds),
  its two remote images served from the checked local copies, then rendered as a PDF page.
- Two templates are PNG exports of an online generator that has no downloadable file; they are taken from the
  mirror only (see GENERATED below).

The PNG encoding of the original files is reproduced byte for byte by write_png(): the first 11 templates were
written by ImageMagick 6 (libpng: adaptive filters, zlib level 7, gAMA/bKGD/pHYs/tIME chunks and date text
chunks), the others by Pillow (its own adaptive filters, zlib level 6). Each template also carries the SHA-256
of its pixels, so that a mismatch is reported either as a rendering difference (other poppler, libjpeg or Chrome
version) or as an encoding difference (zlib build).

Tested with poppler 25.03.0, Pillow 11.1, numpy 2, zlib 1.3.1, Google Chrome 158 and 159 with Playwright 1.5x.
Other poppler versions may change the antialiasing of the PDF pages.
"""
import argparse
import hashlib
import html
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request
import zlib

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from haller.sources import USER_AGENT, add_mirror_argument, fetch, sha256_file  # noqa: E402

SOURCE = "card-templates"
VERSION = "2026-11-20"   # retrieval date of all the files below

GH = "https://raw.githubusercontent.com"
SS = f"{GH}/SeedSigner/seedsigner/7b49f081938a1854e5f584afa49ec62645c58221/docs/seed_qr/printable_templates"
MS = f"{GH}/0xDigitalOiI/Mnemonic-Seed-Bakcup/7b99f540c00e4ab2e6790c4146e24441afda0261/Templates-PDF"
TZ = "https://static.trezor.io/2/19/146/147"
CC = "https://coldcard.com/docs/static/pdf"
ONEKEY_ARTICLE = "https://help.onekey.so/en/articles/11461083-authenticate-onekey-pro"

# file name (in the mirror and the work directory): (URL, SHA-256)
FILES = {
    "mnemonic_12words_wfingerprint.pdf": (
        f"{SS}/mnemonic_12words_wfingerprint.pdf",
        "13429dda97a46a2540b7ce36a024a94996a69b3530fe7499c3eb7a8006766342"),
    "mnemonic_24word_wfingerprint.pdf": (
        f"{SS}/mnemonic_24word_wfingerprint.pdf",
        "81c10ed53a6a8b94bbc0777ad1c3ed084ab0951b1585d3daee51ea76aa9bc5c9"),
    "SEED_24_DIY_a98497df0a.pdf": (
        f"{TZ}/SEED_24_DIY_a98497df0a.pdf",
        "f3f28897f98bc963ed85b39660d4b246bb975fd42253339cb249e3d926b286c6"),
    "SEED_20_DIY_0954e51a5d.pdf": (
        f"{TZ}/SEED_20_DIY_0954e51a5d.pdf",
        "81a10a6d7e22a7b5058accd59927264644f40b0b7964c612db4817b3aee7bf6a"),
    "Recovery_seed_cards_2_eca2aebf2e.png": (
        f"{TZ}/Recovery_seed_cards_2_eca2aebf2e.png",
        "ffe0aa3e6b65ab8f3c6d6669d64033081aa5914df0d03edd615eb7824ff7ef8d"),
    "recovery_card.pdf": (
        "https://doc.satoshilabs.com/trezor-user/_downloads/recovery_card.pdf",
        "2bb0fc4ef8f2850429a1674b50b16f57685e0696ab7f1881a78b9e256ec31f44"),
    "coldcard-backup-card-v3.pdf": (
        f"{CC}/coldcard-backup-card-v3.pdf",
        "dc82fc5d63e68227c8f70d039e655b8d90585e782eed4618e3708ba574a8a91e"),
    "coldcard-backup-card-v2.pdf": (
        f"{CC}/coldcard-backup-card-v2.pdf",
        "925cf33c2e26da86df10607a5e0f90e39f77d591f0f210281533f8afdad2301e"),
    "microsd-password-v1.pdf": (
        f"{CC}/microsd-password-v1.pdf",
        "87e51a5d8e57284ab5075d69eef8cbf34faa5ee38015c71a732b1d3c53c23528"),
    "roll-24-word-seed.pdf": (
        "https://bitcoinkeys.guide/roll-24-word-seed.pdf",
        "0cbc5654232fbc48c10dc26233321626dea4ae99f609ae6e2344c31f897b5065"),
    "securitycard.pdf": (
        "https://docs.foundation.xyz/images/securitycard.pdf",
        "df942bbaad245e0227943a7d05972774a52f402589798b2e5b2bad711dc3f601"),
    "sheet-2.png": (
        f"{GH}/btckeybackup/keybackup.org/089bac3b9be4c94857dfdff7132c8d60a650bc07/public/sheets/sheet-2.png",
        "ca8717e38568a15f8c0dc19e0356e70e3f5b7f07c3a7731b109bfdf95108f323"),
    "backup.pdf": (
        "https://bitcoiner.guide/backup.pdf",
        "d8b88bcca70aa834a659757ab7b92cceeb8c4335cef2ab23ee059c505e0ec2d2"),
    "12-word-seed-btc.pdf": (
        f"{MS}/12-word-seed-btc.pdf",
        "7eb2992446add2b35a10bc6db468719309ae28ab0d282a5d0f4ea1a30dfa1d24"),
    "24-word-seed-btc.pdf": (
        f"{MS}/24-word-seed-btc.pdf",
        "741b1add3a590a1db13d556766347ff116f95c4aae3fe49f7524d39ac194aa6b"),
    "shamir-seed-general.pdf": (
        f"{MS}/shamir-seed-general.pdf",
        "c6671a3a0e937bca4202b0ba0663798ebbaef148885d3c20ae6d42d9ab3ccfad"),
    "index.html": (
        f"{GH}/Bitcoin-Padawans/backup-seed-template/54998c38a95182d7c693a8c88ec6fac1bdd76813/index.html",
        "f932ccd15fbf458ebcde5660d17f5b32d75c5f7360cc042ae0adaf25f03c41f6"),
    # the two remote images of index.html, as served on 2026-11-20 and 2026-12-14
    "avatar-169398236.jpg": (
        "https://avatars.githubusercontent.com/u/169398236?v=4",
        "03ab186a272814851d85303e7d10119affe967f7f83b109267d75319366d054d"),
    "Bitcoin.svg": (
        "https://upload.wikimedia.org/wikipedia/commons/4/46/Bitcoin.svg",
        "b014fc93884b416f1ba5d95968a671700707d874b9353327b7c857d427893c6c"),
    "psst-worksheet.pdf": (
        f"{GH}/Sjlver/psst/7c211f5706e28582efbd515b54cafa4fd2a4703f/docs/psst-worksheet.pdf",
        "e77862ed1fea576dadbc31fc92c3b8adfe8a95648ac224ca478a0f4adb366e0f"),
    "worksheet-24.pdf": (
        f"{GH}/penlock-io/v1-en/fbfca8ef3e17c30a99de3962f870bd6caa9ffdd4/worksheet-24.pdf",
        "6142d70941fb9a614c2e8d62188f8c36a8c969c5f54b03115973bd6dc699b65c"),
    # the vendor URL (support.ledger.com/hc/en-us/article_attachments/360009323553/...) no longer answers
    "User_manual_-_Ledger_Nano_S.pdf": (
        "https://web.archive.org/web/20220405194411id_/https://support.ledger.com/hc/en-us/article_attachments/"
        "360009323553/User_manual_-_Ledger_Nano_S.pdf",
        "373c6ff6ab4c8c3b0ca2a25be2f1cfcd3547a267a28379556190bc7dd31b5367"),
    "ledger-nano-x-user-manual.pdf": (
        "https://asset.conrad.com/media10/add/160267/c1/-/en/002986338ML00/"
        "upute-za-rukovanje-2986338-ledger-nano-x-lnx-deon-hardver-novcanik-1-st.pdf",
        "26f3441ae6832bd3f8429d8142d061adf3510953a00fa3a6e2dafcdff362497a"),
    # attachment of the help article; its URL is signed and expires, it is read from the article (onekey_url)
    "recovery-sheet-1.png": (
        None,
        "fbd4b553ea61407569627714a769774e97b560cc7bb01775398d886a0f54365c"),
    # PNG exports of https://rapidtoolset.com/en/tool/bitcoin-voucher-generator: no downloadable file
    "bitcoin-voucher-18w-grid.png": (
        None,
        "b6a26b81fbff2b06fb804967594072399b301f7a1581e66c4e7e61f8dd904a90"),
    "bitcoin-voucher-24w-list.png": (
        None,
        "fec2f5aa2f1d672e7db6e97906e0058ebde6f5de583c2713f570d12f46c07544"),
}

GENERATED = {
    "bitcoin-voucher-18w-grid.png": "18 words, grid layout",
    "bitcoin-voucher-24w-list.png": "24 words, vertical list layout",
}

# id: (source file, method, page or image, PNG writer, SHA-256 of the pixels)
#   methods: pdf (page rendered by pdftoppm), image (file decoded), pdf-jpeg (JPEG data of an image of a page),
#            pdf-smask (image and soft mask of a page), html (printed by Chrome)
#   writer: ("magick", seconds of the tIME chunk, pHYs) or ("pillow",)
TEMPLATES = {
    "seedsigner_mnemonic_12w": ("mnemonic_12words_wfingerprint.pdf", "pdf", 1, ("magick", 23, True),
                                "0d1c016943365304358d6a0901dbdf41ae0c2b71073fe97f1cd36dfca32fb6d7"),
    "seedsigner_mnemonic_24w": ("mnemonic_24word_wfingerprint.pdf", "pdf", 1, ("magick", 23, True),
                                "661a669ac6c6a7abe617c71303372bd73f440364ce2c12986e17817d14d02bc6"),
    "trezor_seed24_inside": ("SEED_24_DIY_a98497df0a.pdf", "pdf", 2, ("magick", 24, True),
                             "0c48152bf5b62d9cd970ccaa961c50830ff883efbb1783803b6e8d0d6ae474e4"),
    "coldcard_backup_v3": ("coldcard-backup-card-v3.pdf", "pdf", 1, ("magick", 21, True),
                           "75dbe5e5b83368ec2826794d48145158705825d44a79143adf309570cd982dd2"),
    "coldcard_backup_v2": ("coldcard-backup-card-v2.pdf", "pdf", 1, ("magick", 21, True),
                           "25da2d520cda745d6efe1dd2250f6e4a3919c4e5cc48d10103421673e297e8de"),
    "bitcoinkeys_worksheet24": ("roll-24-word-seed.pdf", "pdf", 2, ("magick", 21, True),
                                "4065c799ea22230a4f9d10e72b56e6f789b4c87f97244fcd1ed6273fc6202be5"),
    "coldcard_microsd_password": ("microsd-password-v1.pdf", "pdf", 1, ("magick", 21, True),
                                  "3a7f6479c8faf0ac5d485fcf35ef79acce64f6cd3ffbba2a16bd309244f2625c"),
    "trezor_legacy_recovery_card": ("recovery_card.pdf", "pdf", 2, ("magick", 24, True),
                                    "ae0cad74cfe57eddb30603209474869a770995a84370f0fae699f50ad97650f4"),
    "foundation_passport_card": ("securitycard.pdf", "pdf", 1, ("magick", 21, True),
                                 "24c44d3f22f57d5701c44c21fbab47124ce2c4cdd1413cff5bf5fed2886b99ca"),
    "trezor_seed20_inside": ("SEED_20_DIY_0954e51a5d.pdf", "pdf", 2, ("magick", 24, True),
                             "88b53351074d9b96e38025f1239b3e455d90adfc9197d928b9176c81ba2243fc"),
    "keybackup_seedwords": ("sheet-2.png", "image", None, ("magick", 21, False),
                            "4f60a94ba1f9e56aa534ac943f7cbc9b5ffd9ec3f6c99b52b130e64585884cc9"),
    "bitcoinerguide_recovery_sheet": ("backup.pdf", "pdf", 1, ("pillow",),
                                      "623cc0d9ba2c401ae257e61327f11034caf2d89caa65fc3e8416c5243dee8df4"),
    "mnemonicbackup_12w_btc": ("12-word-seed-btc.pdf", "pdf", 1, ("pillow",),
                               "83d98571dfa8824ae4e1f7dd4197dfd62b408b92ebc64cbf9a3960540d888e28"),
    "mnemonicbackup_24w_btc": ("24-word-seed-btc.pdf", "pdf", 1, ("pillow",),
                               "b045b5a32bed98bef1ae7ae04c078c5a16130851a13da82f2caa5f333c4cea0d"),
    "mnemonicbackup_shamir33": ("shamir-seed-general.pdf", "pdf", 1, ("pillow",),
                                "f55a3337992761659b22ae0ef2f3d891bbe443390e6617f708fea75210a137b1"),
    "padawans_seed_backup": ("index.html", "html", 1, ("pillow",),
                             "71cc4c624e0b8608834f4980660ed6e78baffef6e1f72023257dfa5dd6c48f26"),
    "psst_worksheet_secret": ("psst-worksheet.pdf", "pdf", 1, ("pillow",),
                              "83f07778140a3207753a89a7a87b3242fc979a815b8b10bf71bef03ee7a88e52"),
    "psst_worksheet_share": ("psst-worksheet.pdf", "pdf", 2, ("pillow",),
                             "667ad69a4ff3905269f7fa0e9ef808bbf5abe7cad39524ab2b1ab3f94c277696"),
    "penlock_worksheet24_front": ("worksheet-24.pdf", "pdf", 1, ("pillow",),
                                  "80bd63e783d701deadb9750a137f6dced3fcdb3b0722364c22dde3adc3925f9c"),
    "rapidtoolset_18w_grid": ("bitcoin-voucher-18w-grid.png", "image", None, ("pillow",),
                              "1e1dd1248e04b246a8a250f081682f60221330b0cdd4281458884907b29afe62"),
    "rapidtoolset_24w_list": ("bitcoin-voucher-24w-list.png", "image", None, ("pillow",),
                              "885f0a7090943098e20b1352d31192030d37006eb6f51ed0b1cdefcd5670d9a7"),
    "trezor_one_card_2017": ("Recovery_seed_cards_2_eca2aebf2e.png", "image", None, ("pillow",),
                             "47214bae51ad98dff9f7daf79ad2e50cb7ad6f062709e84423dd8e300e1d4611"),
    # page 8, first image (389x699 JPEG, SHA-256 of the stored data: 8022c862...)
    "ledger_nanos_my_recovery_phrase": ("User_manual_-_Ledger_Nano_S.pdf", "pdf-jpeg", 8, ("pillow",),
                                        "c5bc79d9e737f7a421603b2bbf3bcc76f76342adeee802fb03d346814b0d7a0d"),
    # page 7, 700x566 image with its soft mask
    "ledger_nanox_recovery_sheet": ("ledger-nano-x-user-manual.pdf", "pdf-smask", 7, ("pillow",),
                                    "b5b919c1dc3187e56317d74f7ca31782552d158c94b6c60e6abfc55d5aea9ab3"),
    "onekey_recovery_sheet": ("recovery-sheet-1.png", "image", None, ("pillow",),
                              "92f0a9a6ce6d20817897ca39b1bc2cfee5cbe5f3bffc3ceafb8a42724fbf8d48"),
}
LEDGER_NANOS_JPEG_SHA256 = "8022c86238b63c7703f6783eda6065a918dda748e235c198e2e834c54d319ac3"

PADAWANS_REMOTE = {   # URL in index.html: (local file, content type)
    "https://avatars.githubusercontent.com/u/169398236?v=4": ("avatar-169398236.jpg", "image/jpeg"),
    "https://upload.wikimedia.org/wikipedia/commons/4/46/Bitcoin.svg": ("Bitcoin.svg", "image/svg+xml"),
}


class Unavailable(Exception):
    pass


# ---------------------------------------------------------------- PNG writer

def _filtered(a: np.ndarray, order) -> bytes:
    """Rows of the 8-bit gray image `a`, each prefixed by its PNG filter type; the filter of a row is the first
    one of `order` with the least sum of the filtered bytes taken as signed values (libpng and Pillow heuristic)."""
    a = a.astype(np.int16)
    h, w = a.shape
    up = np.vstack([np.zeros((1, w), np.int16), a[:-1]])
    left = np.hstack([np.zeros((h, 1), np.int16), a[:, :-1]])
    upleft = np.hstack([np.zeros((h, 1), np.int16), up[:, :-1]])
    pa, pb, pc = np.abs(up - upleft), np.abs(left - upleft), np.abs(left + up - 2 * upleft)
    paeth = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, upleft))
    predictor = {0: np.zeros_like(a), 1: left, 2: up, 3: (left + up) >> 1, 4: paeth}
    cands = [((a - predictor[f]) & 0xFF).astype(np.uint8) for f in order]
    sums = np.stack([np.minimum(c, 256 - c.astype(np.int32)).sum(1) for c in cands])
    best = np.argmin(sums, axis=0)
    out = np.empty((h, w + 1), np.uint8)
    out[:, 0] = np.array(order, np.uint8)[best]
    for j in range(len(order)):
        rows = best == j
        out[rows, 1:] = cands[j][rows]
    return out.tobytes()


def _chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def write_png(path: str, a: np.ndarray, writer):
    """8-bit gray PNG, encoded as ImageMagick 6.9 (libpng 1.6) or Pillow 11 wrote it on 2026-11-20."""
    h, w = a.shape
    if writer[0] == "magick":
        order, level, block = (0, 1, 2, 3, 4), 7, 32768
    else:
        order, level, block = (0, 2, 1, 4), 6, 65536
    z = zlib.compressobj(level, zlib.DEFLATED, 15, 9, zlib.Z_FILTERED)
    data = z.compress(_filtered(a, order)) + z.flush()
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    if writer[0] == "magick":
        png += _chunk(b"gAMA", struct.pack(">I", 45455)) + _chunk(b"bKGD", struct.pack(">H", 255))
        if writer[2]:   # 150 dpi
            png += _chunk(b"pHYs", struct.pack(">IIB", 5905, 5905, 1))
        png += _chunk(b"tIME", struct.pack(">HBBBBB", 2026, 11, 20, 5, 45, writer[1]))
    for i in range(0, len(data), block):
        png += _chunk(b"IDAT", data[i:i + block])
    if writer[0] == "magick":
        for key in (b"date:create", b"date:modify"):
            png += _chunk(b"tEXt", key + b"\0" + b"2026-11-20T05:45:03+00:00")
    png += _chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def pixel_digest(a: np.ndarray) -> str:
    return hashlib.sha256(f"{a.shape[1]}x{a.shape[0]}\n".encode() + a.tobytes()).hexdigest()


# ---------------------------------------------------------------- rendering

def gray(im: Image.Image) -> np.ndarray:
    """Transparency flattened on white, then Pillow's RGB to L conversion."""
    im = im.convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    return np.asarray(bg.convert("L"))


def pdf_page(pdf: str, page: int, tmp: str) -> np.ndarray:
    subprocess.run(["pdftoppm", "-gray", "-r", "150", "-png", "-f", str(page), "-l", str(page), "-singlefile",
                    pdf, os.path.join(tmp, "page")], check=True)
    with Image.open(os.path.join(tmp, "page.png")) as im:
        return np.asarray(im.convert("L"))


def pdf_images(pdf: str, page: int, tmp: str, fmt: str) -> list:
    d = os.path.join(tmp, "img")
    os.makedirs(d, exist_ok=True)
    subprocess.run(["pdfimages", fmt, "-f", str(page), "-l", str(page), pdf, os.path.join(d, "i")], check=True)
    return sorted(os.path.join(d, n) for n in os.listdir(d))


def print_html(page: str, work: str, tmp: str) -> str:
    """index.html printed to PDF as on 2026-11-20 (Chrome through Playwright), remote images served locally."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise Unavailable("needs Playwright (pip install playwright) and Google Chrome")
    src = os.path.join(tmp, "index.html")
    shutil.copyfile(page, src)
    out = os.path.join(tmp, "page.pdf")
    local = {u: (os.path.join(work, f), t) for u, (f, t) in PADAWANS_REMOTE.items()}

    def route(r):
        u = r.request.url
        if u in local:
            with open(local[u][0], "rb") as f:
                r.fulfill(status=200, body=f.read(), content_type=local[u][1])
        elif u.startswith("file:"):
            r.continue_()
        else:
            r.abort()

    try:
        with sync_playwright() as p:
            b = p.chromium.launch(channel="chrome", chromium_sandbox=True)
            print(f"  Chrome {b.version}")
            ctx = b.new_context(java_script_enabled=False)
            ctx.route("**/*", route)
            pg = ctx.new_page()
            pg.goto("file://" + src)
            pg.wait_for_timeout(2000)
            pg.pdf(path=out, format="A4", landscape=True, print_background=True, prefer_css_page_size=True)
            b.close()
    except Exception as e:
        raise Unavailable(f"Chrome print failed ({e.__class__.__name__}: {str(e).splitlines()[0]})")
    return out


def render(tid: str, path: str, method: str, page, work: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        if method == "pdf":
            return pdf_page(path, page, tmp)
        if method == "image":
            with Image.open(path) as im:
                return gray(im)
        if method == "pdf-jpeg":
            first = pdf_images(path, page, tmp, "-j")[0]
            if sha256_file(first) != LEDGER_NANOS_JPEG_SHA256:
                raise Unavailable("extracted JPEG data differ from those of 2026-11-20 (pdfimages)")
            with Image.open(first) as im:
                return gray(im)
        if method == "pdf-smask":
            image, mask = pdf_images(path, page, tmp, "-png")[:2]
            with Image.open(image) as im, Image.open(mask) as m:
                rgb = im.convert("RGB")
                flat = Image.new("RGB", rgb.size, "white")
                flat.paste(rgb, (0, 0), m.convert("L"))
            return gray(flat)
        if method == "html":
            return pdf_page(print_html(path, work, tmp), page, tmp)
    raise ValueError(method)


# ---------------------------------------------------------------- sources

def onekey_url() -> str:
    """Current signed URL of the template image in the OneKey help article."""
    req = urllib.request.Request(ONEKEY_ARTICLE, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        page = r.read().decode("utf-8", "replace")
    m = re.search(r'src="(https://[^"]*intercom-attachments[^"]*/1542334599/[^"]+)"', page)
    if not m:
        raise Unavailable(f"image not found in {ONEKEY_ARTICLE}")
    return html.unescape(m.group(1))


def get(name: str, work: str, mirror, offline: bool) -> str:
    url, sha = FILES[name]
    target = os.path.join(work, name)
    if url is None:   # mirror (or work directory) first; the URL is resolved only if a download is needed
        try:
            return fetch("", sha, target, SOURCE, VERSION, mirror, offline=True)
        except SystemExit:
            if name in GENERATED:
                raise Unavailable(
                    f"{name} is a PNG export of https://rapidtoolset.com/en/tool/bitcoin-voucher-generator "
                    f"({GENERATED[name]}, default colours, empty title and subtitle), not a downloadable file; "
                    f"put the file of SHA-256 {sha} in {SOURCE}/{VERSION}/ of the mirror")
            if offline:
                raise Unavailable(f"{name}: not in the mirror ({SOURCE}/{VERSION}) and --offline")
            url = onekey_url()
    try:
        return fetch(url, sha, target, SOURCE, VERSION, mirror, offline)
    except SystemExit as e:
        raise Unavailable(str(e))


def tool_versions() -> str:
    try:
        v = subprocess.run(["pdftoppm", "-v"], capture_output=True, text=True).stderr.split("\n")[0]
    except FileNotFoundError:
        v = "pdftoppm not found (poppler-utils)"
    import PIL
    return f"{v}; Pillow {PIL.__version__}; numpy {np.__version__}; zlib {zlib.ZLIB_RUNTIME_VERSION}"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    a = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out_dir")
    a.add_argument("--templates", default=os.path.join(here, "data", "card_templates.json"),
                   help="list of the templates with the SHA-256 of their PNG (default: %(default)s)")
    a.add_argument("--work", default=None, help="directory of the source files (default: OUT_DIR/.sources)")
    a.add_argument("--check", action="store_true", help="only check the PNG files already in OUT_DIR")
    add_mirror_argument(a)
    a = a.parse_args()
    expected = {t["id"]: t["sha256"] for t in json.load(open(a.templates))}
    missing = sorted(set(expected) - set(TEMPLATES))
    if missing:
        sys.exit(f"no recipe for: {', '.join(missing)}")
    os.makedirs(a.out_dir, exist_ok=True)
    work = a.work or os.path.join(a.out_dir, ".sources")
    if not a.check:
        print(tool_versions())
    ok, bad = 0, []
    for tid, sha in expected.items():
        out = os.path.join(a.out_dir, tid + ".png")
        if a.check:
            if os.path.exists(out) and sha256_file(out) == sha:
                ok += 1
            else:
                bad.append((tid, "missing" if not os.path.exists(out) else "SHA-256 mismatch"))
            continue
        name, method, page, writer, pixels = TEMPLATES[tid]
        try:
            path = get(name, work, a.mirror, a.offline)
            if method == "html":
                for f, _ in PADAWANS_REMOTE.values():
                    get(f, work, a.mirror, a.offline)
            px = render(tid, path, method, page, work)
            write_png(out, px, writer)
        except Unavailable as e:
            bad.append((tid, f"not rebuilt: {e}"))
            continue
        if sha256_file(out) == sha:
            ok += 1
        elif pixel_digest(px) != pixels:
            bad.append((tid, f"pixels differ from the 2026-11-20 render ({method}); expected PNG SHA-256 {sha}"))
        else:
            bad.append((tid, f"pixels identical, PNG encoding differs (zlib {zlib.ZLIB_RUNTIME_VERSION}); "
                             f"expected PNG SHA-256 {sha}"))
    for tid, why in bad:
        print(f"{tid}: {why}")
    print(f"{ok}/{len(expected)} templates identical to the expected SHA-256 in {a.out_dir}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
