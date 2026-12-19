"""Contact sheet of images: python contact_sheet.py OUT.png COLS WIDTH img1 img2 ..."""
import sys
from PIL import Image
out, cols, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ims = [Image.open(p).convert("RGB") for p in sys.argv[4:]]
cw = W // cols
tiles = [im.resize((cw, round(im.height * cw / im.width))) for im in ims]
rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
H = sum(max(t.height for t in r) for r in rows)
sh = Image.new("RGB", (W, H), (255, 255, 255))
y = 0
for r in rows:
    for j, t in enumerate(r):
        sh.paste(t, (j * cw, y))
    y += max(t.height for t in r)
sh.save(out, quality=88)
