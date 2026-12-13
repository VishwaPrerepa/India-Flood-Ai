"""
Draw the app icon (a white water drop with waves on a blue tile) and save it
as icon.png (Linux) and icon.ico (Windows). Run once; the results are saved in
this folder:  python packaging/make_icon.py
"""

import math
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SIZE = 1024  # draw big, then shrink: smooth edges


def draw() -> Image.Image:
    img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Blue tile with rounded corners, a little lighter at the top
    tile = Image.new("RGBA", (SIZE, SIZE))
    for y in range(SIZE):
        t = y / SIZE
        tile.paste((int(28 - 10 * t), int(126 - 26 * t), int(214 - 43 * t), 255), (0, y, SIZE, y + 1))
    mask = Image.new("L", (SIZE, SIZE), 0)
    ImageDraw.Draw(mask).rounded_rectangle((40, 40, SIZE - 40, SIZE - 40), radius=210, fill=255)
    img.paste(tile, (0, 0), mask)

    # White water drop: a circle with a pointed top
    cx, cy, r = SIZE / 2, SIZE * 0.6, SIZE * 0.25
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill="white")
    tip = (cx, SIZE * 0.14)
    angle = math.asin(r / (cy - tip[1]))
    left = (cx - r * math.cos(angle), cy - r * math.sin(angle))
    right = (cx + r * math.cos(angle), cy - r * math.sin(angle))
    d.polygon([tip, left, right], fill="white")

    # Two blue waves across the drop
    half = 0.017 * SIZE  # half the wave's thickness
    for y0 in (cy + 0.05 * SIZE, cy + 0.14 * SIZE):
        xs = range(int(cx - r), int(cx + r) + 1)
        middle = [y0 + 0.025 * SIZE * math.sin((x - cx) / (0.06 * SIZE)) for x in xs]
        band = ([(x, y - half) for x, y in zip(xs, middle)]
                + [(x, y + half) for x, y in reversed(list(zip(xs, middle)))])
        d.polygon(band, fill=(25, 113, 194, 255))
    # Clip the waves to the drop again (keep only blue inside white)
    drop = Image.new("L", (SIZE, SIZE), 0)
    dd = ImageDraw.Draw(drop)
    dd.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
    dd.polygon([tip, left, right], fill=255)
    outside = Image.composite(Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0)), img, drop)
    img = Image.composite(img, outside, drop)
    img.paste(tile, (0, 0), Image.composite(Image.new("L", (SIZE, SIZE), 0), mask, drop))
    return img


def main():
    icon = draw().resize((512, 512), Image.LANCZOS)
    icon.save(HERE / "icon.png")
    icon.save(HERE / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                                       (128, 128), (256, 256)])
    print("Saved icon.png and icon.ico")


if __name__ == "__main__":
    main()
