"""App icon drawn with Pillow (used for the tray, the window and the .exe)."""

from __future__ import annotations

import math

from PIL import Image, ImageDraw


def icon_image(size: int = 256) -> Image.Image:
    s = size
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((s * 0.03, s * 0.03, s * 0.97, s * 0.97), fill=(20, 24, 34, 255))
    c = s / 2
    # 8 direction spokes with uneven -> even lengths
    for k in range(8):
        a = math.radians(k * 45)
        r = s * 0.36
        d.line((c, c, c + r * math.cos(a), c - r * math.sin(a)), fill=(90, 100, 120, 255), width=max(1, s // 40))
    pts = [(c + s * 0.3 * math.cos(math.radians(k * 45)), c - s * 0.3 * math.sin(math.radians(k * 45)))
           for k in range(8)]
    d.polygon(pts, outline=(255, 196, 0, 255), width=max(2, s // 18))
    d.ellipse((c - s * 0.07, c - s * 0.07, c + s * 0.07, c + s * 0.07), fill=(255, 196, 0, 255))
    return img


def write_ico(path) -> None:
    icon_image(256).save(path, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
