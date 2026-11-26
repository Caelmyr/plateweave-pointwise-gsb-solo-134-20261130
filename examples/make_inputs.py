"""Generate synthetic prints and aligned originals for the local sample bench."""

from pathlib import Path
from math import cos, sin, pi
from collections import Counter
import json

from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np


ROOT = Path(__file__).resolve().parent
SIZE = (776, 541)
MARKS = ((71, 60), (702, 65), (74, 445), (700, 447))
SHIFTS = {"reference": (0, 0), "cyan": (7, -6), "magenta": (-6, 3), "yellow": (4, 8)}
INKS = [(31, 47, 66), (18, 119, 139), (172, 35, 87), (249, 187, 46)]
PAPER = np.array([249, 246, 231], dtype=float)
STRENGTH = [.92, .83, .86, .78]
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
SERIF_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"


def font(size, serif=False):
    f = Path(SERIF_PATH if serif else FONT_PATH)
    return ImageFont.truetype(str(f), size) if f.is_file() else ImageFont.load_default(size)


def blank(value=248):
    gray = Image.new("L", SIZE, value)
    return gray, ImageDraw.Draw(gray)


def common(canvas, dark):
    for x, y in MARKS:
        canvas.line((x - 13, y, x + 13, y), fill=dark, width=3)
        canvas.line((x, y - 13, x, y + 13), fill=dark, width=3)


def leaf(draw, x, y, u, v, size, dark, contour=False):
    n = np.array([u, v], dtype=float)
    n /= np.linalg.norm(n)
    focus = np.array([x, y])
    ort = np.array([-n[1], n[0]])
    points = [tuple(focus), tuple(focus + n * size * .38 + ort * size * .32),
              tuple(focus + n * size * .81 + ort * size * .16), tuple(focus + n * size),
              tuple(focus + n * size * .68 - ort * size * .18),
              tuple(focus + n * size * .28 - ort * size * .14)]
    if contour:
        draw.line(points + [points[0]], fill=dark, width=2, joint="curve")
        draw.line((points[0], points[3]), fill=dark, width=1)
    else:
        draw.polygon(points, fill=dark)


def ruled_area(key):
    im, d = blank()
    common(d, 29)
    d.text((125, 99), "NIGHT GARDEN", font=font(54, True), fill=29)
    d.text((129, 174), "P L A T E  N O  0 7   /   P R I N T  S T U D I E S", font=font(13), fill=38)
    d.rounded_rectangle((120, 88, 655, 347), radius=19, outline=52, width=2)
    d.line((128, 199, 635, 199), fill=63, width=2)
    d.line((239, 316, 287, 278, 324, 237, 361, 215), fill=37, width=3)
    d.line((277, 283, 255, 235), fill=34, width=2)
    d.line((326, 236, 353, 267, 371, 285), fill=35, width=2)
    for spec in ((325, 244, 1, -.38, 112), (280, 269, -1, -.78, 91), (255, 267, -.85, .38, 78),
                 (354, 260, .96, .92, 88), (275, 293, .8, .3, 82), (337, 225, .9, -.24, 94),
                 (250, 247, -.3, -1, 75)):
        leaf(d, *spec, 47, contour=True)
    d.ellipse((479, 224, 576, 316), outline=45, width=4)
    d.ellipse((497, 242, 558, 298), outline=49, width=1)
    d.ellipse((513, 255, 543, 285), outline=53, width=2)
    d.line((479, 270, 576, 270), fill=54, width=1)
    d.line((528, 224, 528, 316), fill=54, width=1)
    for i, level in enumerate([248, 218, 183, 137, 110, 61, 24]):
        x = 448 + i * 30
        d.rectangle((x, 386, x + 29, 411), fill=level)
    for i in range(11):
        x = 124 + i * 20
        h = 12 if i % 5 == 0 else 6
        d.line((x, 376, x, 376 + h), fill=40, width=2)
    d.line((124, 376, 324, 376), fill=32, width=1)
    d.text((126, 395), "0                       25                       50 mm", font=font(12), fill=50)
    for j in range(7):
        for i in range(16):
            x, y = 139 + j * 2 + i * 8, 450 + i % 2 * 2 + j * 7
            r = 1 + (i % 4 == 0)
            d.ellipse((x - r, y - r, x + r, y + r), fill=48)
    d.text((444, 477), "A / KEY     ·     3 COLOR SET", font=font(10), fill=61)
    return im


def cyan():
    im, d = blank()
    common(d, 31)
    d.polygon([(147, 236), (597, 219), (628, 281), (568, 331), (196, 322)], fill=138)
    d.rounded_rectangle((119, 85, 651, 348), radius=20, outline=95, width=5)
    for spec in ((329, 244, 1, -.38, 111), (278, 270, -1, -.78, 91), (256, 267, -.85, .38, 78),
                 (354, 260, .96, .92, 86), (280, 293, .8, .3, 82), (244, 245, -.3, -1, 70)):
        leaf(d, *spec, 45)
    for j in range(8):
        for i in range(15):
            u, v = 461 + j * 3 + i * 12, 425 + i % 2 * 4 + j * 8
            r = 2 + (i % 6 == 0)
            d.ellipse((u - r, v - r, u + r, v + r), fill=49)
    return im


def magenta():
    im, d = blank()
    common(d, 27)
    d.text((126, 104), "NIGHT GARDEN", font=font(54, True), fill=187)
    d.ellipse((474, 220, 579, 318), fill=142)
    d.arc((490, 239, 561, 304), 35, 315, fill=70, width=5)
    d.ellipse((512, 255, 544, 287), fill=48)
    d.line((350, 273, 370, 273, 384, 264, 414, 270, 433, 249), fill=88, width=2)
    for spec in ((306, 275, .75, -.65, 82), (280, 270, -.92, -.62, 88),
                 (262, 264, -.83, .38, 74), (351, 268, .8, .91, 71)):
        leaf(d, *spec, 91)
    for j in range(6):
        for i in range(16):
            x = 259 + i * 11 + j * 3
            y = 445 + j * 10 - i // 5
            r = 2 + (j >= 4)
            d.ellipse((x - r, y - r, x + r, y + r), fill=86)
    return im


def yellow():
    im, d = blank()
    common(d, 29)
    d.ellipse((395, 208, 501, 313), fill=121)
    d.ellipse((411, 228, 482, 298), fill=59)
    for k in range(20):
        a = k * pi / 10
        x0, y0 = 445 + 47 * cos(a), 261 + 47 * sin(a)
        x1, y1 = 445 + 57 * cos(a), 261 + 57 * sin(a)
        d.line((x0, y0, x1, y1), fill=79, width=2)
    d.rectangle((124, 186, 633, 194), fill=133)
    for i in range(5):
        leaf(d, 297 + i * 7, 281 + i * 2, 0.8, -0.3, 74, 117)
    for j in range(6):
        for i in range(17):
            x, y = 490 + i * 9 - j * 4, 442 + j * 11
            d.ellipse((x - 2, y - 2, x + 2, y + 2), fill=103)
    return im


def save_source(mono, name, move, gap):
    base = Image.new("RGBA", SIZE, (0, 0, 0, 0))
    native = Image.merge("RGBA", (mono, mono, mono, Image.new("L", SIZE, 255)))
    base.paste(native, move)
    if gap:
        ImageDraw.Draw(base).polygon(gap, fill=(0, 0, 0, 0))
    base.save(ROOT / name)
    return np.asarray(mono, dtype=float)


key = ruled_area("main")
c = cyan()
m = magenta()
y = yellow()
gaps = {
    "reference": [(594, 319), (642, 324), (648, 351), (595, 349)],
    "cyan": [(259, 254), (275, 249), (288, 277), (264, 283)],
    "magenta": [(129, 410), (158, 413), (159, 436), (135, 435)],
    "yellow": [(493, 374), (519, 380), (515, 424), (494, 413)],
}
names = ["key-plate.png", "blue-plate.png", "berry-plate.png", "gold-plate.png"]
proof = np.broadcast_to(PAPER / 255, (SIZE[1], SIZE[0], 3)).copy()
for (role, move), img, name, color, strength in zip(SHIFTS.items(), (key, c, m, y), names, INKS, STRENGTH):
    plate = save_source(img, name, move, gaps[role])
    ink = np.clip((.96 - plate / 255) / .96, 0, 1)
    proof *= 1 - ink[..., None] * strength * (1 - np.array(color) / 255)
rng = np.random.default_rng(721)
j, i = np.mgrid[:SIZE[1], :SIZE[0]]
texture = 1 + .025 * np.sin(i / 112) - .018 * np.cos(j / 46) + rng.normal(0, 0.009, j.shape)
proof *= texture[..., None]
source = Image.fromarray((np.clip(proof, 0, 1) * 255).astype(np.uint8), "RGB").filter(ImageFilter.GaussianBlur(.58)).convert("RGBA")
proof_source = Image.new("RGBA", SIZE, (0, 0, 0, 0))
proof_source.paste(source, (3, -2))
ImageDraw.Draw(proof_source).polygon([(270, 538), (364, 533), (365, 506), (275, 503)], fill=(0, 0, 0, 0))
proof_source.save(ROOT / "press-proof.png")

def box(x, y, w, h):
    return {"x": x, "y": y, "width": w, "height": h}

default = {
    "box": box(49, 43, 684, 466),
    "line_start": [164, 283],
    "line_end": [603, 283],
    "scale": {"origin": [124, 376], "end": [324, 376], "length_mm": 50},
    "placements": {role: [1, 0, 0, 1, -move[0], -move[1]] for role, move in SHIFTS.items() if role != "reference"},
    "pairs": [{"base": list(pair), "moving": [pair[0] + 7, pair[1] - 6], "label": f"P{index + 1}"}
              for index, pair in enumerate(MARKS)],
    "tool_options": {"proof_placement": [1, 0, 0, 1, -3, 2]},
    "sample_presets": {
      "marks": {"box": box(45, 40, 689, 427)},
      "paper": {"box": box(128, 202, 44, 24)},
      "strip": {"box": box(448, 386, 210, 26)},
      "edge": {"box": box(190, 190, 240, 24), "line_start": [188, 198], "line_end": [429, 198]},
      "screen": {"box": box(131, 446, 136, 55)},
      "dots": {"box": box(131, 446, 136, 55), "options": {"dot_luma_contrast": 0.10}},
      "square": {"box": box(479, 224, 97, 91)},
      "profile": {"box": box(145, 185, 477, 111), "line_start": [150, 280], "line_end": [609, 280]},
      "strokes": {"box": box(140, 192, 481, 29), "line_start": [154, 199], "line_end": [611, 199]},
      "drift": {"box": box(100, 70, 565, 342)},
      "ruler": {"box": box(120, 368, 211, 32), "line_start": [124, 380], "line_end": [324, 380]},
      "limit": {"options": {"physical_limits": [-17, -80, 138, -8]}},
    },
}
default['sample_presets'].update({'gridline': {'options': {'target_rows': 2, 'target_columns': 2, 'grid_points': [[71, 60], [702, 65], [74, 445], [700, 447]]}}, 'ruledge': {'box': {'x': 144, 'y': 189, 'width': 438, 'height': 20}, 'line_start': [166, 197], 'line_end': [564, 197]}, 'edge': {'box': {'x': 462, 'y': 380, 'width': 150, 'height': 34}, 'line_start': [478, 386], 'line_end': [610, 386], 'options': {'edge_direction': 'falling', 'edge_half_width': 8, 'edge_contrast': 0.07}}, 'fidaxis': {'options': {'fiducial_points': [[71, 60], [702, 65], [74, 445], [700, 447]]}}, 'swatches': {'box': {'x': 445, 'y': 383, 'width': 218, 'height': 32}, 'line_start': [449, 399], 'line_end': [656, 399]}, 'frame': {'box': {'x': 120, 'y': 88, 'width': 535, 'height': 259}}, 'margin': {'box': {'x': 120, 'y': 88, 'width': 535, 'height': 259}}, 'color': {'options': {'source_role': 'proof'}, 'moving_box': {'x': 93, 'y': 87, 'width': 587, 'height': 251}}, 'palette': {'options': {'source_role': 'proof'}, 'moving_box': {'x': 93, 'y': 87, 'width': 587, 'height': 251}}})
(ROOT / "bench-settings.json").write_text(json.dumps(default, indent=2) + "\n")
