"""
Generate a realistic handwritten-style digital signature image for the Registrar.
Saves to assets/signature.png with a transparent background.
"""

from pathlib import Path
import math
from PIL import Image, ImageDraw

W, H = 320, 100
img = Image.new("RGBA", (W, H), (255, 255, 255, 0))
draw = ImageDraw.Draw(img)

INK = (10, 40, 120, 230)   # dark navy-blue ink, slight transparency


def smooth_line(draw, points, width=3):
    """Draw a smooth polyline through points using short segments."""
    for i in range(len(points) - 1):
        draw.line([points[i], points[i + 1]], fill=INK, width=width)


# ── Stroke 1: a tall looping 'R' ascender ──────────────────────────────────
r_loop = []
for t in range(0, 100):
    angle = math.pi * t / 50          # 0 → 2π
    x = 28 + 14 * math.sin(angle) * (1 - t / 200)
    y = 60 - 30 * math.cos(angle) * (1 - t / 200)
    r_loop.append((x, y))
smooth_line(draw, r_loop, 3)

# ── Stroke 2: descending tail of 'R' ───────────────────────────────────────
tail = [(35, 55), (42, 65), (50, 72), (60, 75), (68, 74)]
smooth_line(draw, tail, 3)

# ── Stroke 3: 'e' curve ────────────────────────────────────────────────────
e_pts = [(72, 68), (80, 60), (90, 58), (96, 62), (90, 70), (80, 73), (74, 70)]
smooth_line(draw, e_pts, 3)

# ── Stroke 4: 'g' with descender loop ──────────────────────────────────────
g_body = [(100, 68), (108, 60), (116, 58), (122, 63), (120, 72), (110, 76), (103, 72)]
smooth_line(draw, g_body, 3)
g_desc = [(120, 65), (126, 72), (127, 82), (122, 88), (114, 90), (108, 86)]
smooth_line(draw, g_desc, 3)

# ── Stroke 5: flowing underscore / flourish ───────────────────────────────
flourish = []
for t in range(0, 120):
    x = 30 + t * 2.1
    y = 82 + 6 * math.sin(t * 0.18) * math.exp(-t / 90)
    flourish.append((x, y))
smooth_line(draw, flourish, 2)

# ── Stroke 6: 'i' stem + dot ───────────────────────────────────────────────
smooth_line(draw, [(140, 60), (140, 75)], 3)
draw.ellipse([(137, 54), (143, 60)], fill=INK)

# ── Stroke 7: 's' curve ────────────────────────────────────────────────────
s_top = [(148, 62), (155, 58), (163, 60), (158, 68)]
smooth_line(draw, s_top, 3)
s_bot = [(158, 68), (150, 72), (155, 76), (163, 74)]
smooth_line(draw, s_bot, 3)

# ── Stroke 8: 't' with crossbar ────────────────────────────────────────────
smooth_line(draw, [(172, 52), (172, 76)], 3)          # stem
smooth_line(draw, [(164, 63), (181, 63)], 2)           # crossbar

# ── Stroke 9: 'r' ──────────────────────────────────────────────────────────
smooth_line(draw, [(186, 75), (186, 60), (192, 58), (198, 60)], 3)

# ── Stroke 10: 'a' ─────────────────────────────────────────────────────────
a_pts = [(205, 68), (213, 60), (221, 60), (225, 65), (223, 73),
         (213, 76), (206, 72), (225, 72), (228, 68), (228, 76)]
smooth_line(draw, a_pts, 3)

# ── Stroke 11: final long curving tail ─────────────────────────────────────
end_tail = []
for t in range(0, 80):
    x = 232 + t * 1.0
    y = 72 - 10 * math.sin(t * 0.07) * (1 - t / 100)
    end_tail.append((x, y))
smooth_line(draw, end_tail, 2)

# ── Date line underline (like the sample circular) ─────────────────────────
smooth_line(draw, [(28, 90), (200, 90)], 1)

# ── Save ───────────────────────────────────────────────────────────────────
out = Path(__file__).parent / "assets" / "signature.png"
img.save(out, "PNG")
print(f"Saved signature → {out}")
