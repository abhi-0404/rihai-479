"""Week 1 LinkedIn image: share of 300 unseen test notes screened correctly."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(sys.argv[1])
W, H = 1200, 1200
SURFACE, INK, INK2, RULE = "#ffffff", "#191919", "#666666", "#e3e3e3"
ACCENT, CONTEXT = "#257de0", "#b9b9b9"

FONTS = Path(r"C:\Windows\Fonts")


def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


title_f = font("seguisb.ttf", 54)
sub_f = font("segoeui.ttf", 32)
label_f = font("segoeui.ttf", 34)
label_bold = font("seguisb.ttf", 34)
value_f = font("seguisb.ttf", 44)
foot_f = font("segoeui.ttf", 26)
tag_f = font("seguisb.ttf", 30)

rows = [
    ("Simple pattern matcher (no AI)", 52.3, False),
    ("Qwen3.5 4B, untrained", 83.3, False),
    ("Rihai-4B, trained with Adaption AutoScientist", 97.7, True),
]

img = Image.new("RGB", (W, H), SURFACE)
d = ImageDraw.Draw(img)
L, R = 80, W - 80

y = 80
d.text((L, y), "Rihai: screening undertrials", font=title_f, fill=INK)
y += 70
d.text((L, y), "under Section 479 BNSS", font=title_f, fill=INK)
y += 92
d.text((L, y), "Share of 300 unseen case notes (English, Hindi, Roman Hindi)", font=sub_f, fill=INK2)
y += 44
d.text((L, y), "screened correctly", font=sub_f, fill=INK2)
y += 70
d.line((L, y, R, y), fill=RULE, width=2)
y += 56

bar_h, gap_after = 96, 70
max_w = R - L - 150  # room for the value label at 100%
for label, pct, hi in rows:
    d.text((L, y), label, font=label_bold if hi else label_f, fill=INK)
    y += 54
    w = round(max_w * pct / 100)
    colour = ACCENT if hi else CONTEXT
    # flat start at the baseline, 4px rounded data end
    d.rounded_rectangle((L, y, L + w, y + bar_h), radius=4, fill=colour)
    d.rectangle((L, y, L + 4, y + bar_h), fill=colour)
    d.text((L + w + 18, y + bar_h / 2), f"{pct:.1f}%", font=value_f, fill=INK, anchor="lm")
    if hi:
        d.text((L + 24, y + bar_h / 2), "+14 points over untrained", font=tag_f, fill=SURFACE,
               anchor="lm")
    y += bar_h + gap_after

y = H - 120
d.line((L, y, R, y), fill=RULE, width=2)
d.text((L, y + 24), "Trained on Adaption AutoScientist. Adaptive Intelligence Challenge, Week 1.",
       font=foot_f, fill=INK2)
d.text((L, y + 60), "A screening aid for legal aid workers, not legal advice.", font=foot_f, fill=INK2)

img.save(OUT, "PNG", optimize=True)
print("written", OUT, img.size)
