"""Week 2 LinkedIn image: one real training note before and after the AI rewrite, plus the result.

Usage: uv run --offline python scripts/make_linkedin_week2_image.py docs/posts/linkedin_week2.png
Texts are row train-000029 of data/main/train_template_only.jsonl and train_final_v2.jsonl
(trimmed); the numbers are protocol P on messy3 (template 0.789, v2 0.553, runs/eval).
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(sys.argv[1])
W, H = 1200, 1500
L, R = 80, 1120
BG, INK, INK2 = "#ffffff", "#191919", "#5f5f5f"
CARD_A, CARD_B = "#f3f6fa", "#fdf1ec"
EDGE_A, EDGE_B = "#257de0", "#d9622b"
FONTS = Path(r"C:\Windows\Fonts")


def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


head_f = font("seguisb.ttf", 64)
kick_f = font("segoeui.ttf", 34)
lab_f = font("seguisb.ttf", 30)
body_f = font("segoeui.ttf", 31)
mono_f = font("consola.ttf", 29)
big_f = font("seguisb.ttf", 92)
cap_f = font("segoeui.ttf", 28)
foot_f = font("segoeui.ttf", 24)


def wrap(d, text, f, width):
    out, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}".strip()
        if cur and d.textlength(t, font=f) > width:
            out.append(cur)
            cur = w
        else:
            cur = t
    return out + ([cur] if cur else [])


img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)
y = 70
for line in ("AI made my data \u201cbetter\u201d.", "My model got worse."):
    d.text((L, y), line, font=head_f, fill=INK)
    y += 80
y += 10
d.text((L, y), "Same prison case note, before and after an AI rewrite:", font=kick_f, fill=INK2)
y += 70

# Card 1: the original note (a story)
story = ("My brother Anwar Khan is from Kanpur Nagar. The police picked him up on 29/09/2025. "
         "They put sections 380 and 501 of the IPC on him. He has never been convicted of "
         "anything before. There is no other case against him. I am telling you this on "
         "18th March 2027.")
lines = wrap(d, story, body_f, R - L - 60)
h = 70 + 42 * len(lines) + 30
d.rounded_rectangle((L, y, R, y + h), radius=18, fill=CARD_A)
d.rectangle((L, y + 18, L + 8, y + h - 18), fill=EDGE_A)
d.text((L + 36, y + 24), "BEFORE: how a brother tells it", font=lab_f, fill=EDGE_A)
ty = y + 70
for line in lines:
    d.text((L + 36, ty), line, font=body_f, fill=INK)
    ty += 42
y += h + 30

# Card 2: the rewrite (a form)
form = ["Name: Anwar Khan", "Place: Kanpur Nagar", "Custody date: 29/09/2025",
        "Reference date: 18th March 2027", "Sections: 380 and 501 of the IPC"]
h = 70 + 42 * len(form) + 30
d.rounded_rectangle((L, y, R, y + h), radius=18, fill=CARD_B)
d.rectangle((L, y + 18, L + 8, y + h - 18), fill=EDGE_B)
d.text((L + 36, y + 24), "AFTER: the AI turned it into a form", font=lab_f, fill=EDGE_B)
ty = y + 72
for line in form:
    d.text((L + 36, ty), line, font=mono_f, fill=INK)
    ty += 42
y += h + 50

# Result strip
d.text((L, y), "On the messiest real-world-style notes, right answers:", font=kick_f, fill=INK2)
y += 64
col = (R - L) // 2
d.text((L, y), "79%", font=big_f, fill=EDGE_A)
d.text((L + col, y), "55%", font=big_f, fill=EDGE_B)
y += 112
d.text((L, y), "trained on the plain originals", font=cap_f, fill=INK)
d.text((L + col, y), "trained on the \u201cimproved\u201d data", font=cap_f, fill=INK)
y += 70
d.line((L, y, R, y), fill="#e3e3e3", width=2)
y += 24
d.text((L, y), "Rihai: open AI that screens undertrial case notes for bail under Section 479 BNSS.",
       font=foot_f, fill=INK2)
d.text((L, y + 34), "Synthetic notes, real lesson: train on the world you will meet.", font=foot_f,
       fill=INK2)

img = img.crop((0, 0, W, min(H, y + 100)))
OUT.parent.mkdir(parents=True, exist_ok=True)
img.save(OUT, "PNG", optimize=True)
print("written", OUT, img.size)
