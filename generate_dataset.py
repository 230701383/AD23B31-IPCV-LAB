"""
Multi-Crop Dataset Generator
Generates synthetic images for:
  🍅 Tomato  — 4 stages: Seedling, Vegetative, Flowering, Fruiting
  🌶  Chilli  — 4 stages: Seedling, Vegetative, Flowering, Fruiting
  🌽 Corn    — 4 stages: Seedling, Vegetative, Tasseling, Harvesting
"""

import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

random.seed(42)
np.random.seed(42)

# ── Crop definitions ─────────────────────────────────────────────────────────
CROPS = {
    "tomato": {
        "stages": ["seedling", "vegetative", "flowering", "fruiting"],
        "count": 15,
    },
    "chilli": {
        "stages": ["seedling", "vegetative", "flowering", "fruiting"],
        "count": 15,
    },
    "corn": {
        "stages": ["seedling", "vegetative", "tasseling", "harvesting"],
        "count": 15,
    },
}


def noise(img, intensity=12):
    arr = np.array(img).astype(np.int16)
    arr += np.random.randint(-intensity, intensity, arr.shape, dtype=np.int16)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def jitter(color, amt=20):
    return tuple(max(0, min(255, c + random.randint(-amt, amt))) for c in color)


def leaf(draw, cx, cy, w, h, color):
    draw.ellipse([cx-w, cy-h, cx+w, cy+h], fill=jitter(color))


# ── TOMATO ───────────────────────────────────────────────────────────────────
def tomato_seedling(path):
    img = Image.new("RGB", (300, 300), jitter((42, 68, 28), 8))
    d = ImageDraw.Draw(img)
    sx = 150 + random.randint(-10, 10)
    d.rectangle([sx-3, 160, sx+3, 270], fill=(115, 172, 76))
    for _ in range(random.randint(2, 4)):
        leaf(d, sx+random.randint(-38,38), 160+random.randint(-20,30), random.randint(18,32), random.randint(10,18), (92,168,62))
    noise(img).filter(ImageFilter.GaussianBlur(.6)).save(path)

def tomato_vegetative(path):
    img = Image.new("RGB", (300, 300), jitter((22, 55, 18), 8))
    d = ImageDraw.Draw(img)
    sx = 150 + random.randint(-12, 12)
    d.rectangle([sx-5, 100, sx+5, 270], fill=(62, 130, 55))
    for _ in range(random.randint(9, 14)):
        leaf(d, sx+random.randint(-70,70), random.randint(100,230), random.randint(38,62), random.randint(22,38), (38,125,38))
    noise(img).filter(ImageFilter.GaussianBlur(.7)).save(path)

def tomato_flowering(path):
    img = Image.new("RGB", (300, 300), jitter((20, 52, 16), 8))
    d = ImageDraw.Draw(img)
    sx = 150 + random.randint(-12, 12)
    d.rectangle([sx-5, 80, sx+5, 270], fill=(58, 125, 52))
    for _ in range(random.randint(8, 12)):
        leaf(d, sx+random.randint(-65,65), random.randint(90,230), random.randint(35,55), random.randint(20,35), (36,118,36))
    for _ in range(random.randint(3, 7)):
        fx, fy, fr = sx+random.randint(-60,60), random.randint(50,220), random.randint(8,15)
        d.ellipse([fx-fr,fy-fr,fx+fr,fy+fr], fill=(215,205,45))
        d.ellipse([fx-fr//3,fy-fr//3,fx+fr//3,fy+fr//3], fill=(180,140,30))
    noise(img).filter(ImageFilter.GaussianBlur(.7)).save(path)

def tomato_fruiting(path):
    img = Image.new("RGB", (300, 300), jitter((18, 50, 14), 8))
    d = ImageDraw.Draw(img)
    sx = 150 + random.randint(-12, 12)
    d.rectangle([sx-5, 80, sx+5, 270], fill=(55, 120, 50))
    for _ in range(random.randint(7, 11)):
        leaf(d, sx+random.randint(-65,65), random.randint(90,230), random.randint(34,54), random.randint(20,34), (35,112,34))
    for _ in range(random.randint(3, 8)):
        fx, fy, fr = sx+random.randint(-70,70), random.randint(55,230), random.randint(12,22)
        rc = random.choice([(185,55,35),(210,80,20),(200,65,28),(170,50,30)])
        d.ellipse([fx-fr,fy-fr,fx+fr,fy+fr], fill=rc)
    noise(img).filter(ImageFilter.GaussianBlur(.7)).save(path)


# ── CHILLI ───────────────────────────────────────────────────────────────────
def chilli_seedling(path):
    img = Image.new("RGB", (300, 300), jitter((40, 65, 26), 8))
    d = ImageDraw.Draw(img)
    sx = 150 + random.randint(-10, 10)
    d.rectangle([sx-2, 175, sx+2, 270], fill=(120, 175, 80))
    for _ in range(random.randint(2, 3)):
        leaf(d, sx+random.randint(-28,28), 175+random.randint(-15,25), random.randint(14,26), random.randint(8,14), (100,175,68))
    noise(img).filter(ImageFilter.GaussianBlur(.5)).save(path)

def chilli_vegetative(path):
    img = Image.new("RGB", (300, 300), jitter((20, 52, 16), 8))
    d = ImageDraw.Draw(img)
    sx = 150 + random.randint(-12, 12)
    d.rectangle([sx-4, 110, sx+4, 270], fill=(58, 128, 52))
    for _ in range(random.randint(8, 13)):
        # chilli leaves are narrower/longer than tomato
        leaf(d, sx+random.randint(-55,55), random.randint(110,240), random.randint(20,40), random.randint(30,50), (35,120,35))
    noise(img).filter(ImageFilter.GaussianBlur(.7)).save(path)

def chilli_flowering(path):
    img = Image.new("RGB", (300, 300), jitter((18, 50, 14), 8))
    d = ImageDraw.Draw(img)
    sx = 150 + random.randint(-12, 12)
    d.rectangle([sx-4, 90, sx+4, 270], fill=(55, 124, 50))
    for _ in range(random.randint(7, 11)):
        leaf(d, sx+random.randint(-55,55), random.randint(100,240), random.randint(18,38), random.randint(28,48), (33,115,33))
    # Chilli flowers are small white/cream
    for _ in range(random.randint(3, 7)):
        fx, fy, fr = sx+random.randint(-50,50), random.randint(55,210), random.randint(6,11)
        d.ellipse([fx-fr,fy-fr,fx+fr,fy+fr], fill=(230,228,200))
        d.ellipse([fx-fr//3,fy-fr//3,fx+fr//3,fy+fr//3], fill=(220,210,160))
    noise(img).filter(ImageFilter.GaussianBlur(.7)).save(path)

def chilli_fruiting(path):
    img = Image.new("RGB", (300, 300), jitter((17, 48, 13), 8))
    d = ImageDraw.Draw(img)
    sx = 150 + random.randint(-12, 12)
    d.rectangle([sx-4, 85, sx+4, 270], fill=(52, 118, 48))
    for _ in range(random.randint(6, 10)):
        leaf(d, sx+random.randint(-55,55), random.randint(95,240), random.randint(17,36), random.randint(26,46), (32,110,32))
    # Chilli fruits are elongated
    for _ in range(random.randint(3, 8)):
        fx = sx + random.randint(-60, 60)
        fy = random.randint(60, 230)
        fw, fh = random.randint(5, 9), random.randint(18, 32)
        rc = random.choice([(200,40,30),(220,100,20),(190,30,25),(230,60,10)])
        d.ellipse([fx-fw, fy-fh, fx+fw, fy+fh], fill=rc)
    noise(img).filter(ImageFilter.GaussianBlur(.7)).save(path)


# ── CORN ─────────────────────────────────────────────────────────────────────
def corn_seedling(path):
    img = Image.new("RGB", (300, 300), jitter((38, 62, 24), 8))
    d = ImageDraw.Draw(img)
    sx = 150 + random.randint(-8, 8)
    d.rectangle([sx-3, 140, sx+3, 270], fill=(108, 168, 72))
    # corn seedling has strap-like leaves
    for i in range(random.randint(2, 3)):
        angle_x = random.choice([-1, 1]) * random.randint(20, 45)
        lx = sx + angle_x
        d.line([(sx, 200-i*25), (lx+angle_x, 200-i*25-30)], fill=(120,178,82), width=6)
    noise(img).filter(ImageFilter.GaussianBlur(.5)).save(path)

def corn_vegetative(path):
    img = Image.new("RGB", (300, 300), jitter((18, 48, 12), 8))
    d = ImageDraw.Draw(img)
    sx = 150 + random.randint(-10, 10)
    d.rectangle([sx-6, 60, sx+6, 275], fill=(55, 120, 48))
    # wide strap leaves
    for i in range(random.randint(5, 8)):
        side = random.choice([-1, 1])
        base_y = 80 + i * 28
        ex = sx + side * random.randint(55, 90)
        ey = base_y + random.randint(15, 30)
        d.line([(sx, base_y), (ex, ey)], fill=(42,118,42), width=random.randint(7,12))
    noise(img).filter(ImageFilter.GaussianBlur(.8)).save(path)

def corn_tasseling(path):
    # Tasseling = corn has visible tassel (golden/amber plume) at top
    img = Image.new("RGB", (300, 300), jitter((16, 46, 10), 8))
    d = ImageDraw.Draw(img)
    sx = 150 + random.randint(-10, 10)
    d.rectangle([sx-6, 90, sx+6, 275], fill=(52, 118, 45))
    for i in range(random.randint(4, 6)):
        side = random.choice([-1, 1])
        base_y = 115 + i * 28
        ex = sx + side * random.randint(55, 85)
        ey = base_y + random.randint(15, 28)
        d.line([(sx, base_y), (ex, ey)], fill=(40,112,40), width=random.randint(7,11))
    # Prominent tassel — thick golden/amber plume at top center
    tassel_color = jitter((195, 158, 42), 15)
    d.rectangle([sx-8, 30, sx+8, 90], fill=tassel_color)
    for _ in range(random.randint(8, 14)):
        tx = sx + random.randint(-28, 28)
        ty = random.randint(15, 60)
        d.line([(sx+random.randint(-5,5), 55), (tx, ty)],
               fill=jitter((185,148,38), 20), width=random.randint(2, 4))
    # Extra tassel spread
    for _ in range(random.randint(4, 7)):
        tx = sx + random.randint(-35, 35)
        d.ellipse([tx-4, random.randint(18,50), tx+4, random.randint(55,80)],
                  fill=jitter((200,162,45), 18))
    noise(img).filter(ImageFilter.GaussianBlur(.6)).save(path)

def corn_harvesting(path):
    # Harvesting = golden yellow cobs visible
    img = Image.new("RGB", (300, 300), jitter((15, 44, 10), 8))
    d = ImageDraw.Draw(img)
    sx = 150 + random.randint(-10, 10)
    d.rectangle([sx-6, 65, sx+6, 275], fill=(50, 115, 44))
    for i in range(random.randint(4, 6)):
        side = random.choice([-1, 1])
        base_y = 95 + i * 30
        ex = sx + side * random.randint(50, 80)
        ey = base_y + random.randint(15, 28)
        d.line([(sx, base_y), (ex, ey)], fill=(38,108,38), width=random.randint(6,10))
    # Corn cobs (yellow/golden elongated)
    for _ in range(random.randint(1, 3)):
        cx2 = sx + random.randint(-55, 55)
        cy2 = random.randint(100, 230)
        cw, ch = random.randint(12, 18), random.randint(35, 55)
        cc = random.choice([(210,175,30),(225,185,40),(200,160,25),(215,180,35)])
        d.ellipse([cx2-cw, cy2-ch, cx2+cw, cy2+ch], fill=cc)
        # kernel rows hint
        for row in range(3):
            d.ellipse([cx2-cw+3+row*4, cy2-4, cx2-cw+8+row*4, cy2+4], fill=jitter((230,200,50),10))
    noise(img).filter(ImageFilter.GaussianBlur(.7)).save(path)


# ── MAIN ─────────────────────────────────────────────────────────────────────
GENERATORS = {
    "tomato": {
        "seedling":   tomato_seedling,
        "vegetative": tomato_vegetative,
        "flowering":  tomato_flowering,
        "fruiting":   tomato_fruiting,
    },
    "chilli": {
        "seedling":   chilli_seedling,
        "vegetative": chilli_vegetative,
        "flowering":  chilli_flowering,
        "fruiting":   chilli_fruiting,
    },
    "corn": {
        "seedling":   corn_seedling,
        "vegetative": corn_vegetative,
        "tasseling":  corn_tasseling,
        "harvesting": corn_harvesting,
    },
}

def generate_all():
    total = 0
    for crop, info in CROPS.items():
        for stage in info["stages"]:
            folder = os.path.join("images", crop, stage)
            os.makedirs(folder, exist_ok=True)
            gen_fn = GENERATORS[crop][stage]
            for i in range(info["count"]):
                path = os.path.join(folder, f"{crop}_{stage}_{i+1:03d}.jpg")
                gen_fn(path)
                total += 1
        print(f"  ✅ {crop.capitalize()}: {len(info['stages'])} stages × {info['count']} images")
    print(f"\n  Total: {total} images generated across 3 crops")

if __name__ == "__main__":
    print("\n🌱 Generating multi-crop dataset...\n")
    generate_all()
    print("\n✅ Dataset ready!\n")
