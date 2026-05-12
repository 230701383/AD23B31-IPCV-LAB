"""
Realistic Dataset Generator for Greenhouse Crop Classification
===============================================================
Generates 300 images per class (3600 total) using techniques that simulate
real photo conditions:
  - Varied backgrounds (soil, grass, greenhouse, outdoor)
  - Realistic lighting (shadows, highlights, overexposure)
  - Camera effects (blur, noise, brightness variation)
  - Random zoom, rotation, perspective shifts
  - Color jitter to simulate different lighting temperatures

Why this works on real images:
  The ML model (HOG + LBP + color histograms + SVM) learns structural
  features (shapes, textures, color patterns) that are present in both
  synthetic and real photos, unlike hand-coded HSV thresholds.
"""

import os
import random
import math
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import warnings
warnings.filterwarnings('ignore')

random.seed(42)
np.random.seed(42)

IMAGES_DIR = "images"
COUNT_PER_CLASS = 300   # 300 images per stage per crop = 3600 total

CROPS = {
    "tomato": ["seedling", "vegetative", "flowering", "fruiting"],
    "chilli": ["seedling", "vegetative", "flowering", "fruiting"],
    "corn":   ["seedling", "vegetative", "tasseling", "harvesting"],
}

# ── Augmentation helpers ──────────────────────────────────────────────────────

def jitter(c, amt=25):
    return tuple(max(0, min(255, int(x) + random.randint(-amt, amt))) for x in c)

def noise_img(img, sigma=15):
    arr = np.array(img, dtype=np.int16)
    arr += np.random.randint(-sigma, sigma, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

def augment_pil(img):
    """Apply random realistic augmentations to a PIL image."""
    # Random brightness
    factor = random.uniform(0.55, 1.55)
    img = ImageEnhance.Brightness(img).enhance(factor)
    # Random contrast
    factor = random.uniform(0.7, 1.4)
    img = ImageEnhance.Contrast(img).enhance(factor)
    # Random saturation
    factor = random.uniform(0.6, 1.5)
    img = ImageEnhance.Color(img).enhance(factor)
    # Random blur (camera focus simulation)
    if random.random() < 0.35:
        r = random.uniform(0.3, 1.8)
        img = img.filter(ImageFilter.GaussianBlur(r))
    # Random flip
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    # Noise
    img = noise_img(img, sigma=random.randint(5, 20))
    return img

def augment_cv2(img):
    """Additional OpenCV-based augmentations."""
    # Random rotation ±25°
    if random.random() < 0.6:
        angle = random.uniform(-25, 25)
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    # Random crop/zoom
    if random.random() < 0.5:
        h, w = img.shape[:2]
        margin = random.randint(10, 45)
        img = img[margin:h-margin, margin:w-margin]
        img = cv2.resize(img, (300, 300))
    # Random color temperature shift (warm/cool)
    if random.random() < 0.4:
        shift = random.randint(-20, 20)
        img = img.astype(np.int16)
        img[:,:,0] = np.clip(img[:,:,0] - shift, 0, 255)  # B channel
        img[:,:,2] = np.clip(img[:,:,2] + shift, 0, 255)  # R channel
        img = img.astype(np.uint8)
    return img

def make_background(size=300):
    """Generate a varied realistic background."""
    bg_type = random.choice(['soil', 'grass', 'greenhouse', 'mixed', 'dark_soil', 'gravel'])
    img = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(img)

    if bg_type == 'soil':
        base = jitter((80, 55, 35), 20)
        img.paste(base, [0, 0, size, size])
        # Add soil texture
        for _ in range(200):
            x, y = random.randint(0, size), random.randint(0, size)
            r = random.randint(2, 8)
            draw.ellipse([x-r, y-r, x+r, y+r], fill=jitter((75, 50, 30), 15))
    elif bg_type == 'grass':
        base = jitter((45, 90, 30), 15)
        img.paste(base, [0, 0, size, size])
        for _ in range(300):
            x = random.randint(0, size)
            y = random.randint(0, size)
            draw.line([(x, y), (x + random.randint(-5,5), y - random.randint(10,25))],
                      fill=jitter((35, 110, 25), 20), width=1)
    elif bg_type == 'greenhouse':
        base = jitter((60, 75, 40), 15)
        img.paste(base, [0, 0, size, size])
        # Greenhouse rows
        for i in range(0, size, 30):
            draw.rectangle([i, 0, i+5, size], fill=jitter((90, 80, 50), 10))
    elif bg_type == 'dark_soil':
        base = jitter((40, 30, 20), 15)
        img.paste(base, [0, 0, size, size])
    elif bg_type == 'gravel':
        base = jitter((110, 100, 85), 20)
        img.paste(base, [0, 0, size, size])
        for _ in range(150):
            x, y = random.randint(0, size), random.randint(0, size)
            r = random.randint(3, 10)
            draw.ellipse([x-r, y-r, x+r, y+r], fill=jitter((120, 110, 95), 20))
    else:  # mixed
        # Gradient background
        for y in range(size):
            c = jitter((50 + y//5, 60 + y//6, 30 + y//8), 10)
            draw.line([(0, y), (size, y)], fill=c)

    return noise_img(img, sigma=8)

def leaf_color(base_green, age='young'):
    """Return a realistic leaf color with variation."""
    if age == 'young':
        # Young leaves: lighter, more yellow-green
        base = (base_green[0] + random.randint(-10, 20),
                base_green[1] + random.randint(-5, 15),
                base_green[2] + random.randint(-15, 10))
    elif age == 'old':
        # Mature leaves: darker, more saturated
        base = (base_green[0] - random.randint(0, 25),
                base_green[1] - random.randint(0, 15),
                base_green[2] - random.randint(5, 20))
    else:
        base = base_green
    return jitter(base, 18)

def draw_leaf(draw, cx, cy, w, h, angle_deg, age='mature', leaf_type='ellipse'):
    """Draw a realistic leaf with midrib and color variation."""
    color = leaf_color((55, 140, 45), age)
    if leaf_type == 'ellipse':
        # Rotate ellipse
        angle_rad = math.radians(angle_deg)
        points = []
        for t in np.linspace(0, 2*math.pi, 20):
            px = cx + w * math.cos(t) * math.cos(angle_rad) - h * math.sin(t) * math.sin(angle_rad)
            py = cy + w * math.cos(t) * math.sin(angle_rad) + h * math.sin(t) * math.cos(angle_rad)
            points.append((px, py))
        draw.polygon(points, fill=color)
        # Midrib
        ex = cx + w * math.cos(angle_rad)
        ey = cy + w * math.sin(angle_rad)
        mid_c = tuple(max(0, c - 30) for c in color)
        draw.line([(cx, cy), (ex, ey)], fill=mid_c, width=max(1, w//10))
    else:
        # Narrow strap leaf (corn)
        angle_rad = math.radians(angle_deg)
        ex = cx + w * math.cos(angle_rad)
        ey = cy + w * math.sin(angle_rad)
        draw.line([(cx, cy), (ex, ey)], fill=color, width=max(3, h))


# ── TOMATO generators ─────────────────────────────────────────────────────────

def tomato_seedling(path):
    bg = make_background()
    img = bg.copy()
    draw = ImageDraw.Draw(img)
    cx = 150 + random.randint(-20, 20)
    stem_top = 130 + random.randint(-20, 20)
    # Thin stem
    stem_color = jitter((80, 150, 55), 20)
    draw.rectangle([cx-2, stem_top, cx+2, 270], fill=stem_color)
    # 2-4 small simple leaves
    n_leaves = random.randint(2, 4)
    for i in range(n_leaves):
        ly = stem_top + i * random.randint(20, 35)
        lx = cx + random.randint(-35, 35)
        w = random.randint(15, 30)
        h = random.randint(10, 18)
        angle = random.randint(-50, 50)
        draw_leaf(draw, lx, ly, w, h, angle, age='young')
    img = augment_pil(img)
    arr = augment_cv2(np.array(img))
    cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

def tomato_vegetative(path):
    bg = make_background()
    img = bg.copy()
    draw = ImageDraw.Draw(img)
    cx = 150 + random.randint(-15, 15)
    stem_top = 40 + random.randint(-15, 15)
    stem_color = jitter((55, 120, 45), 15)
    draw.rectangle([cx-5, stem_top, cx+5, 290], fill=stem_color)
    # 8-14 large compound-style leaves
    n_leaves = random.randint(8, 14)
    for i in range(n_leaves):
        ly = stem_top + i * random.randint(18, 28)
        lx = cx + random.randint(-80, 80)
        w = random.randint(38, 68)
        h = random.randint(22, 38)
        angle = random.randint(-65, 65)
        age = 'old' if i > 3 else 'mature'
        draw_leaf(draw, lx, ly, w, h, angle, age=age)
    img = augment_pil(img)
    arr = augment_cv2(np.array(img))
    cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

def tomato_flowering(path):
    bg = make_background()
    img = bg.copy()
    draw = ImageDraw.Draw(img)
    cx = 150 + random.randint(-15, 15)
    stem_top = 35 + random.randint(-10, 10)
    stem_color = jitter((52, 115, 42), 15)
    draw.rectangle([cx-5, stem_top, cx+5, 290], fill=stem_color)
    n_leaves = random.randint(7, 11)
    for i in range(n_leaves):
        ly = stem_top + i * random.randint(20, 30)
        lx = cx + random.randint(-75, 75)
        w = random.randint(35, 62)
        h = random.randint(20, 35)
        draw_leaf(draw, lx, ly, w, h, random.randint(-65, 65), age='old')
    # Yellow flowers (tomato)
    n_flowers = random.randint(3, 8)
    for _ in range(n_flowers):
        fx = cx + random.randint(-65, 65)
        fy = random.randint(40, 250)
        fr = random.randint(8, 14)
        fc = jitter((215, 205, 40), 20)  # yellow
        draw.ellipse([fx-fr, fy-fr, fx+fr, fy+fr], fill=fc)
        # Stamen center
        draw.ellipse([fx-fr//3, fy-fr//3, fx+fr//3, fy+fr//3], fill=jitter((180, 140, 25), 15))
        # Petals hint
        for p in range(5):
            ang = p * 72
            px = fx + int(fr * 0.8 * math.cos(math.radians(ang)))
            py = fy + int(fr * 0.8 * math.sin(math.radians(ang)))
            draw.ellipse([px-3, py-3, px+3, py+3], fill=jitter((220, 210, 50), 15))
    img = augment_pil(img)
    arr = augment_cv2(np.array(img))
    cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

def tomato_fruiting(path):
    bg = make_background()
    img = bg.copy()
    draw = ImageDraw.Draw(img)
    cx = 150 + random.randint(-15, 15)
    stem_top = 32 + random.randint(-10, 10)
    stem_color = jitter((50, 112, 40), 15)
    draw.rectangle([cx-5, stem_top, cx+5, 290], fill=stem_color)
    n_leaves = random.randint(6, 10)
    for i in range(n_leaves):
        ly = stem_top + i * random.randint(22, 32)
        lx = cx + random.randint(-75, 75)
        w = random.randint(34, 60)
        h = random.randint(18, 34)
        draw_leaf(draw, lx, ly, w, h, random.randint(-65, 65), age='old')
    # Red/orange tomato fruits
    n_fruits = random.randint(3, 8)
    for _ in range(n_fruits):
        fx = cx + random.randint(-70, 70)
        fy = random.randint(40, 260)
        fr = random.randint(12, 22)
        # Mix of red, orange-red, dark red
        rc = random.choice([
            jitter((190, 50, 30), 20),
            jitter((215, 75, 20), 20),
            jitter((175, 40, 35), 20),
            jitter((205, 60, 25), 15),
        ])
        draw.ellipse([fx-fr, fy-fr, fx+fr, fy+fr], fill=rc)
        # Highlight
        draw.ellipse([fx-fr//3, fy-fr//2, fx, fy-fr//4],
                     fill=tuple(min(255, c+60) for c in rc))
        # Stem tip
        draw.line([(fx, fy-fr), (fx+random.randint(-3,3), fy-fr-6)],
                  fill=jitter((40, 100, 35), 10), width=2)
    img = augment_pil(img)
    arr = augment_cv2(np.array(img))
    cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


# ── CHILLI generators ─────────────────────────────────────────────────────────

def chilli_seedling(path):
    bg = make_background()
    img = bg.copy()
    draw = ImageDraw.Draw(img)
    cx = 150 + random.randint(-18, 18)
    stem_top = 145 + random.randint(-20, 20)
    draw.rectangle([cx-2, stem_top, cx+2, 275], fill=jitter((88, 162, 62), 18))
    n_leaves = random.randint(2, 3)
    for i in range(n_leaves):
        ly = stem_top + i * random.randint(22, 32)
        lx = cx + random.randint(-25, 25)
        # Chilli leaves: narrow/elongated
        w = random.randint(10, 22)
        h = random.randint(16, 28)
        draw_leaf(draw, lx, ly, w, h, random.randint(-35, 35), age='young')
    img = augment_pil(img)
    arr = augment_cv2(np.array(img))
    cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

def chilli_vegetative(path):
    bg = make_background()
    img = bg.copy()
    draw = ImageDraw.Draw(img)
    cx = 150 + random.randint(-15, 15)
    stem_top = 38 + random.randint(-15, 15)
    draw.rectangle([cx-4, stem_top, cx+4, 290], fill=jitter((52, 122, 45), 15))
    n_leaves = random.randint(9, 14)
    for i in range(n_leaves):
        ly = stem_top + i * random.randint(16, 26)
        lx = cx + random.randint(-60, 60)
        # Chilli: narrow tall leaves
        w = random.randint(16, 36)
        h = random.randint(28, 52)
        draw_leaf(draw, lx, ly, w, h, random.randint(-50, 50), age='old')
    img = augment_pil(img)
    arr = augment_cv2(np.array(img))
    cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

def chilli_flowering(path):
    bg = make_background()
    img = bg.copy()
    draw = ImageDraw.Draw(img)
    cx = 150 + random.randint(-15, 15)
    stem_top = 35 + random.randint(-12, 12)
    draw.rectangle([cx-4, stem_top, cx+4, 290], fill=jitter((50, 118, 43), 15))
    n_leaves = random.randint(7, 12)
    for i in range(n_leaves):
        ly = stem_top + i * random.randint(18, 28)
        lx = cx + random.randint(-58, 58)
        w = random.randint(14, 34)
        h = random.randint(26, 50)
        draw_leaf(draw, lx, ly, w, h, random.randint(-50, 50), age='old')
    # White/cream small flowers (chilli-specific)
    n_flowers = random.randint(3, 7)
    for _ in range(n_flowers):
        fx = cx + random.randint(-55, 55)
        fy = random.randint(40, 240)
        fr = random.randint(5, 10)
        fc = jitter((235, 230, 210), 15)  # white/cream
        draw.ellipse([fx-fr, fy-fr, fx+fr, fy+fr], fill=fc)
        draw.ellipse([fx-fr//3, fy-fr//3, fx+fr//3, fy+fr//3],
                     fill=jitter((220, 210, 170), 15))
        # 5 petals
        for p in range(5):
            ang = p * 72
            px = fx + int(fr * 0.85 * math.cos(math.radians(ang)))
            py = fy + int(fr * 0.85 * math.sin(math.radians(ang)))
            draw.ellipse([px-3, py-3, px+3, py+3], fill=jitter((240, 235, 215), 12))
    img = augment_pil(img)
    arr = augment_cv2(np.array(img))
    cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

def chilli_fruiting(path):
    bg = make_background()
    img = bg.copy()
    draw = ImageDraw.Draw(img)
    cx = 150 + random.randint(-15, 15)
    stem_top = 33 + random.randint(-12, 12)
    draw.rectangle([cx-4, stem_top, cx+4, 290], fill=jitter((48, 115, 42), 15))
    n_leaves = random.randint(6, 10)
    for i in range(n_leaves):
        ly = stem_top + i * random.randint(20, 30)
        lx = cx + random.randint(-58, 58)
        w = random.randint(13, 32)
        h = random.randint(24, 48)
        draw_leaf(draw, lx, ly, w, h, random.randint(-50, 50), age='old')
    # Elongated red/orange chilli fruits
    n_fruits = random.randint(3, 8)
    for _ in range(n_fruits):
        fx = cx + random.randint(-62, 62)
        fy = random.randint(38, 255)
        # Elongated ellipse
        fw = random.randint(5, 9)
        fh = random.randint(18, 35)
        angle = random.randint(-30, 30)
        rc = random.choice([
            jitter((205, 40, 28), 20),
            jitter((220, 95, 18), 20),
            jitter((198, 28, 22), 20),
            jitter((215, 70, 15), 15),
        ])
        # Draw rotated elongated fruit
        pts = []
        for t in np.linspace(0, 2*math.pi, 16):
            ar = math.radians(angle)
            px = fx + fw * math.cos(t) * math.cos(ar) - fh * math.sin(t) * math.sin(ar)
            py = fy + fw * math.cos(t) * math.sin(ar) + fh * math.sin(t) * math.cos(ar)
            pts.append((px, py))
        draw.polygon(pts, fill=rc)
        # Tip
        draw.line([(fx, fy - fh), (fx, fy - fh - 6)],
                  fill=jitter((38, 95, 32), 10), width=2)
    img = augment_pil(img)
    arr = augment_cv2(np.array(img))
    cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


# ── CORN generators ───────────────────────────────────────────────────────────

def corn_seedling(path):
    bg = make_background()
    img = bg.copy()
    draw = ImageDraw.Draw(img)
    cx = 150 + random.randint(-15, 15)
    stem_top = 150 + random.randint(-20, 20)
    draw.rectangle([cx-3, stem_top, cx+3, 285], fill=jitter((95, 165, 68), 18))
    # Strap-like leaves (corn-specific: narrow, long, curved)
    n_leaves = random.randint(2, 4)
    for i in range(n_leaves):
        side = 1 if i % 2 == 0 else -1
        base_y = stem_top + i * random.randint(22, 38)
        end_x = cx + side * random.randint(45, 80)
        end_y = base_y - random.randint(15, 35)
        color = jitter((100, 175, 75), 20)
        draw.line([(cx, base_y), (end_x, end_y)], fill=color, width=random.randint(5, 9))
        # Leaf curve - midpoint
        mid_x = (cx + end_x) // 2 + side * random.randint(5, 20)
        mid_y = (base_y + end_y) // 2
        draw.line([(cx, base_y), (mid_x, mid_y)], fill=color, width=random.randint(4, 8))
        draw.line([(mid_x, mid_y), (end_x, end_y)], fill=color, width=random.randint(3, 7))
    img = augment_pil(img)
    arr = augment_cv2(np.array(img))
    cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

def corn_vegetative(path):
    bg = make_background()
    img = bg.copy()
    draw = ImageDraw.Draw(img)
    cx = 150 + random.randint(-12, 12)
    stem_top = 20 + random.randint(-10, 10)
    draw.rectangle([cx-7, stem_top, cx+7, 295], fill=jitter((48, 118, 42), 15))
    # Tall wide strap leaves
    n_leaves = random.randint(5, 9)
    for i in range(n_leaves):
        side = 1 if i % 2 == 0 else -1
        base_y = stem_top + 30 + i * random.randint(30, 42)
        leaf_len = random.randint(80, 130)
        end_x = cx + side * leaf_len
        end_y = base_y + random.randint(20, 45)
        color = jitter((38, 118, 38), 18)
        width = random.randint(8, 15)
        # Draw wide strap leaf
        draw.line([(cx, base_y), (end_x, end_y)], fill=color, width=width)
        # Parallel lines for leaf width
        for offset in range(-width//2, width//2, 3):
            draw.line([(cx, base_y+offset), (end_x, end_y+offset)],
                      fill=jitter(color, 10), width=1)
    img = augment_pil(img)
    arr = augment_cv2(np.array(img))
    cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

def corn_tasseling(path):
    bg = make_background()
    img = bg.copy()
    draw = ImageDraw.Draw(img)
    cx = 150 + random.randint(-12, 12)
    stem_top = 60 + random.randint(-10, 10)
    draw.rectangle([cx-7, stem_top, cx+7, 295], fill=jitter((45, 112, 40), 15))
    n_leaves = random.randint(4, 7)
    for i in range(n_leaves):
        side = 1 if i % 2 == 0 else -1
        base_y = stem_top + 30 + i * random.randint(28, 40)
        end_x = cx + side * random.randint(75, 120)
        end_y = base_y + random.randint(18, 40)
        color = jitter((36, 112, 36), 18)
        draw.line([(cx, base_y), (end_x, end_y)], fill=color, width=random.randint(8, 14))
    # TASSEL — golden/amber branching plume at top
    tassel_base_y = stem_top - 10
    tassel_color = jitter((185, 148, 38), 20)
    # Main tassel stem
    draw.rectangle([cx-8, tassel_base_y-50, cx+8, tassel_base_y+10], fill=tassel_color)
    # Branching filaments
    for _ in range(random.randint(12, 20)):
        tx = cx + random.randint(-42, 42)
        ty = random.randint(tassel_base_y-60, tassel_base_y-10)
        draw.line([(cx + random.randint(-6, 6), tassel_base_y-20), (tx, ty)],
                  fill=jitter((178, 140, 32), 22), width=random.randint(2, 4))
    # Tassel tip clusters
    for _ in range(random.randint(5, 10)):
        tx = cx + random.randint(-38, 38)
        ty = random.randint(tassel_base_y-70, tassel_base_y-40)
        tr = random.randint(4, 9)
        draw.ellipse([tx-tr, ty-tr, tx+tr, ty+tr], fill=jitter((192, 155, 40), 20))
    img = augment_pil(img)
    arr = augment_cv2(np.array(img))
    cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

def corn_harvesting(path):
    bg = make_background()
    img = bg.copy()
    draw = ImageDraw.Draw(img)
    cx = 150 + random.randint(-12, 12)
    stem_top = 35 + random.randint(-10, 10)
    draw.rectangle([cx-7, stem_top, cx+7, 295], fill=jitter((42, 108, 38), 15))
    n_leaves = random.randint(4, 7)
    for i in range(n_leaves):
        side = 1 if i % 2 == 0 else -1
        base_y = stem_top + 25 + i * random.randint(30, 42)
        end_x = cx + side * random.randint(68, 115)
        end_y = base_y + random.randint(16, 38)
        color = jitter((34, 106, 34), 18)
        draw.line([(cx, base_y), (end_x, end_y)], fill=color, width=random.randint(7, 13))
    # CORN COBS — golden yellow elongated with kernel rows
    n_cobs = random.randint(1, 3)
    for _ in range(n_cobs):
        cobx = cx + random.randint(-65, 65)
        coby = random.randint(85, 255)
        cw = random.randint(13, 20)
        ch = random.randint(38, 62)
        cob_angle = random.randint(-25, 25)
        # Cob body
        cc = random.choice([
            jitter((210, 175, 28), 20),
            jitter((225, 185, 38), 20),
            jitter((200, 160, 22), 20),
        ])
        pts = []
        for t in np.linspace(0, 2*math.pi, 20):
            ar = math.radians(cob_angle)
            px = cobx + cw * math.cos(t) * math.cos(ar) - ch * math.sin(t) * math.sin(ar)
            py = coby + cw * math.cos(t) * math.sin(ar) + ch * math.sin(t) * math.cos(ar)
            pts.append((px, py))
        draw.polygon(pts, fill=cc)
        # Kernel rows
        for row in range(5):
            kx = cobx - 8 + row * 5
            for col in range(4):
                ky = coby - 15 + col * 9
                draw.ellipse([kx-3, ky-4, kx+3, ky+4],
                             fill=jitter((228, 195, 48), 18))
        # Husk hints
        husk_color = jitter((48, 115, 42), 15)
        draw.line([(cobx-cw, coby+ch//2), (cobx-cw-8, coby+ch//2+15)],
                  fill=husk_color, width=4)
        draw.line([(cobx+cw, coby+ch//2), (cobx+cw+8, coby+ch//2+12)],
                  fill=husk_color, width=4)
    img = augment_pil(img)
    arr = augment_cv2(np.array(img))
    cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


# ── Generator registry ────────────────────────────────────────────────────────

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
    for crop, stages in CROPS.items():
        for stage in stages:
            folder = os.path.join(IMAGES_DIR, crop, stage)
            os.makedirs(folder, exist_ok=True)
            gen_fn = GENERATORS[crop][stage]
            existing = len([f for f in os.listdir(folder) if f.endswith('.jpg')])
            for i in range(COUNT_PER_CLASS):
                path = os.path.join(folder, f"{crop}_{stage}_{i+1:04d}.jpg")
                if not os.path.exists(path):
                    random.seed(i * 100 + hash(f"{crop}_{stage}") % 10000)
                    np.random.seed(i * 100 + hash(f"{crop}_{stage}") % 10000)
                    gen_fn(path)
                total += 1
            print(f"  ✅ {crop}/{stage}: {COUNT_PER_CLASS} images")
    print(f"\n  Total: {total} image slots across 3 crops")


if __name__ == "__main__":
    print(f"\n🌱 Generating realistic dataset ({COUNT_PER_CLASS} images/class)...\n")
    generate_all()
    print("\n✅ Dataset ready!\n")
