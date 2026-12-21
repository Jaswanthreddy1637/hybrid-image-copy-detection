"""
Advanced Attack Dataset Generator for Robust Image Copy Detection
Benchmark suite for undergraduate Honors research.
Generates 18 advanced attacks on UCID images.
"""

import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from concurrent.futures import ProcessPoolExecutor
import time

def apply_sepia(img_bgr):
    # Standard Sepia transform matrix
    kernel = np.array([[0.272, 0.534, 0.131],
                       [0.349, 0.686, 0.168],
                       [0.393, 0.769, 0.189]])
    sepia = cv2.transform(img_bgr, kernel)
    return np.clip(sepia, 0, 255).astype(np.uint8)

def apply_text_overlay(img_bgr, text="COPYRIGHT PROTECTED"):
    h, w = img_bgr.shape[:2]
    pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    # Estimate font size and draw
    x = int(w * 0.1)
    y = int(h * 0.45)
    # Draw shadow / border then yellow text
    draw.text((x+2, y+2), text, fill=(0, 0, 0))
    draw.text((x, y), text, fill=(255, 255, 0))
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def apply_banner_overlay(img_bgr, text="CONFIDENTIAL NOTICE"):
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()
    banner_h = int(h * 0.18)
    cv2.rectangle(out, (0, h - banner_h), (w, h), (30, 30, 30), -1)
    pil_img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    draw.text((int(w * 0.1), int(h - banner_h * 0.7)), text, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def apply_motion_blur(img_bgr, kernel_size=15):
    kernel = np.zeros((kernel_size, kernel_size))
    kernel[int((kernel_size - 1) / 2), :] = np.ones(kernel_size)
    kernel /= kernel_size
    return cv2.filter2D(img_bgr, -1, kernel)

def apply_perspective_warp(img_bgr):
    h, w = img_bgr.shape[:2]
    src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    offset = int(w * 0.15)
    dst = np.float32([[offset, int(h * 0.1)], [w - offset, 0], [0, h - int(h * 0.1)], [w, h]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img_bgr, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

def apply_shear(img_bgr):
    h, w = img_bgr.shape[:2]
    shear_factor = 0.2
    matrix = np.float32([[1, shear_factor, 0], [0, 1, 0]])
    return cv2.warpAffine(img_bgr, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

def generate_attacks_for_image(args):
    img_id, in_path, out_dir = args
    img = cv2.imread(in_path)
    if img is None:
        return 0
    h, w = img.shape[:2]

    # Save original with standardized naming
    cv2.imwrite(os.path.join(out_dir, f"{img_id}_original.tif"), img)

    attacks = {}

    # 1-2. Flips (Mirroring)
    attacks['HF'] = cv2.flip(img, 1)
    attacks['VF'] = cv2.flip(img, 0)

    # 3-6. Rotations (15, 30, 45, 90 deg)
    for angle in [15, 30, 45]:
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        attacks[f'ROT{angle}'] = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    attacks['ROT90'] = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

    # 7-9. Cropping & Scaling (20%, 35%, 50% area removal)
    # 20% area removal -> sqrt(0.8) ~ 0.894 scale
    ch20, cw20 = int(h * 0.894), int(w * 0.894)
    attacks['CROP20'] = cv2.resize(img[:ch20, :cw20], (w, h), interpolation=cv2.INTER_LINEAR)

    # 35% area removal -> sqrt(0.65) ~ 0.806 scale
    ch35, cw35 = int(h * 0.806), int(w * 0.806)
    attacks['CROP35'] = cv2.resize(img[(h-ch35)//2:(h+ch35)//2, (w-cw35)//2:(w+cw35)//2], (w, h), interpolation=cv2.INTER_LINEAR)

    # 50% area removal -> sqrt(0.50) ~ 0.707 scale
    ch50, cw50 = int(h * 0.707), int(w * 0.707)
    attacks['CROP50'] = cv2.resize(img[h-ch50:, w-cw50:], (w, h), interpolation=cv2.INTER_LINEAR)

    # 10-11. Watermark & Text Overlay
    attacks['TEXT'] = apply_text_overlay(img, "HONORS RESEARCH COPY")
    attacks['BANNER'] = apply_banner_overlay(img, "VERIFIED COPYRIGHTED CONTENT")

    # 12-13. Mosaic (Pixelation)
    for b_size in [5, 15]:
        sm = cv2.resize(img, (max(1, w // b_size), max(1, h // b_size)), interpolation=cv2.INTER_LINEAR)
        attacks[f'MOS{b_size}'] = cv2.resize(sm, (w, h), interpolation=cv2.INTER_NEAREST)

    # 14-15. Perspective & Shearing
    attacks['PERSPECTIVE'] = apply_perspective_warp(img)
    attacks['SHEAR'] = apply_shear(img)

    # 16-17. Color Adjustments
    # Color Jitter (Hue + Saturation in HSV)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + 15) % 180
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.35, 0, 255)
    attacks['COLOR'] = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    attacks['SEPIA'] = apply_sepia(img)

    # 18. Motion Blur
    attacks['MBLUR'] = apply_motion_blur(img, kernel_size=15)

    # Write all attacked variations
    for atk_name, atk_img in attacks.items():
        out_name = f"{img_id}_{atk_name}_1.tif"
        cv2.imwrite(os.path.join(out_dir, out_name), atk_img)

    return len(attacks) + 1

if __name__ == '__main__':
    orig_dir = r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_original"
    out_dir = r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_advanced_manipulated"
    os.makedirs(out_dir, exist_ok=True)

    files = [f for f in os.listdir(orig_dir) if f.endswith('.tif')]
    # Sort numerically by ID
    files.sort(key=lambda x: int(os.path.splitext(x)[0]))
    print(f"Found {len(files)} original images in {orig_dir}")
    print(f"Destination: {out_dir}")

    tasks = []
    for f in files:
        img_id = os.path.splitext(f)[0]
        in_path = os.path.join(orig_dir, f)
        tasks.append((img_id, in_path, out_dir))

    start_time = time.time()
    total_generated = 0
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        for count in executor.map(generate_attacks_for_image, tasks):
            total_generated += count

    elapsed = time.time() - start_time
    print(f"Successfully generated {total_generated} images in {elapsed:.2f} seconds!")
