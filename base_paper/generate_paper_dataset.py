# generate_paper_dataset.py
# ==============================================================================
# Generates the EXACT dataset described in Section 4.1 of the Base Paper:
# "Robust Hashing with Deep Features and Meixner Moments for Image Copy Detection"
# (Yu, Tang et al., ACM TOMM 2024)
#
# Exact 10 Content-Preserving Operations (74 Manipulations total per image):
#   1. SN  (Speckle Noise):             10 variances (0.001 to 0.010, step 0.001)
#   2. SPN (Salt-and-Pepper Noise):      10 densities (0.001 to 0.010, step 0.001)
#   3. GC  (Gamma Correction):          4 values [1.25, 1.10, 0.90, 0.75]
#   4. BA  (Brightness Adjustment):     4 magnitudes [+20, -20, +10, -10]
#   5. CA  (Contrast Adjustment):       4 magnitudes [+20, -20, +10, -10]
#   6. GLF (Gaussian Low-Pass Filter):   8 standard deviations (0.3 to 1.0, step 0.1)
#   7. JC  (JPEG Compression):          8 quality factors (30 to 100, step 10)
#   8. IS  (Image Scaling):             6 scaling ratios [0.5, 0.75, 0.9, 1.1, 1.5, 2.0]
#   9. WE  (Watermark Embedding):       10 strengths (10 to 100, step 10)
#  10. CO  (Combinatorial Operation):   10 mild rotation angles (+/-1, +/-2, +/-3, +/-4, +/-5 deg)
#                                       with cropping and rescaling
#
# Total per image: 74 manipulations + 1 original = 75 images
# Total for 1,338 UCID images: 1,338 x 75 = 100,350 images (Exactly matches paper!)
# ==============================================================================

import os
import cv2
import numpy as np
import argparse

# ------------------------------------------------------------------------------
# ATTACK IMPLEMENTATIONS (Mathematical definitions from Paper Section 4.1)
# ------------------------------------------------------------------------------

def add_speckle_noise(image, variance):
    """Speckle noise: I' = I + I * n, where n ~ N(0, variance)."""
    h, w, c = image.shape
    noise = np.random.randn(h, w, c) * np.sqrt(variance)
    noisy = image.astype(np.float32) * (1.0 + noise)
    return np.clip(noisy, 0, 255).astype(np.uint8)

def add_salt_pepper_noise(image, density):
    """Salt-and-pepper noise with given density."""
    noisy = image.copy()
    h, w, c = image.shape
    total_pixels = h * w
    num_salt = int(density * total_pixels * 0.5)
    num_pepper = int(density * total_pixels * 0.5)

    # Salt (white pixels = 255)
    coords_y = np.random.randint(0, h, num_salt)
    coords_x = np.random.randint(0, w, num_salt)
    noisy[coords_y, coords_x] = 255

    # Pepper (black pixels = 0)
    coords_y = np.random.randint(0, h, num_pepper)
    coords_x = np.random.randint(0, w, num_pepper)
    noisy[coords_y, coords_x] = 0

    return noisy

def gamma_correction(image, gamma):
    """Gamma correction: I' = 255 * (I / 255)^(1/gamma)."""
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(image, table)

def adjust_brightness(image, value):
    """Brightness adjustment: I' = clip(I + value, 0, 255)."""
    return np.clip(image.astype(np.int16) + value, 0, 255).astype(np.uint8)

def adjust_contrast(image, value):
    """Contrast adjustment: factor alpha = 1 + value/100."""
    alpha = 1.0 + (value / 100.0)
    adjusted = 128.0 + alpha * (image.astype(np.float32) - 128.0)
    return np.clip(adjusted, 0, 255).astype(np.uint8)

def gaussian_lowpass_filter(image, sigma):
    """Gaussian low-pass filter with 3x3 kernel and given sigma."""
    return cv2.GaussianBlur(image, (3, 3), sigmaX=sigma, sigmaY=sigma)

def jpeg_compression(image, quality):
    """JPEG compression at given quality factor (30-100)."""
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    _, encoded = cv2.imencode('.jpg', image, encode_params)
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)

def scale_image(image, scale):
    """Image scaling by ratio and resize back to canonical 256x256 size."""
    h, w = image.shape[:2]
    scaled = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    # Resize back to maintain fixed dimensions for consistent pipeline input
    return cv2.resize(scaled, (w, h), interpolation=cv2.INTER_CUBIC)

def watermark_embedding(image, strength):
    """Watermark embedding with strength (10 to 100)."""
    # Deterministic pseudo-random pattern based on shape
    np.random.seed(42)
    watermark_pattern = np.random.randint(0, 40, image.shape, dtype=np.uint8)
    blended = image.astype(np.float32) + (watermark_pattern.astype(np.float32) * (strength / 100.0))
    return np.clip(blended, 0, 255).astype(np.uint8)

def combinatorial_operation(image, angle):
    """
    Combinatorial operation (CO): Mild rotation (+/-1 to +/-5 deg) + cropping + rescaling.
    """
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Inscribed crop factor for small rotation angles to remove border effects
    rad = np.abs(np.deg2rad(angle))
    crop_fraction = 1.0 - (np.sin(rad) + np.cos(rad) - 1.0)
    crop_h = max(int(h * crop_fraction), 10)
    crop_w = max(int(w * crop_fraction), 10)

    y1 = (h - crop_h) // 2
    x1 = (w - crop_w) // 2
    cropped = rotated[y1:y1+crop_h, x1:x1+crop_w]

    # Rescale back to original dimension (256x256)
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_CUBIC)


# ------------------------------------------------------------------------------
# PARAMETER DEFINITIONS (Section 4.1)
# ------------------------------------------------------------------------------
SN_VARIANCES   = [round(x, 3) for x in np.linspace(0.001, 0.010, 10)]    # 10
SPN_DENSITIES  = [round(x, 3) for x in np.linspace(0.001, 0.010, 10)]    # 10
GC_VALUES      = [1.25, 1.10, 0.90, 0.75]                                 # 4
BA_VALUES      = [20, -20, 10, -10]                                       # 4
CA_VALUES      = [20, -20, 10, -10]                                       # 4
GLF_SIGMAS     = [round(x, 1) for x in np.linspace(0.3, 1.0, 8)]         # 8
JC_QUALITIES   = list(range(30, 101, 10))                                 # 8
IS_SCALES      = [0.5, 0.75, 0.9, 1.1, 1.5, 2.0]                         # 6
WE_STRENGTHS   = list(range(10, 101, 10))                                 # 10
CO_ANGLES      = [1, -1, 2, -2, 3, -3, 4, -4, 5, -5]                     # 10
# Total manipulations = 10 + 10 + 4 + 4 + 4 + 8 + 8 + 6 + 10 + 10 = 74


def process_image(img_path, output_dir):
    """
    Applies the full 74 paper operations to one image and saves all variants.
    """
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Could not load: {img_path}")

    # Standardize base size to 256x256
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_CUBIC)

    base_name = os.path.splitext(os.path.basename(img_path))[0]

    # Save reference original
    cv2.imwrite(os.path.join(output_dir, f"{base_name}_original.tif"), img)

    # 1. Speckle Noise (10)
    for v in SN_VARIANCES:
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_SN_{v:.3f}.tif"), add_speckle_noise(img, v))

    # 2. Salt-and-Pepper Noise (10)
    for d in SPN_DENSITIES:
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_SPN_{d:.3f}.tif"), add_salt_pepper_noise(img, d))

    # 3. Gamma Correction (4)
    for g in GC_VALUES:
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_GC_{g}.tif"), gamma_correction(img, g))

    # 4. Brightness Adjustment (4)
    for b in BA_VALUES:
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_BA_{b}.tif"), adjust_brightness(img, b))

    # 5. Contrast Adjustment (4)
    for c in CA_VALUES:
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_CA_{c}.tif"), adjust_contrast(img, c))

    # 6. Gaussian Low-Pass Filter (8)
    for s in GLF_SIGMAS:
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_GLF_{s:.1f}.tif"), gaussian_lowpass_filter(img, s))

    # 7. JPEG Compression (8)
    for q in JC_QUALITIES:
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_JC_{q}.tif"), jpeg_compression(img, q))

    # 8. Image Scaling (6)
    for sc in IS_SCALES:
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_IS_{sc}.tif"), scale_image(img, sc))

    # 9. Watermark Embedding (10)
    for w in WE_STRENGTHS:
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_WE_{w}.tif"), watermark_embedding(img, w))

    # 10. Combinatorial Operation (10 mild rotations)
    for a in CO_ANGLES:
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_CO_{a}.tif"), combinatorial_operation(img, a))


def main():
    parser = argparse.ArgumentParser(description="Generate Base Paper Section 4.1 Dataset")
    parser.add_argument("--input_dir", type=str,
                        default=r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_original",
                        help="Folder containing original UCID images")
    parser.add_argument("--output_dir", type=str,
                        default=r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_paper_manipulated",
                        help="Folder to save manipulated images")
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit number of images to process (0 = all 1,338)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    files = [f for f in os.listdir(args.input_dir) if f.lower().endswith(('.tif', '.tiff', '.jpg', '.png'))]
    files.sort(key=lambda x: int(os.path.splitext(x)[0]) if os.path.splitext(x)[0].isdigit() else x)

    if args.limit > 0:
        files = files[:args.limit]

    total = len(files)
    print("=" * 70)
    print("      BASE PAPER DATASET GENERATOR (ACM TOMM 2024 Section 4.1)")
    print("=" * 70)
    print(f"Input Directory:  {args.input_dir}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Original Images:  {total}")
    print(f"Total Output Expected: {total * 75} images (74 attacks + 1 original each)")
    print("=" * 70 + "\n")

    for idx, fname in enumerate(files):
        img_path = os.path.join(args.input_dir, fname)
        process_image(img_path, args.output_dir)
        if (idx + 1) % 10 == 0 or (idx + 1) == total:
            print(f"  [{idx+1}/{total}] Generated 75 variants for: {fname}", flush=True)

    print("\nDataset generation completed successfully!")
    print(f"Total files in output: {len(os.listdir(args.output_dir))}\n")


if __name__ == '__main__':
    main()
