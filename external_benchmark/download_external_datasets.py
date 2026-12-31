r"""
Downloads and extracts public external benchmark datasets into C:\Users\jaswa\Downloads\Honors\dataset\:
  1. INRIA Copydays (copydays_original + copydays_strong) via Meta VISSL public mirror
  2. Oxford Flowers-102 (102flowers.tgz) via University of Oxford VGG
"""

import os
import tarfile
import requests

DATASET_ROOT = r"C:\Users\jaswa\Downloads\Honors\dataset"

DOWNLOADS = [
    (
        "https://dl.fbaipublicfiles.com/vissl/datasets/copydays_original.tar.gz",
        os.path.join(DATASET_ROOT, "copydays_original.tar.gz"),
        os.path.join(DATASET_ROOT, "copydays", "original")
    ),
    (
        "https://dl.fbaipublicfiles.com/vissl/datasets/copydays_strong.tar.gz",
        os.path.join(DATASET_ROOT, "copydays_strong.tar.gz"),
        os.path.join(DATASET_ROOT, "copydays", "strong")
    ),
    (
        "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz",
        os.path.join(DATASET_ROOT, "102flowers.tgz"),
        os.path.join(DATASET_ROOT, "oxford_flowers102")
    )
]


def download_file(url, dest_path):
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1_000_000:
        print(f"Already downloaded: {dest_path} ({os.path.getsize(dest_path)/1e6:.1f} MB)")
        return
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    print(f"Downloading {url} -> {dest_path}...")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if total > 0 and done % (50 * 1024 * 1024) < 1024 * 1024:
                        print(f"  {done/1e6:.1f} / {total/1e6:.1f} MB", flush=True)
    print(f"Finished download: {dest_path} ({os.path.getsize(dest_path)/1e6:.1f} MB)")


def extract_tar(tar_path, out_dir):
    if os.path.exists(out_dir) and any(os.scandir(out_dir)):
        print(f"Already extracted: {out_dir}")
        return
    os.makedirs(out_dir, exist_ok=True)
    print(f"Extracting {tar_path} -> {out_dir}...")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=out_dir)
    print(f"Extraction complete: {out_dir}")


def count_images(folder):
    exts = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')
    cnt = 0
    samples = []
    for root, _, files in os.walk(folder):
        for f in sorted(files):
            if f.lower().endswith(exts):
                cnt += 1
                if len(samples) < 5:
                    samples.append(os.path.relpath(os.path.join(root, f), folder))
    return cnt, samples


if __name__ == '__main__':
    for url, tar_path, out_dir in DOWNLOADS:
        download_file(url, tar_path)
        extract_tar(tar_path, out_dir)
        cnt, samples = count_images(out_dir)
        print(f"  Verified {cnt} images in {out_dir}. Samples: {samples}\n")
