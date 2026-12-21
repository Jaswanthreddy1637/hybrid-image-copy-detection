"""
Independent Speed Benchmark Script for V3 vs. Base Paper
Measures single-image feature extraction latency under strictly controlled, identical conditions.

Methodology:
  - Model and basis initialization are excluded from per-image timing.
  - Fixed sample of 30 images covering both originals and diverse attack classes.
  - 3 warmup runs to prime CPU caches, memory allocators, and graph execution.
  - 3 repeated timing trials per image using time.perf_counter().
  - Comprehensive reporting of hardware, software, sample selection, and per-trial logs.
"""

import os
import sys
import time
import json
import platform
import psutil
import numpy as np
import cv2
import tensorflow as tf
import faiss

PROPOSED_DIR  = r"C:\Users\jaswa\Downloads\Honors\MyWork\proposed_method"
BASE_DIR      = r"C:\Users\jaswa\Downloads\Honors\MyWork\base_paper"
IMAGE_DIR     = r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_matlab_manipulated"
MANIFEST_PATH = r"C:\Users\jaswa\Downloads\Honors\MyWork\dataset_split_manifest.json"
OUT_JSON      = os.path.join(PROPOSED_DIR, "v3_speed_benchmark.json")

# Import proposed method
sys.path.insert(0, PROPOSED_DIR)
import proposed_method

# Import base paper method
sys.path.insert(0, BASE_DIR)
import base_method

NUM_REPEATS = 3
NUM_WARMUP = 3

def get_system_environment():
    try:
        cpu_name = platform.processor()
    except Exception:
        cpu_name = "Unknown CPU"
    
    total_ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    
    return {
        'platform': platform.platform(),
        'system': platform.system(),
        'release': platform.release(),
        'architecture': platform.machine(),
        'processor': cpu_name,
        'physical_cores': psutil.cpu_count(logical=False),
        'logical_cores': psutil.cpu_count(logical=True),
        'total_ram_gb': total_ram_gb,
        'python_version': platform.python_version(),
        'tensorflow_version': tf.__version__,
        'numpy_version': np.__version__,
        'opencv_version': cv2.__version__,
        'faiss_version': getattr(faiss, '__version__', '1.10.x')
    }

def select_fixed_sample_images():
    with open(MANIFEST_PATH, 'r') as f:
        manifest = json.load(f)
    test_ids = set(str(x) for x in manifest.get('test_ids', manifest.get('held_out_test_ids', [])))
    
    # Select 15 test originals and 15 diverse attacked copies
    all_files = sorted(os.listdir(IMAGE_DIR))
    
    selected_originals = []
    selected_attacks = []
    
    attacks_target = ['SN', 'SPN', 'GC', 'BA', 'CA', 'GLF', 'JC', 'IS', 'WE', 'CO']
    atk_idx = 0
    
    for f in all_files:
        bid = f.split('_')[0]
        if bid in test_ids:
            if f.endswith('_original.tif') and len(selected_originals) < 15:
                selected_originals.append(f)
            elif not f.endswith('_original.tif') and len(selected_attacks) < 15:
                # Cycle through target attacks
                target_atk = attacks_target[atk_idx % len(attacks_target)]
                if f'_{target_atk}_' in f:
                    selected_attacks.append(f)
                    atk_idx += 1

    sample_files = selected_originals + selected_attacks
    print(f"Selected {len(sample_files)} fixed sample images ({len(selected_originals)} originals, {len(selected_attacks)} attacked copies).")
    return sample_files

def run_benchmark():
    print("=" * 85)
    print("MEASURING RIGOROUS SPEED BENCHMARK: V3 VS. BASE PAPER")
    print("=" * 85)

    env = get_system_environment()
    print("Hardware Environment:")
    print(f"  OS:        {env['platform']}")
    print(f"  CPU:       {env['processor']} ({env['physical_cores']} physical, {env['logical_cores']} logical cores)")
    print(f"  RAM:       {env['total_ram_gb']} GB")
    print(f"  Python:    {env['python_version']} | TF: {env['tensorflow_version']} | NumPy: {env['numpy_version']} | CV2: {env['opencv_version']}")

    # 1. Select fixed sample images
    sample_files = select_fixed_sample_images()
    assert len(sample_files) == 30, f"Expected 30 images, got {len(sample_files)}"

    # 2. Initialize Proposed Method models (outside timing)
    print("\nInitializing Proposed Method (V3) models...")
    v3_model_path = os.path.join(PROPOSED_DIR, "v3_encoder_model.h5")
    if not os.path.exists(v3_model_path):
        v3_model_path = os.path.join(PROPOSED_DIR, "encoder_model_v3.h5")
    if not os.path.exists(v3_model_path):
        raise FileNotFoundError(f"V3 Model missing: {v3_model_path}")
    v3_encoder = proposed_method.ConvolutionalAutoencoderExtractor(model_path=v3_model_path)
    v3_basis = proposed_method.DiscreteOrthogonalMomentBasis(mode='strict_orthonormal')
    print("Proposed Method initialized.")

    # 3. Initialize Base Paper models (outside timing)
    print("\nInitializing Base Paper (ACM TOMM 2024) models...")
    base_extractor = base_method.VGG16DeepFeatureExtractor()
    print("Base Paper initialized.")

    # 4. Warm-up runs
    print(f"\nWarming up both methods with {NUM_WARMUP} warmup images...")
    for i in range(NUM_WARMUP):
        w_path = os.path.join(IMAGE_DIR, sample_files[i])
        _ = proposed_method.extract_proposed_descriptor(w_path, v3_encoder, v3_basis)
        _ = base_method.compute_image_hash(w_path, base_extractor)
    print("Warm-up complete. System caches and execution graphs primed.")

    # 5. Measure Proposed Method (V3)
    print(f"\nBenchmarking Proposed Method (V3) on {len(sample_files)} images x {NUM_REPEATS} repeats...")
    v3_per_image_times = []  # list of lists [repeat0, repeat1, repeat2]
    
    for idx, fname in enumerate(sample_files):
        fpath = os.path.join(IMAGE_DIR, fname)
        img_repeats = []
        for r in range(NUM_REPEATS):
            t0 = time.perf_counter()
            desc = proposed_method.extract_proposed_descriptor(fpath, v3_encoder, v3_basis)
            t1 = time.perf_counter()
            img_repeats.append((t1 - t0) * 1000.0)  # ms
        v3_per_image_times.append(img_repeats)
        if (idx + 1) % 10 == 0 or (idx + 1) == len(sample_files):
            mean_so_far = np.mean([np.mean(x) for x in v3_per_image_times])
            print(f"  [V3 {idx+1}/{len(sample_files)}] Current mean: {mean_so_far:.2f} ms/image")

    # 6. Measure Base Paper
    print(f"\nBenchmarking Base Paper on {len(sample_files)} images x {NUM_REPEATS} repeats...")
    base_per_image_times = []
    
    for idx, fname in enumerate(sample_files):
        fpath = os.path.join(IMAGE_DIR, fname)
        img_repeats = []
        for r in range(NUM_REPEATS):
            t0 = time.perf_counter()
            h = base_method.compute_image_hash(fpath, base_extractor)
            t1 = time.perf_counter()
            img_repeats.append((t1 - t0) * 1000.0)  # ms
        base_per_image_times.append(img_repeats)
        if (idx + 1) % 5 == 0 or (idx + 1) == len(sample_files):
            mean_so_far = np.mean([np.mean(x) for x in base_per_image_times])
            print(f"  [Base {idx+1}/{len(sample_files)}] Current mean: {mean_so_far:.2f} ms/image")

    # 7. Aggregate Statistics
    v3_all_measurements = [val for sublist in v3_per_image_times for val in sublist]
    base_all_measurements = [val for sublist in base_per_image_times for val in sublist]

    v3_mean = float(np.mean(v3_all_measurements))
    v3_std  = float(np.std(v3_all_measurements))
    v3_median = float(np.median(v3_all_measurements))
    v3_throughput = float(1000.0 / v3_mean)

    base_mean = float(np.mean(base_all_measurements))
    base_std  = float(np.std(base_all_measurements))
    base_median = float(np.median(base_all_measurements))
    base_throughput = float(1000.0 / base_mean)

    speedup = base_mean / v3_mean

    print("\n" + "=" * 85)
    print("SPEED BENCHMARK RESULTS SUMMARY (time.perf_counter, Warmup primed)")
    print("=" * 85)
    print(f"{'Method':<30} {'Mean Latency (ms)':>18} {'Std Dev (ms)':>15} {'Throughput (img/s)':>20}")
    print("-" * 85)
    print(f"{'Base Paper (ACM TOMM 2024)':<30} {base_mean:>18.2f} {base_std:>15.2f} {base_throughput:>20.2f}")
    print(f"{'Proposed Method (V3)':<30} {v3_mean:>18.2f} {v3_std:>15.2f} {v3_throughput:>20.2f}")
    print("-" * 85)
    print(f"Measured Speedup: {speedup:.2f}x faster ({base_mean:.1f} ms vs. {v3_mean:.1f} ms)")
    print("=" * 85)

    # 8. Save Detailed JSON Output
    detailed_results = {
        'benchmark_metadata': {
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
            'benchmark_type': 'Live single-image feature extraction latency',
            'num_sample_images': len(sample_files),
            'num_repeats_per_image': NUM_REPEATS,
            'total_measurements_per_method': len(v3_all_measurements),
            'warmup_runs_excluded': NUM_WARMUP,
            'timing_function': 'time.perf_counter()'
        },
        'environment': env,
        'sample_selection': sample_files,
        'summary_statistics': {
            'proposed_v3': {
                'mean_ms': round(v3_mean, 2),
                'std_ms': round(v3_std, 2),
                'median_ms': round(v3_median, 2),
                'throughput_img_per_sec': round(v3_throughput, 2)
            },
            'base_paper': {
                'mean_ms': round(base_mean, 2),
                'std_ms': round(base_std, 2),
                'median_ms': round(base_median, 2),
                'throughput_img_per_sec': round(base_throughput, 2)
            },
            'measured_speedup_factor': round(speedup, 2)
        },
        'per_image_measurements': [
            {
                'filename': sample_files[i],
                'v3_repeats_ms': [round(x, 2) for x in v3_per_image_times[i]],
                'v3_mean_ms': round(float(np.mean(v3_per_image_times[i])), 2),
                'base_repeats_ms': [round(x, 2) for x in base_per_image_times[i]],
                'base_mean_ms': round(float(np.mean(base_per_image_times[i])), 2)
            }
            for i in range(len(sample_files))
        ]
    }

    with open(OUT_JSON, 'w') as f:
        json.dump(detailed_results, f, indent=2)

    print(f"\nDetailed speed benchmark JSON saved to: {OUT_JSON}")
    return detailed_results

if __name__ == '__main__':
    run_benchmark()
