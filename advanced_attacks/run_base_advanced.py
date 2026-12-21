# run_base_advanced.py
# Multiprocess extraction of Base Method hashes on the 25,422 advanced attack images.
import os
import sys
import time
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, r"C:\Users\jaswa\Downloads\Honors\MyWork\base_paper")
import base_method

IMAGE_DIR  = r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_advanced_manipulated"
OUTPUT_CSV = r"C:\Users\jaswa\Downloads\Honors\MyWork\advanced_attacks\base_advanced_hashes.csv"

# Global extractor for worker process
worker_extractor = None

def init_worker():
    global worker_extractor
    worker_extractor = base_method.VGG16DeepFeatureExtractor()

def process_single_image(args):
    global worker_extractor
    fpath, fname = args
    try:
        h = base_method.compute_image_hash(fpath, worker_extractor)
        res = {'filename': fname}
        res.update({str(i): h[i] for i in range(len(h))})
        return res
    except Exception as e:
        return {'filename': fname, 'error': str(e)}

def main():
    print("=" * 70)
    print("BASE METHOD MULTIPROCESS EXTRACTION ON ADVANCED DATASET")
    print("=" * 70)

    all_files = sorted(os.listdir(IMAGE_DIR), key=lambda x: (int(x.split('_')[0]), x))
    total = len(all_files)
    print(f"Total images found: {total}")

    # Check already processed
    processed = set()
    if os.path.exists(OUTPUT_CSV):
        try:
            ex_df = pd.read_csv(OUTPUT_CSV, usecols=[0])
            processed = set(ex_df.iloc[:, 0].tolist())
            print(f"Auto-Resume: Found {len(processed)} existing hashes.")
        except Exception:
            pass

    remaining = [f for f in all_files if f not in processed]
    print(f"Remaining images to process: {len(remaining)} / {total}")

    if not remaining:
        print("All base hashes already generated!")
        return

    tasks = [(os.path.join(IMAGE_DIR, f), f) for f in remaining]
    num_workers = min(6, os.cpu_count() or 4)
    print(f"Launching pool with {num_workers} worker processes...")

    batch_records = []
    start_time = time.time()

    with ProcessPoolExecutor(max_workers=num_workers, initializer=init_worker) as executor:
        for idx, res in enumerate(executor.map(process_single_image, tasks, chunksize=16)):
            if 'error' not in res:
                batch_records.append(res)
            else:
                print(f"  [ERROR] {res['filename']}: {res['error']}")

            if (idx + 1) % 100 == 0 or (idx + 1) == len(remaining):
                elapsed = time.time() - start_time
                rate = (idx + 1) / max(elapsed, 0.01)
                eta = (len(remaining) - (idx + 1)) / max(rate, 0.01)
                print(f"  [{idx+1}/{len(remaining)}] Total: {len(processed)+idx+1}/{total} | "
                      f"Speed: {rate:.1f} img/s | ETA: {eta/60:.1f} min", flush=True)

            if len(batch_records) >= 200 or (idx + 1) == len(remaining):
                b_df = pd.DataFrame(batch_records)
                file_exists = os.path.exists(OUTPUT_CSV)
                b_df.to_csv(OUTPUT_CSV, mode='a', header=not file_exists, index=False)
                batch_records = []

    print(f"\nBase method extraction finished in {(time.time() - start_time)/60:.1f} minutes!")
    print(f"Saved to: {OUTPUT_CSV}")

if __name__ == '__main__':
    main()
