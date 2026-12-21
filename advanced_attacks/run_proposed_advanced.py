# run_proposed_advanced.py
# Feature extraction on the 25,422 advanced attack images using Proposed Method.
import sys
import os

sys.path.insert(0, r"C:\Users\jaswa\Downloads\Honors\MyWork\proposed_method")
from proposed_method import process_full_dataset

IMAGE_DIR  = r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_advanced_manipulated"
OUTPUT_CSV = r"C:\Users\jaswa\Downloads\Honors\MyWork\advanced_attacks\proposed_advanced_hashes.csv"

if __name__ == '__main__':
    print("Starting Proposed Method extraction on Advanced Attack Dataset...")
    process_full_dataset(IMAGE_DIR, OUTPUT_CSV, batch_save=200)
