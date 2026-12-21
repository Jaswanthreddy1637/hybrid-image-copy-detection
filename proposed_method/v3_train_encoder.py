"""
Leakage-Safe Autoencoder Training Routine (V3 Pipeline)
Trains a new Convolutional Autoencoder using STRICTLY training original IDs (936 images).
Uses validation IDs (134 images) for validation loss tracking.
Held-out test IDs (268 images) are NEVER touched during training or tuning.
"""

import os
import sys
import json
import time
import random
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses

# Set fixed seeds for deterministic training
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

MANIFEST_PATH = r"C:\Users\jaswa\Downloads\Honors\MyWork\dataset_split_manifest.json"
DATASET_DIR   = r"C:\Users\jaswa\Downloads\Honors\dataset\ucid_original"
OUTPUT_MODEL  = r"C:\Users\jaswa\Downloads\Honors\MyWork\proposed_method\v3_encoder_model.h5"
HISTORY_PATH  = r"C:\Users\jaswa\Downloads\Honors\MyWork\proposed_method\v3_training_history.json"
CONFIG_PATH   = r"C:\Users\jaswa\Downloads\Honors\MyWork\proposed_method\v3_training_config.json"

IMG_SIZE = (224, 224)
LATENT_DIM = 256
BATCH_SIZE = 16
EPOCHS = 6
LEARNING_RATE = 1e-3

def build_autoencoder(input_shape=(224, 224, 3), latent_dim=LATENT_DIM):
    """Constructs the symmetrical Convolutional Autoencoder architecture."""
    # --- ENCODER ---
    inp = layers.Input(shape=input_shape, name="input_layer")
    x = layers.Conv2D(32, 3, padding='same', activation='relu', name="conv2d")(inp)
    x = layers.MaxPooling2D(2, name="max_pooling2d")(x)                       # 112x112x32

    x = layers.Conv2D(64, 3, padding='same', activation='relu', name="conv2d_1")(x)
    x = layers.MaxPooling2D(2, name="max_pooling2d_1")(x)                     # 56x56x64

    x = layers.Conv2D(128, 3, padding='same', activation='relu', name="conv2d_2")(x)
    x = layers.MaxPooling2D(2, name="max_pooling2d_2")(x)                     # 28x28x128

    x = layers.Conv2D(256, 3, padding='same', activation='relu', name="conv2d_3")(x)
    x = layers.MaxPooling2D(2, name="max_pooling2d_3")(x)                     # 14x14x256

    x = layers.Flatten(name="flatten")(x)                                      # 50,176
    latent = layers.Dense(latent_dim, activation='relu', name="latent_shared")(x) # 256-D Latent

    # --- DECODER ---
    d = layers.Dense(14 * 14 * 256, activation='relu', name="decoder_dense")(latent)
    d = layers.Reshape((14, 14, 256), name="decoder_reshape")(d)

    d = layers.Conv2DTranspose(128, 3, strides=2, padding='same', activation='relu', name="deconv_1")(d) # 28x28x128
    d = layers.Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu', name="deconv_2")(d)  # 56x56x64
    d = layers.Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu', name="deconv_3")(d)  # 112x112x32
    d = layers.Conv2DTranspose(16, 3, strides=2, padding='same', activation='relu', name="deconv_4")(d)  # 224x224x16
    out = layers.Conv2D(3, 3, padding='same', activation='sigmoid', name="reconstruction")(d)             # 224x224x3

    autoencoder = models.Model(inp, out, name="autoencoder_full")
    encoder = models.Model(inp, latent, name="encoder_only")

    autoencoder.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=losses.MeanSquaredError(),
        metrics=['mae']
    )
    return encoder, autoencoder

def load_images_by_id(dataset_dir, id_list, target_size=IMG_SIZE):
    images = []
    loaded_ids = []
    for img_id in id_list:
        fpath = os.path.join(dataset_dir, f"{img_id}.tif")
        if not os.path.exists(fpath):
            # Try alternate extension if needed
            for ext in ['.png', '.jpg']:
                alt = os.path.join(dataset_dir, f"{img_id}{ext}")
                if os.path.exists(alt):
                    fpath = alt
                    break
        img = cv2.imread(fpath)
        if img is None:
            raise FileNotFoundError(f"Missing original image for ID {img_id} at {fpath}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size)
        images.append(img.astype(np.float32) / 255.0)
        loaded_ids.append(img_id)
    return np.stack(images, axis=0), loaded_ids

def main():
    print("=" * 80)
    print("V3 LEAKAGE-SAFE CONVOLUTIONAL AUTOENCODER TRAINING")
    print("=" * 80)

    # 1. Load manifest
    print(f"Loading split manifest from: {MANIFEST_PATH}")
    with open(MANIFEST_PATH, 'r') as f:
        manifest = json.load(f)

    train_ids = manifest['train_ids']
    val_ids   = manifest['val_ids']
    test_ids  = set(manifest['test_ids'])

    print(f"Train IDs count: {len(train_ids)}")
    print(f"Val IDs count:   {len(val_ids)}")
    print(f"Held-out Test IDs count: {len(test_ids)}")

    # Strict isolation check
    assert len(test_ids.intersection(set(train_ids))) == 0, "DATA LEAKAGE DETECTED! Test IDs found in training set!"
    assert len(test_ids.intersection(set(val_ids))) == 0, "DATA LEAKAGE DETECTED! Test IDs found in validation set!"
    print("CONFIRMED: Zero overlap with held-out test IDs. Strict leakage-free partition verified.")

    # 2. Load images
    print("\nLoading training images...")
    train_x, train_loaded = load_images_by_id(DATASET_DIR, train_ids)
    print(f"Loaded {len(train_x)} training images ({train_x.nbytes / 1e6:.1f} MB).")

    print("Loading validation images...")
    val_x, val_loaded = load_images_by_id(DATASET_DIR, val_ids)
    print(f"Loaded {len(val_x)} validation images ({val_x.nbytes / 1e6:.1f} MB).")

    # 3. Build model
    encoder, autoencoder = build_autoencoder()
    print("\nModel Architecture Summary:")
    autoencoder.summary()

    # 4. Save training configuration
    config = {
        'seed': SEED,
        'image_size': IMG_SIZE,
        'latent_dim': LATENT_DIM,
        'batch_size': BATCH_SIZE,
        'epochs': EPOCHS,
        'learning_rate': LEARNING_RATE,
        'train_samples': len(train_x),
        'val_samples': len(val_x),
        'test_samples_held_out': len(test_ids),
        'output_model_path': OUTPUT_MODEL,
        'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(CONFIG_PATH, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Configuration saved to: {CONFIG_PATH}")

    # 5. Train
    print("\nStarting training loop...")
    t0 = time.time()
    history = autoencoder.fit(
        train_x, train_x,
        validation_data=(val_x, val_x),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1
    )
    total_train_time = time.time() - t0
    print(f"\nTraining finished in {total_train_time:.2f} seconds ({total_train_time/EPOCHS:.1f} s/epoch)!")

    # 6. Save trained encoder model
    encoder.save(OUTPUT_MODEL)
    print(f"V3 Encoder model successfully saved to: {OUTPUT_MODEL}")

    # 7. Save training history
    history_dict = {
        'total_time_seconds': total_train_time,
        'loss': [float(x) for x in history.history['loss']],
        'mae': [float(x) for x in history.history['mae']],
        'val_loss': [float(x) for x in history.history['val_loss']],
        'val_mae': [float(x) for x in history.history['val_mae']]
    }
    with open(HISTORY_PATH, 'w') as f:
        json.dump(history_dict, f, indent=2)
    print(f"Training history saved to: {HISTORY_PATH}")
    print("=" * 80)

if __name__ == '__main__':
    main()
