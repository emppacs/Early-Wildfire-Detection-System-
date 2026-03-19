# ------------------------------------------------------------------------------
#  Preprocessing / Prepare the Data
# ------------------------------------------------------------------------------


# ----- Imports ----------------------------------------------------------------

import numpy as np
import pandas as pd
import random
from collections import Counter
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# Increase PIL's decompression bomb limit for high-res images (ideally, images are resized before being read into the program to avoid memory issues)
Image.MAX_IMAGE_PIXELS = 200_000_000  # Allow up to ~200 megapixels


# ----- Define raw data paths & target labels ----------------------------------

# Define project root relative to this script so paths work regardless of cwd
BASE_DIR  = Path(__file__).resolve().parents[2]  # Two levels up: project root
train_dir = str(BASE_DIR / "data" / "raw" / "train")
val_dir   = str(BASE_DIR / "data" / "raw" / "val")
test_dir  = str(BASE_DIR / "data" / "raw" / "test")

target = ['nofire', 'fire']


# ----- Read and decode images -------------------------------------------------

# Iterate through all image file paths in the directory
def iter_image_paths(dir_path):
    p = Path(dir_path)
    for path in p.rglob('*'):
        if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            yield path

# Generate target label from file path (fire/nofire)
def get_labels_from_path(file_path):
    parts = file_path.parts
    target_class = parts[-2]
    target_label = target.index(target_class) if target_class in target else -1
    return target_label

# Generate batches of grayscale, downsampled, flattened features and labels
def feature_batch_generator(dir_path, batch_size, shuffle, target_size):
    paths = list(iter_image_paths(dir_path))
    if shuffle:
        random.shuffle(paths)
    X_batch, y_batch = [], []

    # Load with Pillow -> grayscale -> resize -> normalize -> flatten
    for p in tqdm(paths, desc="Processing images"):
        try:
            img = Image.open(p).convert('L')  # Convert to grayscale
            img = img.resize(target_size, Image.LANCZOS) # Resize with high-quality downsampling
            arr = np.asarray(img, dtype=np.float32) / 255.0 # Normalize to [0,1]
            X_batch.append(arr.ravel()) # Flatten to 1D
            y_batch.append(get_labels_from_path(p)) # Get target label
        except Exception as e: # Error handling for corrupted images
            print(f"Error loading image {p}: {e}")
            continue
        if len(X_batch) == batch_size:
            yield np.stack(X_batch), np.array(y_batch, dtype=np.int32)
            X_batch, y_batch = [], []
    if X_batch: # Yield final partial batch
        yield np.stack(X_batch), np.array(y_batch, dtype=np.int32)


# ----- Persist processed features -------------------------------------------

def save_split_npz(dir_path, out_npz_path,
                   batch_size=32,
                   target_size=(128, 128),
                   shuffle=True):
    X_list, y_list = [], []
    for X, y in feature_batch_generator(dir_path,
                                        batch_size=batch_size,
                                        shuffle=shuffle,
                                        target_size=target_size):
        X_list.append(X)
        y_list.append(y)
    if X_list:
        X_all = np.concatenate(X_list, axis=0)
        y_all = np.concatenate(y_list, axis=0)
    else:
        X_all = np.empty((0, target_size[0]*target_size[1]), dtype=np.float32)
        y_all = np.empty((0,), dtype=np.int32)
    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz_path, X=X_all, y=y_all)


def save_split_metadata_csv(dir_path, out_csv_path, shuffle=True):
    # Lightweight CSV: file_path + label
    rows = []
    paths = list(iter_image_paths(dir_path))
    if shuffle:
        random.shuffle(paths)
    for p in tqdm(paths, desc="Creating metadata"):
        rows.append({'file_path': str(p), 
                     'label': int(get_labels_from_path(p))})
    df = pd.DataFrame(rows)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv_path, index=False)


def build_and_save_all_processed():
    processed_dir = Path(BASE_DIR) / 'data' / 'processed'
    # NPZ features for fast training
    print("Processing train set...")
    save_split_npz(Path(train_dir), processed_dir / 'train_processed_xgb.npz')
    print("Processing validation set...")
    save_split_npz(Path(val_dir),   processed_dir / 'val_processed_xgb.npz')
    print("Processing test set...")
    save_split_npz(Path(test_dir),  processed_dir / 'test_processed_xgb.npz')
    # Metadata CSVs (paths + labels)
    try: # Error handling in case of filesystem issues
        save_split_metadata_csv(Path(train_dir), processed_dir / 'train_metadata.csv')
        save_split_metadata_csv(Path(val_dir),   processed_dir / 'val_metadata.csv')
        save_split_metadata_csv(Path(test_dir),  processed_dir / 'test_metadata .csv')
    except Exception as e:
        print(f"Skipping CSV metadata due to error: {e}")


if __name__ == '__main__':
    print('Saving processed features (NPZ) and metadata (CSV)...')
    build_and_save_all_processed()
    print('Done. Files written to data/processed: train/val/test .npz and .csv')


# ----- Testing ----------------------------------------------------------------

# Test label distribution to check for class imbalance:
# Count labels across a directory using the generator
def count_labels(dir_path, shuffle=False):
    counts = Counter()
    for _, labels in feature_batch_generator(dir_path, shuffle=shuffle):
        counts.update(labels.tolist())
    # Map indices back to class names for readability
    by_class = {target[i]: counts.get(i, 0) for i in range(len(target))}
    return counts, by_class