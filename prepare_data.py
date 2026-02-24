import os
import glob
import shutil
import random

# Classes to keep
include_classes = ["cardboard", "paper", "plastic", "trash"]

# Base directory for organized dataset
base_dir = "waste_data"
if os.path.exists(base_dir):
    shutil.rmtree(base_dir)

splits = ["train", "val", "test"]
for split in splits:
    for cls in include_classes:
        os.makedirs(f"{base_dir}/{split}/{cls}", exist_ok=True)

def split_copy(cls, src_dir, train_ratio=0.8, val_ratio=0.1):
    imgs = [f for f in glob.glob(os.path.join(src_dir, cls, "*")) if os.path.isfile(f)]
    random.shuffle(imgs)
    n = len(imgs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_files = imgs[:n_train]
    val_files   = imgs[n_train:n_train+n_val]
    test_files  = imgs[n_train+n_val:]

    for files, split in [(train_files, "train"), (val_files, "val"), (test_files, "test")]:
        for f in files:
            shutil.copy(f, f"{base_dir}/{split}/{cls}/")

# Path to original dataset
dataset_dir = r"waste\dataset-resized"  # CHANGE this path to your dataset

# Split and copy images
for cls in include_classes:
    split_copy(cls, dataset_dir)

# Print stats
for split in splits:
    counts = {c: len(os.listdir(f"{base_dir}/{split}/{c}")) for c in include_classes}
    print(split, counts)
