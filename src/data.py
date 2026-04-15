import subprocess
import zipfile
from pathlib import Path

import tensorflow as tf

from src.config import BATCH_SIZE, DATASET_ROOT, IMG_HEIGHT, IMG_WIDTH, TEST_DIR, TRAIN_DIR


KAGGLE_DATASET = "ananthu017/emotion-detection-fer"


def dataset_exists() -> bool:
    return (
        TRAIN_DIR.exists()
        and TEST_DIR.exists()
        and any(TRAIN_DIR.iterdir())
        and any(TEST_DIR.iterdir())
    )


def _download_from_kaggle() -> None:
    print("Dataset not found. Downloading from Kaggle...")
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)

    cmd = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET,
        "-p",
        str(DATASET_ROOT),
        "--force",
    ]
    subprocess.run(cmd, check=True)

    downloaded_zip = next(DATASET_ROOT.glob("*.zip"))
    with zipfile.ZipFile(downloaded_zip, "r") as zip_ref:
        zip_ref.extractall(DATASET_ROOT)
    downloaded_zip.unlink()

    nested_root = DATASET_ROOT / "emotion-detection-fer"
    if nested_root.exists():
        for subdir in ("train", "test"):
            src = nested_root / subdir
            dst = DATASET_ROOT / subdir
            if not src.exists():
                continue
            if dst.exists():
                for item in src.iterdir():
                    item.rename(dst / item.name)
            else:
                src.rename(dst)
        try:
            nested_root.rmdir()
        except OSError:
            pass


def ensure_dataset_ready() -> tuple[Path, Path]:
    if not dataset_exists():
        _download_from_kaggle()

    if not dataset_exists():
        raise RuntimeError(f"Dataset is still missing under {DATASET_ROOT}")

    return TRAIN_DIR, TEST_DIR


def load_datasets():
    ensure_dataset_ready()

    train_data = tf.keras.utils.image_dataset_from_directory(
        directory=str(TRAIN_DIR),
        labels="inferred",
        label_mode="categorical",
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        seed=42,
    )
    val_data = tf.keras.utils.image_dataset_from_directory(
        directory=str(TEST_DIR),
        labels="inferred",
        label_mode="categorical",
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        validation_split=0.2,
        subset="training",
        seed=42,
    )
    test_data = tf.keras.utils.image_dataset_from_directory(
        directory=str(TEST_DIR),
        labels="inferred",
        label_mode="categorical",
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        validation_split=0.2,
        subset="validation",
        seed=42,
    )

    autotune = tf.data.AUTOTUNE
    train_data = train_data.cache().prefetch(buffer_size=autotune)
    val_data = val_data.cache().prefetch(buffer_size=autotune)
    test_data = test_data.cache().prefetch(buffer_size=autotune)
    return train_data, val_data, test_data
