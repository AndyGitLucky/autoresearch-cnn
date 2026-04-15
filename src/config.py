import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = Path(os.environ.get("EMOTION_DATASET_ROOT", PROJECT_ROOT / "archive"))
TRAIN_DIR = DATASET_ROOT / "train"
TEST_DIR = DATASET_ROOT / "test"

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
CANONICAL_MODEL_PATH = CHECKPOINTS_DIR / "emotion_model"
EXPORTS_DIR = CHECKPOINTS_DIR / "exports"

PRIMARY_METRIC = "weighted_f1"

IMG_HEIGHT = 48
IMG_WIDTH = 48
BATCH_SIZE = 256
NUM_CLASSES = 7
LEARNING_RATE = 0.0005
EARLY_STOP_PATIENCE = 20
EPOCHS = 50

CLASS_LABELS = [
    "angry",
    "disgusted",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised",
]
