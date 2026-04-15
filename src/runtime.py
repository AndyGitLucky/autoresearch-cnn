import random

import numpy as np
import tensorflow as tf


def set_global_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def configure_tensorflow_runtime() -> None:
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("No GPU detected by TensorFlow")
        return

    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("GPU memory growth enabled")
    except RuntimeError as exc:
        print(f"Could not set GPU memory growth: {exc}")


def get_peak_vram_mb() -> float:
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        return 0.0

    try:
        info = tf.config.experimental.get_memory_info("GPU:0")
    except Exception:
        return 0.0
    return float(info.get("peak", 0)) / 1024.0 / 1024.0
