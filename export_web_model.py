from pathlib import Path
import subprocess
import tempfile

import tensorflow as tf
from keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling2D,
)
from keras.models import Sequential

from src.config import IMG_HEIGHT, IMG_WIDTH, NUM_CLASSES
from src.data import load_datasets
from src.runtime import configure_tensorflow_runtime, set_global_determinism
from train import build_model, compute_class_weights, train_model


def build_inference_model(input_shape: tuple[int, int, int]) -> tf.keras.Model:
    return Sequential(
        [
            Input(shape=input_shape),
            Conv2D(64, (3, 3), activation="relu"),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Conv2D(128, (3, 3), activation="relu"),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Conv2D(256, (3, 3), activation="relu"),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(256, activation="relu"),
            Dropout(0.5),
            Dense(NUM_CLASSES, activation="softmax"),
        ]
    )


def copy_weights(source: tf.keras.Model, target: tf.keras.Model) -> None:
    source_layers = [layer for layer in source.layers if layer.weights]
    target_layers = [layer for layer in target.layers if layer.weights]
    if len(source_layers) != len(target_layers):
        raise RuntimeError(
            f"Layer mismatch while copying weights: {len(source_layers)} != {len(target_layers)}"
        )

    for src_layer, dst_layer in zip(source_layers, target_layers):
        dst_layer.set_weights(src_layer.get_weights())


def main() -> None:
    set_global_determinism(42)
    configure_tensorflow_runtime()

    train_data, val_data, test_data = load_datasets()

    training_model = build_model((IMG_HEIGHT, IMG_WIDTH, 1))
    class_weights = compute_class_weights(train_data)
    train_model(training_model, train_data, val_data, class_weights)

    inference_model = build_inference_model((IMG_HEIGHT, IMG_WIDTH, 1))
    inference_model(tf.zeros((1, IMG_HEIGHT, IMG_WIDTH, 1), dtype=tf.float32))
    copy_weights(training_model, inference_model)

    sample_images, _ = next(iter(test_data))
    training_pred = training_model(sample_images, training=False)
    inference_pred = inference_model(sample_images, training=False)
    max_abs_diff = float(tf.reduce_max(tf.abs(training_pred - inference_pred)).numpy())
    print(f"max_abs_diff: {max_abs_diff:.12f}")
    if max_abs_diff > 1e-6:
        raise RuntimeError(f"Inference model mismatch too large: {max_abs_diff}")

    output_path = Path("/home/andy/agent-workspace/AndyGitLucky.github.io/emotion_model.onnx")
    with tempfile.TemporaryDirectory() as tmpdir:
        export_dir = Path(tmpdir) / "web_saved_model"
        inference_model.export(export_dir)
        subprocess.run(
            [
                "python",
                "-m",
                "tf2onnx.convert",
                "--saved-model",
                str(export_dir),
                "--output",
                str(output_path),
                "--opset",
                "17",
            ],
            check=True,
        )

    import onnx

    model_proto = onnx.load(output_path)
    onnx.checker.check_model(model_proto)
    print(f"onnx_path: {output_path}")


if __name__ == "__main__":
    main()
