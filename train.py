import argparse
import time

from silence_tensorflow import silence_tensorflow

silence_tensorflow()

import tensorflow as tf
from keras.callbacks import EarlyStopping
from keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling2D,
    RandomContrast,
    RandomFlip,
    RandomRotation,
    RandomTranslation,
)
from keras.models import Sequential

from src.config import (
    CLASS_LABELS,
    EARLY_STOP_PATIENCE,
    EPOCHS,
    IMG_HEIGHT,
    IMG_WIDTH,
    LEARNING_RATE,
    NUM_CLASSES,
    PRIMARY_METRIC,
)
from src.data import load_datasets
from src.evaluator import evaluate_model
from src.export import export_model
from src.runtime import configure_tensorflow_runtime, get_peak_vram_mb, set_global_determinism


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="autoresearch-cnn-train", add_help=True)
    parser.add_argument("--seed", type=int, default=42, help="Global random seed")
    parser.add_argument(
        "--export-tag",
        default=None,
        help="Optional version tag for exporting the trained model",
    )
    parser.add_argument(
        "--description",
        default="manual export",
        help="Description stored alongside exported model metadata",
    )
    return parser.parse_args()


def build_model(input_shape: tuple[int, int, int]) -> tf.keras.Model:
    model = Sequential(
        [
            Input(shape=input_shape),
            RandomFlip("horizontal"),
            RandomTranslation(0.05, 0.05, fill_mode="nearest"),
            RandomRotation(0.03, fill_mode="nearest"),
            RandomContrast(0.1),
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

    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def compute_class_weights(train_data) -> dict[int, float]:
    counts = [0.0] * NUM_CLASSES
    for _, labels in train_data:
        batch_counts = labels.numpy().sum(axis=0)
        for idx, value in enumerate(batch_counts):
            counts[idx] += float(value)

    total = sum(counts)
    return {idx: total / (NUM_CLASSES * count) for idx, count in enumerate(counts)}


def train_model(model: tf.keras.Model, train_data, val_data, class_weights: dict[int, float]):
    callback = EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=EARLY_STOP_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )
    t0 = time.time()
    history = model.fit(
        train_data,
        epochs=EPOCHS,
        validation_data=val_data,
        class_weight=class_weights,
        callbacks=[callback],
        verbose=1,
    )
    training_seconds = time.time() - t0
    return history, training_seconds


def main() -> None:
    args = parse_args()
    set_global_determinism(args.seed)
    configure_tensorflow_runtime()

    t0 = time.time()
    train_data, val_data, test_data = load_datasets()
    model = build_model((IMG_HEIGHT, IMG_WIDTH, 1))
    class_weights = compute_class_weights(train_data)
    history, training_seconds = train_model(model, train_data, val_data, class_weights)
    metrics = evaluate_model(model, test_data, class_labels=CLASS_LABELS)

    total_seconds = time.time() - t0
    peak_vram_mb = get_peak_vram_mb()
    epochs_ran = len(history.history.get("loss", []))

    if args.export_tag:
        export_paths = export_model(
            model=model,
            export_tag=args.export_tag,
            metrics=metrics,
            description=args.description,
        )
        print(f"export_path:      {export_paths['versioned_model_path']}")
        print(f"canonical_path:   {export_paths['canonical_model_path']}")

    print("---")
    print(f"{PRIMARY_METRIC}:      {metrics[PRIMARY_METRIC]:.6f}")
    print(f"macro_f1:         {metrics['macro_f1']:.6f}")
    print(f"accuracy:         {metrics['accuracy']:.6f}")
    print(f"loss:             {metrics['loss']:.6f}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"total_seconds:    {total_seconds:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"epochs_ran:       {epochs_ran}")
    print("status:           ok")


if __name__ == "__main__":
    main()
