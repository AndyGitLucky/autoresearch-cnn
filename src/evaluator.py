import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score


def evaluate_model(model, test_data, class_labels: list[str]) -> dict[str, float]:
    test_loss, test_accuracy = model.evaluate(test_data, verbose=0)

    y_true: list[int] = []
    y_pred: list[int] = []
    for images, labels in test_data:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().argmax(axis=1))
        y_pred.extend(preds.argmax(axis=1))

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:\n", cm)
    print("Classification Report:\n", classification_report(y_true, y_pred, target_names=class_labels))

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")

    return {
        "loss": float(test_loss),
        "accuracy": float(test_accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
    }
