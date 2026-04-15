from pathlib import Path

from src.config import CHECKPOINTS_DIR, EXPORTS_DIR
from src.data import ensure_dataset_ready


def main() -> None:
    train_dir, test_dir = ensure_dataset_ready()
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Dataset ready.")
    print(f"train_dir: {train_dir}")
    print(f"test_dir:  {test_dir}")
    print(f"checkpoints_dir: {CHECKPOINTS_DIR}")
    print(f"exports_dir:     {EXPORTS_DIR}")


if __name__ == "__main__":
    main()
