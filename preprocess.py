"""Check and prepare the existing train/valid/test image directory layout.

This script does not regenerate or overwrite images. It recognizes the nested
validation folder in the supplied archive and reports the class counts.
"""
from pathlib import Path
from collections import Counter
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
SPLITS = {"train": DATASET_DIR / "train", "valid": DATASET_DIR / "valid", "test": DATASET_DIR / "test"}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def resolve_split(path: Path) -> Path:
    # The uploaded project has dataset/valid/valid/<class>/...
    if path.exists() and not any(p.is_dir() for p in path.iterdir()):
        return path
    nested = path / "valid"
    if nested.is_dir() and any(p.is_dir() for p in nested.iterdir()):
        return nested
    return path


def inspect_split(name: str, path: Path):
    actual = resolve_split(path)
    if not actual.is_dir():
        raise FileNotFoundError(f"Missing {name} directory: {actual}")
    counts = Counter()
    invalid = []
    for class_dir in sorted(p for p in actual.iterdir() if p.is_dir()):
        for file in class_dir.rglob("*"):
            if file.is_file() and file.suffix.lower() in EXTENSIONS:
                counts[class_dir.name] += 1
                try:
                    with Image.open(file) as im:
                        im.verify()
                except Exception:
                    invalid.append(str(file))
    print(f"\n{name.upper()} directory: {actual.relative_to(BASE_DIR)}")
    for class_name, count in sorted(counts.items()):
        print(f"  {class_name}: {count}")
    if invalid:
        print(f"  WARNING: {len(invalid)} unreadable image(s)")
        for item in invalid[:20]:
            print("   -", item)
    return set(counts), invalid


if __name__ == "__main__":
    expected = None
    for split_name, split_path in SPLITS.items():
        classes, bad = inspect_split(split_name, split_path)
        if expected is None:
            expected = classes
        elif classes != expected:
            print(f"WARNING: class folders differ in {split_name}: expected {sorted(expected)}, got {sorted(classes)}")
        if bad:
            print(f"WARNING: remove or replace invalid images before training ({split_name}).")
    print("\nDataset inspection completed. No images were changed.")
