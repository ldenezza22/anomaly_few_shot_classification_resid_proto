"""
check_data.py: Index MVTec AD and check that it matches the official release.
this repo expects the MVTec AD data to exist in data/mvtec_anomaly_detection/
    with structure:
        category_name/
        |-> ground_truth/
        |-> test/
            |-> good/
            |-> defect_type_1/
            |-> defect_type_2/
            |-> ...
            |-> train/good/
        |-> train/good/
    the license.txt and readme.txt file are unneccesary for code to work

    uv run scripts/check_data.py
"""

import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data" / "mvtec_anomaly_detection"

EXPECTED_COUNTS = {
    "bottle": (209, 83),
    "cable": (224, 150),
    "capsule": (219, 132),
    "carpet": (280, 117),
    "grid": (264, 78),
    "hazelnut": (391, 110),
    "leather": (245, 124),
    "metal_nut": (220, 115),
    "pill": (267, 167),
    "screw": (320, 160),
    "tile": (230, 117),
    "toothbrush": (60, 42),
    "transistor": (213, 100),
    "wood": (247, 79),
    "zipper": (240, 151),
}
CATEGORIES = sorted(EXPECTED_COUNTS)  # 1-D Array of categories only


def index_category(
    name: str, root: Path = DATA_ROOT
) -> tuple[list[str], list[tuple[str, str, str]]]:
    """
    Returns train and test images as
    """

    def pngs(folder: Path) -> list[Path]:
        return sorted(p for p in folder.glob("*.png") if not p.name.startswith("."))

    cat = root / name
    if not cat.is_dir():
        # Exit if not all caregories are present
        raise SystemExit(f"Category '{name}' not found in {root}.")
    train = [str(p) for p in pngs(cat / "train" / "good")]

    # Grab defect-free test images
    test = [(str(p), "good", "") for p in pngs(cat / "test" / "good")]

    # Grab anomalous test images and their associated GT masks
    for d in sorted(
        d for d in (cat / "test").iterdir() if d.is_dir() and d.name != "good"
    ):
        for p in pngs(d):
            mask = cat / "ground_truth" / d.name / f"{p.stem}_mask.png"
            test.append((str(p), d.name, str(mask) if mask.is_file() else ""))
    return train, test


def main() -> int:
    print(f"MVTec AD: {DATA_ROOT}\n")
    print(f"{'category':<12}{'train':>7}{'test':>6}{'defect':>8}  defect types")
    issues: list[str] = []
    for name in CATEGORIES:
        train, test = index_category(name)
        defects = [t for t in test if t[1] != "good"]
        counts = Counter(t[1] for t in defects)
        print(
            f"{name:<12}{len(train):>7}{len(test):>6}{len(defects):>8}  "
            + ", ".join(f"{d} {n}" for d, n in sorted(counts.items()))
        )
        if (len(train), len(test)) != EXPECTED_COUNTS[name]:
            issues.append(
                f"{name}: {len(train)} train / {len(test)} test images, expected {EXPECTED_COUNTS[name]}"
            )
        issues += [f"{name}: no mask for {p}" for p, _, m in defects if not m]
    if issues:
        print("\n" + ("\n".join(issues)))
    else:
        print(
            "All checks passed: counts match the official release and every defect image has a mask."
        )
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
