"""Phase 2: Verify, fix, and validate the PCB-MDD-Curated dataset.

Fixes two issues discovered during dataset inspection:
1. Raw label class IDs in PCB-MDD-Curated use:
   0: depaneling_damage, 1: spur, 2: missing_hole,
   3: short, 4: open_circuit, 5: spurious_copper
   This script remaps them to the project's canonical mapping:
   0: Missing Hole, 1: Depaneling Damage, 2: Open Circuit,
   3: Short, 4: Spur, 5: Spurious Copper
2. 239 test label files use *_256.txt while their matching images use *_600.*.
   This script renames those label stems to match their image stems.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

RAW_TO_FINAL_CLASS_ID: dict[int, int] = {
    0: 1,  # depaneling_damage -> Depaneling Damage
    1: 4,  # spur -> Spur
    2: 0,  # missing_hole -> Missing Hole
    3: 3,  # short -> Short
    4: 2,  # open_circuit -> Open Circuit
    5: 5,  # spurious_copper -> Spurious Copper
}

FINAL_CLASS_NAMES: dict[int, str] = {
    0: "Missing Hole",
    1: "Depaneling Damage",
    2: "Open Circuit",
    3: "Short",
    4: "Spur",
    5: "Spurious Copper",
}

FILENAME_KEYWORDS: list[tuple[str, int]] = [
    ("missing_hole", 0),
    ("depaneling_damage", 1),
    ("open_circuit", 2),
    ("short", 3),
    ("spurious_copper", 5),
    ("spur", 4),
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def expected_class_from_filename(filename: str) -> int | None:
    lower = filename.lower()
    for kw, cid in FILENAME_KEYWORDS:
        if kw in lower:
            return cid
    return None


def fix_test_label_filenames(dataset_root: Path) -> int:
    img_dir = dataset_root / "test" / "images"
    lbl_dir = dataset_root / "test" / "labels"
    imgs = {p.stem for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    lbls = {p.stem: p for p in lbl_dir.iterdir() if p.suffix.lower() == ".txt"}

    missing_lbl = sorted(imgs - set(lbls))
    renamed = 0
    for stem in missing_lbl:
        if stem.endswith("_600"):
            old_stem = stem[:-4] + "_256"
            if old_stem in lbls:
                target = lbl_dir / f"{stem}.txt"
                lbls[old_stem].rename(target)
                renamed += 1
    return renamed


def remap_labels(dataset_root: Path) -> dict[str, int]:
    stats = {"files_checked": 0, "files_updated": 0, "boxes_remapped": 0}
    for split in ("train", "val", "test"):
        lbl_dir = dataset_root / split / "labels"
        for lp in lbl_dir.glob("*.txt"):
            stats["files_checked"] += 1
            lines = lp.read_text(encoding="utf-8").splitlines()
            new_lines: list[str] = []
            changed = False
            expected_cid = expected_class_from_filename(lp.name)

            for line in lines:
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                cid = int(parts[0])
                # Only remap if it isn't already using the expected canonical ID
                if expected_cid is not None and cid != expected_cid:
                    new_cid = RAW_TO_FINAL_CLASS_ID[cid]
                    if new_cid != expected_cid:
                        raise ValueError(
                            f"Unexpected class ID {cid} in {lp} (expected {expected_cid} after remap, got {new_cid})"
                        )
                    parts[0] = str(new_cid)
                    changed = True
                    stats["boxes_remapped"] += 1
                new_lines.append(" ".join(parts))

            if changed:
                lp.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
                stats["files_updated"] += 1
    return stats


def verify_dataset(dataset_root: Path) -> None:
    for split in ("train", "val", "test"):
        img_dir = dataset_root / split / "images"
        lbl_dir = dataset_root / split / "labels"
        imgs = {p.stem for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
        lbls = {p.stem: p for p in lbl_dir.iterdir() if p.suffix.lower() == ".txt"}

        missing_lbl = imgs - set(lbls)
        orphan_lbl = set(lbls) - imgs
        cls_counts: Counter[int] = Counter()
        kw_mismatches = 0

        for stem, lp in lbls.items():
            expected_cid = expected_class_from_filename(lp.name)
            for line in lp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                cid = int(line.split()[0])
                cls_counts[cid] += 1
                if expected_cid is not None and cid != expected_cid:
                    kw_mismatches += 1

        print(
            f"[{split.upper()}] images={len(imgs)}, labels={len(lbls)}, "
            f"missing_labels={len(missing_lbl)}, orphan_labels={len(orphan_lbl)}, "
            f"class_mismatches={kw_mismatches}"
        )
        for cid in sorted(FINAL_CLASS_NAMES):
            print(f"  Class {cid} ({FINAL_CLASS_NAMES[cid]}): {cls_counts[cid]} boxes")

        if missing_lbl or orphan_lbl or kw_mismatches:
            raise RuntimeError(f"Verification failed for split '{split}'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and verify PCB-MDD-Curated dataset.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "dataset" / "PCB-MDD-Curated-temp",
        help="Path to the downloaded PCB-MDD-Curated directory.",
    )
    parser.add_argument("--verify-only", action="store_true", help="Only run verification without modifying files.")
    args = parser.parse_args()

    dataset_root = args.dataset_dir.resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")

    if not args.verify_only:
        renamed = fix_test_label_filenames(dataset_root)
        print(f"Renamed {renamed} mismatched test label files (*_256.txt -> *_600.txt).")
        stats = remap_labels(dataset_root)
        print(
            f"Checked {stats['files_checked']} label files; "
            f"updated {stats['files_updated']} files ({stats['boxes_remapped']} bounding boxes remapped)."
        )

    verify_dataset(dataset_root)
    print("Dataset verification PASSED.")


if __name__ == "__main__":
    main()
