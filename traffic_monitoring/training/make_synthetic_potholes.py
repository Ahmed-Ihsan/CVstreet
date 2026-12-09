"""ينشئ بيانات تجريبية صغيرة لاختبار خط التدريب فقط: طريق رمادي وحفر داكنة بحواف عشوائية.

ليست بيانات حقيقية، ولن ينتج عنها موديل صالح للاستخدام على طرق فعلية.
    python training/make_synthetic_potholes.py --train 40 --val 10
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
W, H = 640, 480


def make_image(rng):
    img = np.full((H, W, 3), 120, np.uint8)
    img += rng.integers(-15, 15, (H, W, 3), dtype=np.int16).astype(np.uint8)  # ضجيج الإسفلت
    labels = []
    for _ in range(rng.integers(1, 4)):
        cx, cy = rng.integers(80, W - 80), rng.integers(80, H - 80)
        rx, ry = rng.integers(20, 55), rng.integers(12, 35)
        cv2.ellipse(img, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, (35, 35, 35), -1)
        x1, y1, x2, y2 = cx - rx, cy - ry, cx + rx, cy + ry
        labels.append(f"0 {cx / W:.6f} {cy / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    return img, labels


def write_split(root, split, count, rng):
    img_dir, lbl_dir = root / "images" / split, root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        img, labels = make_image(rng)
        cv2.imwrite(str(img_dir / f"synth_{i:03d}.jpg"), img)
        (lbl_dir / f"synth_{i:03d}.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=40)
    parser.add_argument("--val", type=int, default=10)
    parser.add_argument("--out", default=str(BASE_DIR / "datasets" / "potholes"))
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    root = Path(args.out)
    write_split(root, "train", args.train, rng)
    write_split(root, "val", args.val, rng)
    print(f"أُنشئت {args.train} صورة تدريب و{args.val} صورة تحقق في {root}")


if __name__ == "__main__":
    main()
