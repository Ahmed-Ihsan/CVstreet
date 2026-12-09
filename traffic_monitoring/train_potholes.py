"""تدريب موديل YOLO لكشف الحفر، ثم نسخ أفضل وزن إلى الاسم الذي يستخدمه التطبيق.

أمثلة:
    python train_potholes.py                                  # الإعدادات الافتراضية
    python train_potholes.py --model yolo11s.pt --epochs 150 --device 0
"""

import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

from model_info import write_meta

BASE_DIR = Path(__file__).parent


def count_images(data_yaml):
    """عدد صور التدريب والتحقق من ملف البيانات (للعرض في الواجهة)."""
    try:
        cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
        root = Path(cfg["path"])
        root = root if root.is_absolute() else BASE_DIR / root
        return {split: len(list((root / cfg[split]).glob("*"))) for split in ("train", "val")}
    except (OSError, KeyError, TypeError, ValueError):
        return {}


def main():
    parser = argparse.ArgumentParser(description="تدريب موديل كشف الحفر")
    parser.add_argument("--data", default=str(BASE_DIR / "training" / "potholes.yaml"), help="ملف بيانات YAML")
    parser.add_argument("--model", default="yolo11n.pt", help="الموديل الأساسي للتدريب (n أسرع، s أدق)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="مثال: 0 لكرت NVIDIA، cpu للمعالج")
    parser.add_argument("--output", default=str(BASE_DIR / "potholes.pt"),
                        help="اسم ملف الموديل النهائي (يجب أن يطابق pothole_model في config.yaml)")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, project=str(BASE_DIR / "runs"), name="potholes", exist_ok=True)

    best = Path(model.trainer.best)
    shutil.copyfile(best, args.output)
    meta = write_meta(args.output, model.trainer.save_dir, base_model=args.model, images=count_images(args.data))
    print(f"\nتم حفظ الموديل: {args.output}")
    if meta:
        print(f"mAP50={meta['map50']:.3f}  precision={meta['precision']:.3f}  recall={meta['recall']:.3f}")


if __name__ == "__main__":
    main()
