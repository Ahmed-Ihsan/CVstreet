"""معلومات موديل الحفر لعرضها في الواجهة: الملف وقياسات التدريب.

القياسات تُقرأ من ملف potholes.meta.json المجاور للموديل، ويكتبه train_potholes.py بعد كل تدريب.
"""

import csv
import json
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).parent
METRIC_COLUMNS = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "map50": "metrics/mAP50(B)",
    "map5095": "metrics/mAP50-95(B)",
}


def metrics_from_results(csv_path):
    """أفضل دورة في results.csv (بمعيار Ultralytics: 0.1×mAP50 + 0.9×mAP50-95) أو None."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return None
    with open(csv_path, encoding="utf-8") as f:
        rows = [{k.strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]
    rows = [r for r in rows if r.get(METRIC_COLUMNS["map50"])]
    if not rows:
        return None

    def fitness(row):
        return 0.1 * float(row[METRIC_COLUMNS["map50"]]) + 0.9 * float(row[METRIC_COLUMNS["map5095"]])

    best = max(rows, key=fitness)
    return {"epochs": len(rows), "best_epoch": int(float(best["epoch"])),
            **{name: float(best[col]) for name, col in METRIC_COLUMNS.items()}}


def meta_path(model_path):
    return Path(model_path).with_suffix(".meta.json")


def write_meta(model_path, run_dir, base_model=None, images=None):
    """يكتب قياسات التدريب بجوار الموديل. يُرجع القاموس المكتوب أو None إن لم توجد نتائج."""
    metrics = metrics_from_results(Path(run_dir) / "results.csv")
    if metrics is None:
        return None
    meta = {**metrics, "base_model": base_model, "images": images or {},
            "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M")}
    meta_path(model_path).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def pothole_model_info(model_path, base_dir=BASE_DIR):
    """حالة الموديل للواجهة: هل الملف موجود، حجمه، تاريخه، وقياسات تدريبه إن توفرت."""
    path = Path(model_path)
    if not path.is_absolute():
        path = Path(base_dir) / path
    info = {"name": path.name, "exists": path.exists(), "size_mb": None, "modified": None, "meta": None}
    if info["exists"]:
        stat = path.stat()
        info["size_mb"] = stat.st_size / (1024 * 1024)
        info["modified"] = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
        meta_file = meta_path(path)
        if meta_file.exists():
            try:
                info["meta"] = json.loads(meta_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                info["meta"] = None
    return info


def available_models(base_dir=BASE_DIR, current=None):
    """ملفات .pt في مجلد المشروع عدا النماذج الأساسية (yolo*)، مع الموديل الحالي دائمًا."""
    names = [p.name for p in sorted(Path(base_dir).glob("*.pt")) if not p.name.startswith("yolo")]
    if current and Path(current).name not in names:
        names.append(Path(current).name)
    return names
