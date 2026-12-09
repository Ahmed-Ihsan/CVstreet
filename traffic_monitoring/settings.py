"""تحميل الإعدادات من config.yaml وحفظها."""

from pathlib import Path

import yaml

DEFAULTS = {
    "task": "vehicles",            # vehicles | potholes
    "model": "yolo11n.pt",
    "pothole_model": "potholes.pt",
    "pothole_confidence": 0.4,
    "pothole_roi_top": 0.3,        # تجاهل أعلى هذه النسبة من الصورة (السماء والأشجار)
    "confidence": 0.35,
    "device": None,
    "count_line_y": 0.60,
    "speed_line_a_y": 0.45,
    "speed_line_b_y": 0.75,
    "distance_m": 20.0,
    "speed_limit_kmh": 60,
    "congestion_light_max": 10,
    "congestion_medium_max": 25,
    "frame_skip": 1,
    "save_snapshots": True,
    "enable_ocr": False,
    "database_path": "traffic.db",
    "snapshots_dir": "snapshots",
    "heatmaps_dir": "heatmaps",
}

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config(path=CONFIG_PATH):
    """يقرأ الإعدادات ويكمل أي قيمة ناقصة من القيم الافتراضية."""
    config = dict(DEFAULTS)
    path = Path(path)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            config.update(yaml.safe_load(f) or {})
    return config


def save_config(config, path=CONFIG_PATH):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
