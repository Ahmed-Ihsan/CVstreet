"""اختبارات معلومات موديل الحفر: قراءة نتائج التدريب والملف الوصفي وقائمة الملفات."""

import json

from model_info import available_models, metrics_from_results, pothole_model_info, write_meta

HEADER = ("epoch,time,train/box_loss,metrics/precision(B),metrics/recall(B),"
          "metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss\n")


def make_results(tmp_path, rows):
    path = tmp_path / "results.csv"
    path.write_text(HEADER + "".join(rows), encoding="utf-8")
    return path


def test_metrics_pick_best_epoch_by_fitness(tmp_path):
    path = make_results(tmp_path, [
        "1,10,2.0,0.30,0.30,0.20,0.10,2.0\n",
        "2,20,1.5,0.70,0.60,0.65,0.35,1.8\n",   # الأفضل
        "3,30,1.4,0.72,0.62,0.60,0.30,1.9\n",
    ])
    m = metrics_from_results(path)
    assert m["best_epoch"] == 2 and m["epochs"] == 3
    assert m["precision"] == 0.70 and m["map50"] == 0.65


def test_metrics_missing_or_empty_file(tmp_path):
    assert metrics_from_results(tmp_path / "none.csv") is None
    assert metrics_from_results(make_results(tmp_path, [])) is None


def test_write_meta_and_load_info(tmp_path):
    make_results(tmp_path, ["1,10,2.0,0.7,0.6,0.65,0.35,1.8\n"])
    model = tmp_path / "potholes.pt"
    model.write_bytes(b"x" * 2048)
    write_meta(model, tmp_path, base_model="yolo11s.pt", images={"train": 10, "val": 2})
    info = pothole_model_info(model)
    assert info["exists"] and info["meta"]["map50"] == 0.65
    assert info["meta"]["images"] == {"train": 10, "val": 2}
    assert json.loads((tmp_path / "potholes.meta.json").read_text(encoding="utf-8"))["base_model"] == "yolo11s.pt"


def test_info_for_missing_model(tmp_path):
    info = pothole_model_info("nope.pt", base_dir=tmp_path)
    assert info["exists"] is False and info["meta"] is None and info["size_mb"] is None


def test_info_survives_broken_meta(tmp_path):
    model = tmp_path / "potholes.pt"
    model.write_bytes(b"x")
    (tmp_path / "potholes.meta.json").write_text("{not json", encoding="utf-8")
    assert pothole_model_info(model)["meta"] is None


def test_available_models_excludes_base_models(tmp_path):
    for name in ("potholes.pt", "custom.pt", "yolo11n.pt", "yolo11s.pt"):
        (tmp_path / name).write_bytes(b"x")
    assert available_models(tmp_path) == ["custom.pt", "potholes.pt"]
    assert available_models(tmp_path, current="future.pt")[-1] == "future.pt"
