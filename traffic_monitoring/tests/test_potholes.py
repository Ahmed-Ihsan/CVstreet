"""اختبارات كشف الحفر: التسجيل مرة واحدة، والفصل عن فيديوهات المركبات، والنموذج المفقود."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from database import Database
from detector import PotholeDetection, PotholeDetector
from settings import load_config


def make_video(path, seconds=2, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(seconds * fps):
        writer.write(np.full((48, 64, 3), i * 5 % 255, np.uint8))
    writer.release()
    return path


class FakePotholeDetector:
    """حفرتان تبقيان في الإطار طوال الفيديو، وحفرة ثالثة بلا رقم تتبع بعد."""

    def __init__(self, *args, **kwargs):
        self.calls = 0

    def track(self, frame):
        self.calls += 1
        dets = [
            PotholeDetection(track_id=1, label="pothole", confidence=0.8, box=(5, 5, 20, 15)),
            PotholeDetection(track_id=2, label="pothole", confidence=0.6, box=(30, 20, 50, 40)),
        ]
        if self.calls == 1:
            dets.append(PotholeDetection(track_id=None, label="pothole", confidence=0.5, box=(1, 1, 4, 4)))
        return dets


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr("pothole_processor.PotholeDetector", FakePotholeDetector)
    cfg = load_config()
    cfg.update(database_path=str(tmp_path / "t.db"), snapshots_dir=str(tmp_path / "snaps"),
               heatmaps_dir=str(tmp_path / "heat"), enable_ocr=False, pothole_roi_top=0.0)
    return cfg


def test_each_pothole_logged_once(config, tmp_path):
    from pothole_processor import PotholeProcessor
    db = Database(config["database_path"])
    src = str(make_video(tmp_path / "clip.mp4"))
    stats = None
    for _, stats in PotholeProcessor(config, db, src).run():
        pass
    rows = db.get_potholes(stats["video_id"])
    assert len(rows) == 2
    assert sorted(rows["track_id"]) == [1, 2]
    assert stats["total"] == 2
    assert all(Path(p).exists() for p in rows["snapshot_path"])
    assert db.get_video(stats["video_id"])["task"] == "potholes"


def test_potholes_hidden_from_vehicle_views(config, tmp_path):
    from pothole_processor import PotholeProcessor
    db = Database(config["database_path"])
    src = str(make_video(tmp_path / "clip.mp4"))
    for _ in PotholeProcessor(config, db, src).run():
        pass
    assert db.list_videos().empty
    assert db.video_summaries().empty
    assert len(db.list_videos(task="potholes")) == 1
    assert db.overall_summary()["videos"] == 0


def test_missing_model_raises_arabic_error(tmp_path):
    with pytest.raises(RuntimeError, match="نموذج الحفر غير موجود"):
        PotholeDetector(str(tmp_path / "missing.pt"))


def test_migration_keeps_old_videos_as_vehicles(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE videos (id INTEGER PRIMARY KEY AUTOINCREMENT, file_name TEXT NOT NULL, "
                 "location TEXT, fps REAL, processed_at TEXT)")
    conn.execute("INSERT INTO videos (file_name, location, fps) VALUES ('old.mp4', 'x', 30)")
    conn.commit()
    conn.close()
    db = Database(path)
    assert len(db.list_videos()) == 1
    db.close()


def test_missing_model_does_not_create_video_row(config, tmp_path, monkeypatch):
    from pothole_processor import PotholeProcessor
    monkeypatch.setattr("pothole_processor.PotholeDetector", PotholeDetector)  # الكاشف الحقيقي
    config["pothole_model"] = str(tmp_path / "missing.pt")  # ملف غير موجود بالتأكيد
    db = Database(config["database_path"])
    src = str(make_video(tmp_path / "clip.mp4"))
    with pytest.raises(RuntimeError, match="نموذج الحفر غير موجود"):
        for _ in PotholeProcessor(config, db, src).run():
            pass
    assert db.list_videos(task="potholes").empty


def test_review_status_roundtrip_and_validation(tmp_path):
    db = Database(tmp_path / "t.db")
    vid = db.add_video("clip.mp4", "", 30, task="potholes")
    pid = db.add_pothole(vid, 1, "pothole", 0.7, 1.0, 30, "1,2,3,4")
    assert db.get_potholes(vid).loc[0, "status"] == "pending"
    db.set_pothole_status(pid, "confirmed")
    assert db.get_potholes(vid).loc[0, "status"] == "confirmed"
    with pytest.raises(ValueError):
        db.set_pothole_status(pid, "banana")


def test_migration_adds_status_to_old_potholes_table(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE potholes (id INTEGER PRIMARY KEY AUTOINCREMENT, video_id INTEGER NOT NULL, "
                 "track_id INTEGER, label TEXT, confidence REAL, time_sec REAL, frame_idx INTEGER, box TEXT, "
                 "snapshot_path TEXT)")
    conn.execute("INSERT INTO potholes (video_id, track_id) VALUES (1, 5)")
    conn.commit()
    conn.close()
    db = Database(path)
    assert db.conn.execute("SELECT status FROM potholes").fetchone()[0] == "pending"
    db.close()


class SkyAndRoadDetector:
    """حفرة في أعلى الصورة (سماء) وأخرى في أسفلها (طريق)."""

    def __init__(self, *args, **kwargs):
        pass

    def track(self, frame):
        return [
            PotholeDetection(track_id=1, label="pothole", confidence=0.9, box=(5, 2, 20, 10)),     # مركزها y=6
            PotholeDetection(track_id=2, label="pothole", confidence=0.9, box=(30, 30, 50, 44)),   # مركزها y=37
        ]


def test_roi_ignores_detections_in_the_sky(config, tmp_path, monkeypatch):
    from pothole_processor import PotholeProcessor
    monkeypatch.setattr("pothole_processor.PotholeDetector", SkyAndRoadDetector)
    config["pothole_roi_top"] = 0.4   # الفيديو 48 بكسل ارتفاعًا: الحدّ عند y=19
    db = Database(config["database_path"])
    src = str(make_video(tmp_path / "clip.mp4"))
    stats = None
    for _, stats in PotholeProcessor(config, db, src).run():
        pass
    assert list(db.get_potholes(stats["video_id"])["track_id"]) == [2]


def test_draw_roi_darkens_top_only():
    from pothole_processor import draw_roi
    frame = np.full((100, 100, 3), 200, np.uint8)
    draw_roi(frame, 40)
    assert frame[10, 50].max() < 200          # المنطقة العلوية معتّمة
    assert (frame[80, 50] == 200).all()       # الطريق لم يتغير
