"""اختبارات خط المعالجة بفيديو صناعي وكاشف وهمي (لا تحتاج YOLO)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from database import Database
from detector import Detection
from settings import load_config


def make_video(path, seconds=3, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(seconds * fps):
        writer.write(np.full((48, 64, 3), i * 5 % 255, np.uint8))
    writer.release()
    return path


class FakeDetector:
    def __init__(self, *args, **kwargs):
        self.y = 0

    def track(self, frame):
        self.y += 1
        return [Detection(track_id=1, class_name="car", confidence=0.9, box=(10, self.y, 20, self.y + 5))]


class EmptyDetector(FakeDetector):
    def track(self, frame):
        return []


@pytest.fixture
def setup(tmp_path, monkeypatch):
    def _setup(detector=FakeDetector):
        monkeypatch.setattr("processor.VehicleDetector", detector)
        config = load_config()
        config.update(database_path=str(tmp_path / "t.db"), snapshots_dir=str(tmp_path / "snaps"),
                      heatmaps_dir=str(tmp_path / "heat"), enable_ocr=False)
        db = Database(config["database_path"])
        return config, db, str(make_video(tmp_path / "clip.mp4"))
    return _setup


def run_all(proc):
    stats = None
    for _, stats in proc.run():
        pass
    return stats


def test_processor_writes_images_and_duration(setup):
    from processor import TrafficProcessor
    config, db, src = setup()
    stats = run_all(TrafficProcessor(config, db, src))
    v = db.get_video(stats["video_id"])
    assert Path(v["heatmap_path"]).exists() and Path(v["paths_path"]).exists()
    assert v["heatmap_path"].endswith(f"v{stats['video_id']}_heat.png")
    assert v["duration_sec"] == pytest.approx(2.9, abs=0.11)


def test_processor_writes_images_without_detections(setup):
    from processor import TrafficProcessor
    config, db, src = setup(EmptyDetector)
    stats = run_all(TrafficProcessor(config, db, src))
    v = db.get_video(stats["video_id"])
    assert Path(v["heatmap_path"]).exists() and Path(v["paths_path"]).exists()


def test_processor_max_seconds_stops_early(setup):
    from processor import TrafficProcessor
    config, db, src = setup()
    stats = run_all(TrafficProcessor(config, db, src, max_seconds=1))
    assert stats["frame_idx"] <= 10
    assert db.get_video(stats["video_id"])["duration_sec"] <= 1.0


def test_processor_saves_on_early_close(setup):
    from processor import TrafficProcessor
    config, db, src = setup()
    gen = TrafficProcessor(config, db, src).run()
    next(gen)
    _, stats = next(gen)
    gen.close()
    v = db.get_video(stats["video_id"])
    assert Path(v["heatmap_path"]).exists()
    assert v["duration_sec"] == pytest.approx(0.1)


def test_processor_stores_source_url_and_display_name(setup):
    from processor import TrafficProcessor
    config, db, src = setup()
    stats = run_all(TrafficProcessor(config, db, src, source_url="https://youtu.be/x", display_name="My Title"))
    v = db.get_video(stats["video_id"])
    assert v["source_url"] == "https://youtu.be/x"
    assert v["file_name"] == "My Title"
