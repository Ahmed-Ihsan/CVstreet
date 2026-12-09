"""اختبارات منطق العدّ والسرعة والازدحام (لا تحتاج YOLO أو فيديو).

التشغيل:  pytest
"""

import pytest

from counter import LineCounter, congestion_level, crossed
from database import Database
from speed import SpeedEstimator, compute_speed_kmh


def test_crossed_directions():
    assert crossed(90, 110, 100) == "down"
    assert crossed(110, 90, 100) == "up"
    assert crossed(80, 95, 100) is None


def test_vehicle_counted_once():
    counter = LineCounter(line_y=100)
    assert counter.update(1, 90, "car") is None      # أول ظهور
    assert counter.update(1, 105, "car") == "down"   # عبر الخط
    assert counter.update(1, 95, "car") is None      # رجع للخلف: لا يُعدّ ثانية
    assert counter.update(1, 110, "car") is None
    assert counter.total == 1
    assert counter.by_type["car"] == 1


def test_counts_by_type_and_direction():
    counter = LineCounter(line_y=100)
    for track_id, (y0, y1), kind in [(1, (90, 110), "car"), (2, (120, 80), "bus"), (3, (95, 101), "car")]:
        counter.update(track_id, y0, kind)
        counter.update(track_id, y1, kind)
    assert counter.total == 3
    assert counter.by_type == {"car": 2, "bus": 1}
    assert counter.by_direction == {"down": 2, "up": 1}


def test_speed_formula():
    # 20 متر في ثانية واحدة = 72 كم/س
    assert compute_speed_kmh(20, frames_between=30, fps=30) == pytest.approx(72.0)
    assert compute_speed_kmh(20, frames_between=0, fps=30) is None


@pytest.mark.parametrize("ys", [[90, 110, 150, 210], [210, 150, 110, 90]])
def test_speed_estimator_both_directions(ys):
    est = SpeedEstimator(line_a_y=100, line_b_y=200, distance_m=20, fps=30)
    frames = [0, 1, 15, 31]  # يعبر A عند الإطار 1 و B عند الإطار 31
    results = [est.update(7, y, f) for y, f in zip(ys, frames)]
    assert results[:3] == [None, None, None]
    assert results[3] == pytest.approx(72.0)
    assert est.update(7, 220, 40) is None  # السرعة تُحسب مرة واحدة فقط


def test_congestion_levels():
    assert congestion_level(3) == "light"
    assert congestion_level(10) == "light"
    assert congestion_level(11) == "medium"
    assert congestion_level(26) == "heavy"


def test_database_roundtrip(tmp_path):
    db = Database(tmp_path / "test.db")
    video_id = db.add_video("clip.mp4", "test", 30)
    row = db.add_vehicle(video_id, 5, "car", "down", 1.5)
    db.set_speed(row, 85.0, True, "snap.jpg")
    db.add_congestion(video_id, 1, 4, "light")

    vehicles = db.get_vehicles(video_id)
    assert len(vehicles) == 1
    assert vehicles.loc[0, "speed_kmh"] == 85.0
    assert len(db.get_speeding()) == 1
    assert len(db.get_congestion(video_id)) == 1
    db.close()


import sqlite3


def test_migration_adds_columns_to_old_db(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE videos (id INTEGER PRIMARY KEY AUTOINCREMENT, file_name TEXT NOT NULL, "
                 "location TEXT, fps REAL, processed_at TEXT)")
    conn.execute("INSERT INTO videos (file_name) VALUES ('old.mp4')")
    conn.commit()
    conn.close()
    db = Database(path)
    cols = {r[1] for r in db.conn.execute("PRAGMA table_info(videos)")}
    assert {"source_url", "duration_sec", "heatmap_path", "paths_path"} <= cols
    assert db.list_videos().loc[0, "file_name"] == "old.mp4"
    db.close()


def test_video_summaries_includes_empty_video(tmp_path):
    db = Database(tmp_path / "t.db")
    a = db.add_video("a.mp4", "loc", 30, source_url="https://youtu.be/abc")
    b = db.add_video("b.mp4", "", 30)
    r1 = db.add_vehicle(a, 1, "car", "down", 1.0)
    db.set_speed(r1, 50.0, False)
    r2 = db.add_vehicle(a, 2, "bus", "up", 2.0)
    db.set_speed(r2, 90.0, True)
    db.add_vehicle(a, 3, "car", "down", 3.0)  # بدون سرعة
    db.add_congestion(a, 0, 4, "light")
    db.add_congestion(a, 1, 7, "light")
    db.set_video_duration(a, 65.0)
    db.set_video_images(a, "h.png", "p.png")

    s = db.video_summaries().set_index("id")
    assert s.loc[a, "total"] == 3
    assert s.loc[a, "avg_speed"] == pytest.approx(70.0)
    assert s.loc[a, "max_speed"] == 90.0
    assert s.loc[a, "speeding"] == 1
    assert s.loc[a, "peak_visible"] == 7
    assert s.loc[a, "duration_sec"] == 65.0
    assert s.loc[a, "heatmap_path"] == "h.png"
    assert s.loc[a, "source_url"] == "https://youtu.be/abc"
    assert s.loc[b, "total"] == 0 and s.loc[b, "speeding"] == 0
    assert db.get_video(a)["paths_path"] == "p.png"

    tc = db.type_counts().set_index("vehicle_type")["count"]
    assert tc["car"] == 2 and tc["bus"] == 1

    o = db.overall_summary()
    assert o == {"videos": 2, "vehicles": 3, "avg_speed": pytest.approx(70.0),
                 "speeding": 1, "speeding_pct": pytest.approx(100 / 3)}
    db.close()


def test_overall_summary_empty_db(tmp_path):
    db = Database(tmp_path / "e.db")
    assert db.overall_summary() == {"videos": 0, "vehicles": 0, "avg_speed": None,
                                    "speeding": 0, "speeding_pct": 0.0}
    assert db.video_summaries().empty
    db.close()
