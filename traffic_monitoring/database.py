"""حفظ النتائج في قاعدة بيانات SQLite وقراءتها."""

import sqlite3
from datetime import datetime

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_name TEXT NOT NULL,
    location TEXT,
    fps REAL,
    processed_at TEXT,
    source_url TEXT,
    duration_sec REAL,
    heatmap_path TEXT,
    paths_path TEXT
);
CREATE TABLE IF NOT EXISTS vehicles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL REFERENCES videos(id),
    track_id INTEGER NOT NULL,
    vehicle_type TEXT,
    direction TEXT,
    speed_kmh REAL,
    is_speeding INTEGER DEFAULT 0,
    time_sec REAL,
    snapshot_path TEXT,
    plate_text TEXT
);
CREATE TABLE IF NOT EXISTS potholes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL REFERENCES videos(id),
    track_id INTEGER,
    label TEXT,
    confidence REAL,
    time_sec REAL,
    frame_idx INTEGER,
    box TEXT,
    snapshot_path TEXT,
    status TEXT DEFAULT 'pending'
);
CREATE TABLE IF NOT EXISTS congestion (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL REFERENCES videos(id),
    time_sec REAL,
    vehicle_count INTEGER,
    level TEXT
);
"""

POTHOLE_STATUSES = ("pending", "confirmed", "rejected")  # بانتظار المراجعة، مؤكدة، مرفوضة

# أعمدة أُضيفت لاحقًا؛ تُضاف تلقائيًا إلى قواعد البيانات القديمة
NEW_VIDEO_COLUMNS = {"source_url": "TEXT", "duration_sec": "REAL", "heatmap_path": "TEXT", "paths_path": "TEXT",
                     "task": "TEXT"}  # task: NULL = فيديو مركبات (القديمة)


class Database:
    def __init__(self, path="traffic.db"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.executescript(SCHEMA)
        self._migrate()
        self.conn.commit()

    def _migrate(self):
        existing = {row[1] for row in self.conn.execute("PRAGMA table_info(videos)")}
        for name, sql_type in NEW_VIDEO_COLUMNS.items():
            if name not in existing:
                self.conn.execute(f"ALTER TABLE videos ADD COLUMN {name} {sql_type}")
        pothole_cols = {row[1] for row in self.conn.execute("PRAGMA table_info(potholes)")}
        if "status" not in pothole_cols:
            self.conn.execute("ALTER TABLE potholes ADD COLUMN status TEXT DEFAULT 'pending'")

    def add_video(self, file_name, location, fps, source_url=None, task="vehicles"):
        cur = self.conn.execute(
            "INSERT INTO videos (file_name, location, fps, processed_at, source_url, task) VALUES (?, ?, ?, ?, ?, ?)",
            (file_name, location, fps, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), source_url, task),
        )
        self.conn.commit()
        return cur.lastrowid

    def set_video_images(self, video_id, heatmap_path, paths_path):
        self.conn.execute(
            "UPDATE videos SET heatmap_path = ?, paths_path = ? WHERE id = ?", (heatmap_path, paths_path, video_id)
        )
        self.conn.commit()

    def set_video_duration(self, video_id, duration_sec):
        self.conn.execute("UPDATE videos SET duration_sec = ? WHERE id = ?", (duration_sec, video_id))
        self.conn.commit()

    def get_video(self, video_id):
        cur = self.conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return dict(zip([c[0] for c in cur.description], row))

    def add_vehicle(self, video_id, track_id, vehicle_type, direction, time_sec):
        cur = self.conn.execute(
            "INSERT INTO vehicles (video_id, track_id, vehicle_type, direction, time_sec) "
            "VALUES (?, ?, ?, ?, ?)",
            (video_id, track_id, vehicle_type, direction, time_sec),
        )
        self.conn.commit()
        return cur.lastrowid

    def add_pothole(self, video_id, track_id, label, confidence, time_sec, frame_idx, box, snapshot_path=None):
        cur = self.conn.execute(
            "INSERT INTO potholes (video_id, track_id, label, confidence, time_sec, frame_idx, box, snapshot_path) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (video_id, track_id, label, confidence, time_sec, frame_idx, box, snapshot_path),
        )
        self.conn.commit()
        return cur.lastrowid

    def set_pothole_status(self, pothole_id, status):
        if status not in POTHOLE_STATUSES:
            raise ValueError(f"حالة غير معروفة: {status}")
        self.conn.execute("UPDATE potholes SET status = ? WHERE id = ?", (status, int(pothole_id)))
        self.conn.commit()

    def get_potholes(self, video_id=None):
        """كل الحفر المسجَّلة، أو حفر فيديو واحد، مع اسم الفيديو والموقع."""
        if video_id is None:
            return pd.read_sql_query(
                "SELECT p.*, vid.file_name, vid.location FROM potholes p "
                "JOIN videos vid ON vid.id = p.video_id ORDER BY p.id DESC", self.conn)
        return pd.read_sql_query(
            "SELECT p.*, vid.file_name, vid.location FROM potholes p "
            "JOIN videos vid ON vid.id = p.video_id WHERE p.video_id = ? ORDER BY p.time_sec",
            self.conn, params=(video_id,))

    def set_speed(self, row_id, speed_kmh, is_speeding, snapshot_path=None, plate_text=None):
        self.conn.execute(
            "UPDATE vehicles SET speed_kmh = ?, is_speeding = ?, snapshot_path = ?, plate_text = ? "
            "WHERE id = ?",
            (speed_kmh, int(is_speeding), snapshot_path, plate_text, row_id),
        )
        self.conn.commit()

    def add_congestion(self, video_id, time_sec, vehicle_count, level):
        self.conn.execute(
            "INSERT INTO congestion (video_id, time_sec, vehicle_count, level) VALUES (?, ?, ?, ?)",
            (video_id, time_sec, vehicle_count, level),
        )
        self.conn.commit()

    def list_videos(self, task="vehicles"):
        return pd.read_sql_query(
            "SELECT * FROM videos WHERE COALESCE(task, 'vehicles') = ? ORDER BY id DESC", self.conn, params=(task,))

    def get_vehicles(self, video_id):
        return pd.read_sql_query(
            "SELECT * FROM vehicles WHERE video_id = ? ORDER BY time_sec", self.conn, params=(video_id,)
        )

    def get_congestion(self, video_id):
        return pd.read_sql_query(
            "SELECT * FROM congestion WHERE video_id = ? ORDER BY time_sec", self.conn, params=(video_id,)
        )

    def get_speeding(self):
        return pd.read_sql_query(
            "SELECT v.*, vid.file_name, vid.location FROM vehicles v "
            "JOIN videos vid ON vid.id = v.video_id "
            "WHERE v.is_speeding = 1 ORDER BY v.id DESC",
            self.conn,
        )

    def video_summaries(self, task="vehicles"):
        """صف لكل فيديو مع إجمالي المركبات والسرعات وأقصى ازدحام (يشمل الفيديوهات بلا مركبات)."""
        return pd.read_sql_query(
            """
            SELECT vid.id, vid.file_name, vid.location, vid.source_url, vid.processed_at,
                   vid.duration_sec, vid.heatmap_path, vid.paths_path,
                   (SELECT COUNT(*) FROM vehicles v WHERE v.video_id = vid.id) AS total,
                   (SELECT AVG(speed_kmh) FROM vehicles v WHERE v.video_id = vid.id) AS avg_speed,
                   (SELECT MAX(speed_kmh) FROM vehicles v WHERE v.video_id = vid.id) AS max_speed,
                   (SELECT COALESCE(SUM(is_speeding), 0) FROM vehicles v WHERE v.video_id = vid.id) AS speeding,
                   (SELECT COALESCE(MAX(vehicle_count), 0) FROM congestion c WHERE c.video_id = vid.id) AS peak_visible
            FROM videos vid WHERE COALESCE(vid.task, 'vehicles') = ? ORDER BY vid.id DESC
            """,
            self.conn, params=(task,),
        )

    def overall_summary(self):
        videos = self.conn.execute("SELECT COUNT(*) FROM videos WHERE COALESCE(task, 'vehicles') = 'vehicles'").fetchone()[0]
        vehicles, avg_speed, speeding = self.conn.execute(
            "SELECT COUNT(*), AVG(speed_kmh), COALESCE(SUM(is_speeding), 0) FROM vehicles"
        ).fetchone()
        return {
            "videos": int(videos),
            "vehicles": int(vehicles),
            "avg_speed": float(avg_speed) if avg_speed is not None else None,
            "speeding": int(speeding),
            "speeding_pct": 100.0 * speeding / vehicles if vehicles else 0.0,
        }

    def type_counts(self):
        return pd.read_sql_query(
            "SELECT vehicle_type, COUNT(*) AS count FROM vehicles GROUP BY vehicle_type ORDER BY count DESC",
            self.conn,
        )

    def close(self):
        self.conn.close()
