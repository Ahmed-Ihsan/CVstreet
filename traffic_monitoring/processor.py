"""خط المعالجة الكامل: فيديو ← كشف وتتبع ← عدّ وسرعة وازدحام ← حفظ ← صورة معلَّمة."""

import time
from pathlib import Path

import cv2

from counter import LineCounter, congestion_level
from detector import VehicleDetector
from heatmap import CLASS_COLORS, TrafficHeatmap
from speed import SpeedEstimator

# الألوان بصيغة BGR (المستخدمة في OpenCV)
SPEEDING_COLOR = (0, 0, 255)
COUNT_LINE_COLOR = (0, 255, 255)
SPEED_LINE_COLOR = (255, 255, 0)


def open_source(source):
    """يقبل مسار ملف أو رابط كاميرا أو رقم كاميرا ويب ('0')."""
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    return cv2.VideoCapture(source)


def line_positions(config, frame_height):
    return {
        "count": int(config["count_line_y"] * frame_height),
        "a": int(config["speed_line_a_y"] * frame_height),
        "b": int(config["speed_line_b_y"] * frame_height),
    }


def draw_lines(frame, config):
    """يرسم خط العدّ وخطي السرعة على الإطار (يُستخدم أيضًا للمعاينة)."""
    h, w = frame.shape[:2]
    ys = line_positions(config, h)
    cv2.line(frame, (0, ys["a"]), (w, ys["a"]), SPEED_LINE_COLOR, 2)
    cv2.line(frame, (0, ys["b"]), (w, ys["b"]), SPEED_LINE_COLOR, 2)
    cv2.line(frame, (0, ys["count"]), (w, ys["count"]), COUNT_LINE_COLOR, 3)
    cv2.putText(frame, "A", (10, ys["a"] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, SPEED_LINE_COLOR, 2)
    cv2.putText(frame, "B", (10, ys["b"] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, SPEED_LINE_COLOR, 2)
    cv2.putText(frame, "COUNT", (10, ys["count"] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COUNT_LINE_COLOR, 2)
    return frame


def read_first_frame(source):
    cap = open_source(source)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


class PlateReader:
    """قراءة اللوحات (اختيارية). تُحمَّل EasyOCR فقط عند تفعيلها."""

    def __init__(self):
        import easyocr

        self.reader = easyocr.Reader(["ar", "en"], gpu=False)

    def read(self, image):
        results = self.reader.readtext(image, detail=0)
        text = " ".join(results).strip()
        return text or None


class TrafficProcessor:
    def __init__(self, config, db, source, location="", output_path=None,
                 max_seconds=None, source_url=None, display_name=None):
        self.config = config
        self.db = db
        self.source = source
        self.location = location
        self.output_path = output_path
        self.max_seconds = max_seconds        # None = الفيديو كاملًا
        self.source_url = source_url          # رابط يوتيوب الأصلي إن وُجد
        self.display_name = display_name or Path(str(source)).name
        self.snapshots_dir = Path(config["snapshots_dir"])
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.heatmaps_dir = Path(config["heatmaps_dir"])
        self.plate_reader = PlateReader() if config["enable_ocr"] else None

    def run(self):
        """مولّد: يُرجع (الإطار المعلَّم، الإحصائيات) لكل إطار تمت معالجته."""
        cfg = self.config
        cap = open_source(self.source)
        if not cap.isOpened():
            raise RuntimeError(f"تعذّر فتح مصدر الفيديو: {self.source}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1 or fps > 240:
            fps = 30.0
        total_frames = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ys = line_positions(cfg, height)

        writer = None
        if self.output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(self.output_path), fourcc, fps, (width, height))

        video_id = self.db.add_video(self.display_name, self.location, fps, self.source_url)
        detector = VehicleDetector(cfg["model"], cfg["confidence"], cfg["device"])
        counter = LineCounter(ys["count"])
        speed = SpeedEstimator(ys["a"], ys["b"], cfg["distance_m"], fps)
        heatmap = TrafficHeatmap((height, width))
        background, last_time_sec = None, 0.0

        row_ids = {}        # track_id -> رقم الصف في قاعدة البيانات
        pending_speed = {}  # سرعات حُسبت قبل أن تُعدّ المركبة
        speeding_ids = set()
        last_congestion_sec = -1
        level, n_visible = "light", 0
        processed, started = 0, time.time()
        frame_idx = -1

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if cfg["frame_skip"] > 1 and frame_idx % cfg["frame_skip"]:
                    continue

                time_sec = frame_idx / fps
                if self.max_seconds and time_sec > self.max_seconds:
                    break
                if background is None:
                    background = frame.copy()
                last_time_sec = time_sec
                detections = detector.track(frame)

                for det in detections:
                    x1, _, x2, y2 = det.box
                    heatmap.add(det.track_id, det.class_name, ((x1 + x2) / 2, y2))
                    _, cy = det.center
                    direction = counter.update(det.track_id, cy, det.class_name)
                    if direction:
                        row_ids[det.track_id] = self.db.add_vehicle(
                            video_id, det.track_id, det.class_name, direction, round(time_sec, 2)
                        )
                        if det.track_id in pending_speed:
                            self._save_speed(det, frame, video_id, row_ids, pending_speed.pop(det.track_id), speeding_ids)

                    kmh = speed.update(det.track_id, cy, frame_idx)
                    if kmh is not None:
                        if det.track_id in row_ids:
                            self._save_speed(det, frame, video_id, row_ids, kmh, speeding_ids)
                        else:
                            pending_speed[det.track_id] = kmh

                n_visible = len(detections)
                level = congestion_level(n_visible, cfg["congestion_light_max"], cfg["congestion_medium_max"])
                if int(time_sec) != last_congestion_sec:
                    last_congestion_sec = int(time_sec)
                    self.db.add_congestion(video_id, last_congestion_sec, n_visible, level)

                annotated = self._annotate(frame, detections, speed.speeds, speeding_ids, counter, level, n_visible)
                if writer:
                    writer.write(annotated)

                processed += 1
                elapsed = time.time() - started
                yield annotated, {
                    "video_id": video_id,
                    "frame_idx": frame_idx,
                    "total_frames": total_frames,
                    "total": counter.total,
                    "by_type": dict(counter.by_type),
                    "speeding": len(speeding_ids),
                    "congestion": level,
                    "visible": n_visible,
                    "processing_fps": processed / elapsed if elapsed > 0 else 0.0,
                }
        finally:
            cap.release()
            if writer:
                writer.release()
            self._save_summary(video_id, heatmap, background, last_time_sec)

    def _save_summary(self, video_id, heatmap, background, duration_sec):
        """يحفظ مدة الفيديو وصورتي الكثافة والمسارات (حتى لو أُوقف التحليل مبكرًا)."""
        self.db.set_video_duration(video_id, round(duration_sec, 2))
        if background is None:
            return
        try:
            self.heatmaps_dir.mkdir(parents=True, exist_ok=True)
            heat_path = str(self.heatmaps_dir / f"v{video_id}_heat.png")
            paths_path = str(self.heatmaps_dir / f"v{video_id}_paths.png")
            cv2.imwrite(heat_path, heatmap.render_heatmap(background))
            cv2.imwrite(paths_path, heatmap.render_paths(background))
            self.db.set_video_images(video_id, heat_path, paths_path)
        except Exception as err:
            print(f"تعذّر حفظ خريطة الكثافة: {err}")

    def _save_speed(self, det, frame, video_id, row_ids, kmh, speeding_ids):
        is_speeding = kmh > self.config["speed_limit_kmh"]
        snapshot_path, plate_text = None, None
        if is_speeding:
            speeding_ids.add(det.track_id)
            crop = self._crop(frame, det.box)
            if self.config["save_snapshots"] and crop is not None:
                snapshot_path = str(self.snapshots_dir / f"v{video_id}_t{det.track_id}.jpg")
                cv2.imwrite(snapshot_path, crop)
            if self.plate_reader and crop is not None:
                plate_text = self.plate_reader.read(crop)
        self.db.set_speed(row_ids[det.track_id], round(kmh, 1), is_speeding, snapshot_path, plate_text)

    @staticmethod
    def _crop(frame, box, pad=10):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        x1, y1 = max(x1 - pad, 0), max(y1 - pad, 0)
        x2, y2 = min(x2 + pad, w), min(y2 + pad, h)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2].copy()

    def _annotate(self, frame, detections, speeds, speeding_ids, counter, level, n_visible):
        out = draw_lines(frame.copy(), self.config)

        for det in detections:
            x1, y1, x2, y2 = det.box
            color = SPEEDING_COLOR if det.track_id in speeding_ids else CLASS_COLORS.get(det.class_name, (255, 255, 255))
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label = f"#{det.track_id} {det.class_name}"
            if det.track_id in speeds:
                label += f" {speeds[det.track_id]:.0f} km/h"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(out, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        lines = [f"Total: {counter.total}"]
        lines += [f"{name}: {n}" for name, n in sorted(counter.by_type.items())]
        lines += [f"Speeding: {len(speeding_ids)}", f"Congestion: {level} ({n_visible})"]
        panel_h = 28 * len(lines) + 12
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (260, panel_h), (0, 0, 0), -1)
        out = cv2.addWeighted(overlay, 0.55, out, 0.45, 0)
        for i, text in enumerate(lines):
            cv2.putText(out, text, (12, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return out
