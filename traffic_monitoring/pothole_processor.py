"""خط معالجة الحفر: فيديو ← كشف وتتبع ← تسجيل كل حفرة مرة واحدة ← صورة معلَّمة."""

import time
from pathlib import Path

import cv2
import numpy as np

from detector import PotholeDetector
from processor import open_source

POTHOLE_COLOR = (0, 140, 255)  # برتقالي (BGR)


def draw_roi(frame, roi_y):
    """يعتّم المنطقة العلوية المستبعدة ويرسم حدّها، ويُستخدم أيضًا في معاينة الإعدادات."""
    h, w = frame.shape[:2]
    roi_y = max(0, min(int(roi_y), h))
    if roi_y == 0:
        return frame
    shade = frame[:roi_y].copy()
    frame[:roi_y] = cv2.addWeighted(shade, 0.45, np.zeros_like(shade), 0.55, 0)
    for x in range(0, w, 24):  # خط متقطع
        cv2.line(frame, (x, roi_y), (min(x + 12, w), roi_y), POTHOLE_COLOR, 2)
    return frame


class PotholeProcessor:
    def __init__(self, config, db, source, location="", output_path=None,
                 max_seconds=None, source_url=None, display_name=None):
        self.config = config
        self.db = db
        self.source = source
        self.location = location
        self.output_path = output_path
        self.max_seconds = max_seconds
        self.source_url = source_url
        self.display_name = display_name or Path(str(source)).name
        self.snapshots_dir = Path(config["snapshots_dir"])
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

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

        writer = None
        if self.output_path:
            writer = cv2.VideoWriter(str(self.output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

        detector = PotholeDetector(cfg["pothole_model"], cfg["pothole_confidence"], cfg["device"])  # قبل تسجيل الفيديو
        video_id = self.db.add_video(self.display_name, self.location, fps, self.source_url, task="potholes")
        roi_y = int(cfg.get("pothole_roi_top", 0.0) * height)  # فوقه سماء وأشجار: لا كشف هناك
        logged = set()  # أرقام تتبع الحفر المسجَّلة، لتُسجَّل كل حفرة مرة واحدة
        n_visible = 0
        last_time_sec = 0.0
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
                last_time_sec = time_sec

                detections = [d for d in detector.track(frame) if (d.box[1] + d.box[3]) / 2 >= roi_y]
                for det in detections:
                    if det.track_id is None or det.track_id in logged:
                        continue
                    logged.add(det.track_id)
                    snapshot = None
                    crop = self._crop(frame, det.box)
                    if cfg["save_snapshots"] and crop is not None:
                        snapshot = str(self.snapshots_dir / f"v{video_id}_pothole{det.track_id}.jpg")
                        cv2.imwrite(snapshot, crop)
                    self.db.add_pothole(video_id, det.track_id, det.label, round(det.confidence, 3),
                                        round(time_sec, 2), frame_idx, ",".join(map(str, det.box)), snapshot)

                n_visible = len(detections)
                annotated = self._annotate(frame, detections, len(logged), roi_y)
                if writer:
                    writer.write(annotated)

                processed += 1
                elapsed = time.time() - started
                yield annotated, {
                    "video_id": video_id,
                    "frame_idx": frame_idx,
                    "total_frames": total_frames,
                    "total": len(logged),
                    "visible": n_visible,
                    "processing_fps": processed / elapsed if elapsed > 0 else 0.0,
                }
        finally:
            cap.release()
            if writer:
                writer.release()
            self.db.set_video_duration(video_id, round(last_time_sec, 2))

    @staticmethod
    def _crop(frame, box):
        """لقطة الحفرة مع محيطها من الطريق (ثلث حجمها على الأقل) ليسهل الحكم عليها عند المراجعة."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        pad = max(24, int(0.35 * max(x2 - x1, y2 - y1)))
        x1, y1 = max(x1 - pad, 0), max(y1 - pad, 0)
        x2, y2 = min(x2 + pad, w), min(y2 + pad, h)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2].copy()

    @staticmethod
    def _annotate(frame, detections, total, roi_y=0):
        out = frame.copy()
        if roi_y > 0:
            draw_roi(out, roi_y)
        for det in detections:
            x1, y1, x2, y2 = det.box
            cv2.rectangle(out, (x1, y1), (x2, y2), POTHOLE_COLOR, 2)
            label = f"{det.label} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 6, y1), POTHOLE_COLOR, -1)
            cv2.putText(out, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (260, 52), (0, 0, 0), -1)
        out = cv2.addWeighted(overlay, 0.55, out, 0.45, 0)
        cv2.putText(out, f"Potholes: {total}", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return out
