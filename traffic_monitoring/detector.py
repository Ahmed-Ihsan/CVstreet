"""كشف المركبات وتتبعها باستخدام YOLO و ByteTrack المدمج."""

from dataclasses import dataclass
from pathlib import Path

from ultralytics import YOLO

# أرقام الفئات في مجموعة COCO التي دُرّب عليها YOLO
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass
class Detection:
    track_id: int
    class_name: str
    confidence: float
    box: tuple  # (x1, y1, x2, y2)

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2


class VehicleDetector:
    """أنشئ كائنًا جديدًا لكل فيديو حتى يبدأ التتبع من الصفر."""

    def __init__(self, model_path="yolo11n.pt", confidence=0.35, device=None):
        self.model = YOLO(model_path)  # يُحمَّل تلقائيًا من الإنترنت أول مرة
        self.confidence = confidence
        self.device = device

    def track(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            classes=list(VEHICLE_CLASSES),
            conf=self.confidence,
            tracker="bytetrack.yaml",
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or boxes.id is None:
            return []

        detections = []
        for box, track_id, cls, conf in zip(
            boxes.xyxy.cpu().numpy(),
            boxes.id.int().cpu().tolist(),
            boxes.cls.int().cpu().tolist(),
            boxes.conf.cpu().tolist(),
        ):
            detections.append(
                Detection(
                    track_id=track_id,
                    class_name=VEHICLE_CLASSES.get(cls, "vehicle"),
                    confidence=conf,
                    box=tuple(int(v) for v in box),
                )
            )
        return detections


@dataclass
class PotholeDetection:
    track_id: int | None  # None قبل أن يؤكّد المتتبع الكائن
    label: str
    confidence: float
    box: tuple  # (x1, y1, x2, y2)


class PotholeDetector:
    """كاشف الحفر: موديل YOLO مدرَّب على فئة الحفرة، ويُتتبَّع بـ ByteTrack حتى لا تُسجَّل الحفرة أكثر من مرة.

    لا يُفلتر الفئات، لأن أرقام فئات الموديل المدرَّب على الحفر تختلف عن COCO.
    """

    def __init__(self, model_path="potholes.pt", confidence=0.3, device=None):
        if not Path(model_path).exists():
            raise RuntimeError(
                f"ملف نموذج الحفر غير موجود: {model_path}. درّب نموذجًا بـ train_potholes.py "
                "أو ضع ملف النموذج في مجلد المشروع واضبط اسمه من الإعدادات."
            )
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.device = device

    def track(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            conf=self.confidence,
            tracker="bytetrack.yaml",
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
        names = results[0].names
        detections = []
        for box, track_id, cls, conf in zip(
            boxes.xyxy.cpu().numpy(),
            ids,
            boxes.cls.int().cpu().tolist(),
            boxes.conf.cpu().tolist(),
        ):
            detections.append(
                PotholeDetection(
                    track_id=track_id,
                    label=str(names.get(cls, "pothole")),
                    confidence=conf,
                    box=tuple(int(v) for v in box),
                )
            )
        return detections
