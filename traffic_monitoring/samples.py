"""المقطعان التجريبيان المرفقان بالمشروع: المصدر الافتراضي لكل نوع تحليل، ويعملان بلا إنترنت."""

from dataclasses import dataclass
from pathlib import Path

import cv2

from youtube import DEFAULT_POTHOLE_URL, DEFAULT_URL

YOUTUBE_DIR = Path(__file__).parent / "uploads" / "youtube"


@dataclass(frozen=True)
class Sample:
    task: str
    title: str
    scene: str
    url: str
    path: Path


SAMPLES = {
    "vehicles": Sample("vehicles", "طريق سريع من أعلى جسر", "كاميرا ثابتة فوق ستة مسارات في الاتجاهين",
                       DEFAULT_URL, YOUTUBE_DIR / "wqctLW0Hb_0.mp4"),
    "potholes": Sample("potholes", "شوارع بونه بعد المطر", "كاميرا سيارة على طريق مبلل فيه حفر",
                       DEFAULT_POTHOLE_URL, YOUTUBE_DIR / "qhf7nx1-sRM.mp4"),
}
TITLE_BY_URL = {s.url: s.title for s in SAMPLES.values()}


def _youtube_title(sample):
    title_file = sample.path.with_suffix(".title.txt")
    return title_file.read_text(encoding="utf-8").strip() if title_file.exists() else None


# عنوان يوتيوب الأصلي المحفوظ في قاعدة البيانات ← الاسم العربي
TITLE_BY_NAME = {t: s.title for s in SAMPLES.values() if (t := _youtube_title(s))}


def display_name(file_name, url=None):
    """الاسم العربي للمقطع التجريبي، وإلا الاسم كما هو."""
    return TITLE_BY_URL.get(url) or TITLE_BY_NAME.get(file_name) or file_name


def available(task):
    """المقطع التجريبي لهذا النوع إن كان ملفه موجودًا، وإلا None."""
    sample = SAMPLES.get(task)
    return sample if sample and sample.path.exists() and sample.path.stat().st_size > 0 else None


def video_meta(path):
    """(المدة بالثواني، العرض، الارتفاع، الإطارات في الثانية) أو None إذا تعذّرت القراءة."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        return (frames / fps if fps else 0, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), fps)
    finally:
        cap.release()


def duration_text(seconds):
    seconds = int(round(seconds or 0))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{sec:02d}" if hours else f"{minutes}:{sec:02d}"
