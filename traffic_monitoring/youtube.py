"""جلب فيديوهات المرور من روابط يوتيوب إلى ملف mp4 محلي لتحليله.

الفيديو العادي يُنزَّل مرة واحدة ثم يُعاد استخدامه، والبث المباشر يُسجَّل منه مقطع لعدد محدد من الثواني.
"""

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import yt_dlp

YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}
PATH_PREFIXES = {"shorts", "live", "embed"}
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
FORMAT = ("best[ext=mp4][height<={h}][vcodec!=none][acodec!=none]"
          "/best[ext=mp4][height<={h}]/best[height<={h}]"
          "/bestvideo[ext=mp4][height<={h}]/bestvideo[height<={h}]")  # بلا صوت: يكفي للتحليل ولا يحتاج ffmpeg
DEFAULT_LIVE_SECONDS = 60
DEFAULT_URL = "https://www.youtube.com/watch?v=wqctLW0Hb_0"  # فيديو المرور الافتراضي
DEFAULT_POTHOLE_URL = "https://www.youtube.com/watch?v=qhf7nx1-sRM"  # كاميرا سيارة على طريق فيه حفر (للتجربة)


class YouTubeError(Exception):
    """خطأ برسالة عربية تُعرض للمستخدم مباشرة."""


@dataclass
class YouTubeVideo:
    path: Path
    title: str
    url: str
    is_live: bool


def extract_video_id(url):
    """يُرجع معرّف الفيديو (11 حرفًا) أو None إذا لم يكن الرابط رابط فيديو يوتيوب."""
    text = (url or "").strip()
    if not text:
        return None
    if "://" not in text:
        text = "https://" + text
    parsed = urlparse(text)
    host = (parsed.hostname or "").lower()
    if host not in YOUTUBE_HOSTS:
        return None

    parts = [p for p in parsed.path.split("/") if p]
    if host == "youtu.be":
        candidate = parts[0] if parts else None
    elif parts[:1] == ["watch"]:
        candidate = parse_qs(parsed.query).get("v", [None])[0]
    elif len(parts) >= 2 and parts[0] in PATH_PREFIXES:
        candidate = parts[1]
    else:
        candidate = None
    return candidate if candidate and VIDEO_ID_RE.match(candidate) else None


def is_youtube_url(text):
    return extract_video_id(text) is not None


def _stream_fps(cap):
    fps = cap.get(cv2.CAP_PROP_FPS)
    return fps if fps and 1 < fps <= 240 else 30.0


def record_stream(cap, out_path, seconds):
    """يسجّل من مصدر مفتوح عددًا من الثواني إلى ملف mp4 ويُرجع عدد الإطارات المكتوبة."""
    out_path = Path(out_path)
    fps = _stream_fps(cap)
    max_frames = int(seconds * fps)
    writer, written = None, 0
    try:
        while written < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
            written += 1
    finally:
        cap.release()
        if writer:
            writer.release()

    if written == 0:
        out_path.unlink(missing_ok=True)
        raise YouTubeError("تعذّر تسجيل البث المباشر: لم يُستقبل أي إطار.")
    return written


def find_downloaded(url, out_dir):
    """يُرجع الفيديو إن نُزِّل سابقًا (بدون إنترنت، مفيد عند العرض بدون اتصال)، وإلا None."""
    video_id = extract_video_id(url)
    if video_id is None:
        return None
    path = Path(out_dir) / f"{video_id}.mp4"
    if not (path.exists() and path.stat().st_size > 0):
        return None
    title_file = Path(out_dir) / f"{video_id}.title.txt"
    title = title_file.read_text(encoding="utf-8") if title_file.exists() else video_id
    return YouTubeVideo(path, title, url, False)


def fetch_youtube(url, out_dir, max_height=720, max_seconds=None):
    video_id = extract_video_id(url)
    if video_id is None:
        raise YouTubeError("رابط يوتيوب غير صالح")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = find_downloaded(url, out_dir)
    if downloaded:
        return downloaded
    path = out_dir / f"{video_id}.mp4"
    title_file = out_dir / f"{video_id}.title.txt"
    options = {"quiet": True, "no_warnings": True, "noplaylist": True,
               "js_runtimes": {"deno": {}, "node": {}},  # يوتيوب يتطلب محرك JavaScript
               "format": FORMAT.format(h=max_height)}

    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False)
            title = info.get("title") or video_id
            is_live = bool(info.get("is_live"))

            if is_live:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = out_dir / f"{video_id}_live_{stamp}.mp4"
                record_stream(cv2.VideoCapture(info["url"]), path, max_seconds or DEFAULT_LIVE_SECONDS)
                return YouTubeVideo(path, title, url, True)

            with yt_dlp.YoutubeDL({**options, "outtmpl": str(out_dir / f"{video_id}.%(ext)s")}) as dl:
                dl.download([url])
            title_file.write_text(title, encoding="utf-8")
    except yt_dlp.utils.DownloadError as err:
        reason = str(err).replace("ERROR: ", "")
        raise YouTubeError(f"تعذّر جلب الفيديو من يوتيوب: {reason}") from err

    if not path.exists():
        # قد يختار yt-dlp امتدادًا غير mp4 عند عدم توفره
        others = sorted(p for p in out_dir.glob(f"{video_id}.*")
                        if p.suffix not in (".part", ".ytdl", ".txt"))
        if not others:
            raise YouTubeError("تعذّر جلب الفيديو من يوتيوب: لم يُحفظ أي ملف.")
        path = others[0]
    return YouTubeVideo(path, title, url, False)
