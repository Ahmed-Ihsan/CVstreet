"""اختبارات روابط يوتيوب وتسجيل البث (لا تحتاج اتصالًا بالإنترنت)."""

import numpy as np
import pytest

from youtube import YouTubeError, extract_video_id, fetch_youtube, is_youtube_url, record_stream

ID = "dQw4w9WgXcQ"


@pytest.mark.parametrize("url", [
    f"https://www.youtube.com/watch?v={ID}",
    f"https://youtube.com/watch?feature=share&v={ID}",
    f"https://m.youtube.com/watch?v={ID}&list=PL123&t=30s",
    f"https://youtu.be/{ID}?si=abc",
    f"https://www.youtube.com/shorts/{ID}",
    f"https://www.youtube.com/live/{ID}?feature=shared",
    f"https://www.youtube.com/embed/{ID}",
    f"youtube.com/watch?v={ID}",
])
def test_extract_video_id_variants(url):
    assert is_youtube_url(url)
    assert extract_video_id(url) == ID


@pytest.mark.parametrize("text", ["", "0", "rtsp://cam/1", "https://vimeo.com/123",
                                  "https://youtube.com/watch?v=short", "C:/videos/a.mp4"])
def test_not_youtube(text):
    assert extract_video_id(text) is None


def test_fetch_invalid_url_raises_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr("youtube.yt_dlp.YoutubeDL", lambda *a, **k: pytest.fail("network used"))
    with pytest.raises(YouTubeError):
        fetch_youtube("https://vimeo.com/123", tmp_path)


class FakeCap:
    def __init__(self, n, fps=10):
        self.n, self.fps = n, fps

    def read(self):
        if self.n == 0:
            return False, None
        self.n -= 1
        return True, np.zeros((48, 64, 3), np.uint8)

    def get(self, prop):
        return self.fps

    def release(self):
        pass


def test_record_stream_writes_limited_frames(tmp_path):
    out = tmp_path / "live.mp4"
    assert record_stream(FakeCap(100, fps=10), out, seconds=2) == 20
    assert out.exists() and out.stat().st_size > 0


def test_record_stream_no_frames_raises(tmp_path):
    out = tmp_path / "live.mp4"
    with pytest.raises(YouTubeError):
        record_stream(FakeCap(0), out, seconds=5)
    assert not out.exists()


def test_cached_video_works_offline(tmp_path, monkeypatch):
    """فيديو نُزِّل سابقًا يُستخدم دون اتصال (مهم يوم العرض)."""
    (tmp_path / f"{ID}.mp4").write_bytes(b"video")
    (tmp_path / f"{ID}.title.txt").write_text("Highway cam", encoding="utf-8")
    monkeypatch.setattr("youtube.yt_dlp.YoutubeDL", lambda *a, **k: pytest.fail("network used"))
    video = fetch_youtube(f"https://youtu.be/{ID}", tmp_path)
    assert video.path == tmp_path / f"{ID}.mp4"
    assert video.title == "Highway cam"
    assert not video.is_live


def test_ytdlp_uses_js_runtime_and_maps_errors(tmp_path, monkeypatch):
    """يوتيوب يتطلب محرك JavaScript (deno أو node)، وأخطاء yt-dlp تصبح رسالة عربية."""
    import yt_dlp

    seen = {}

    class FakeYDL:
        def __init__(self, params):
            seen.update(params)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=False):
            raise yt_dlp.utils.DownloadError("ERROR: Video unavailable")

    monkeypatch.setattr("youtube.yt_dlp.YoutubeDL", FakeYDL)
    with pytest.raises(YouTubeError, match="Video unavailable"):
        fetch_youtube(f"https://youtu.be/{ID}", tmp_path)
    assert {"deno", "node"} <= set(seen["js_runtimes"])
    assert seen["noplaylist"] is True
