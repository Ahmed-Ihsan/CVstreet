# YouTube Source, Heatmap, Overview & Comparison — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add analysis of YouTube links, a per-video traffic heatmap with trajectories, and Overview and Comparison pages to the Streamlit traffic-monitoring app.

**Architecture:** Two new, focused modules are added: `youtube.py` (fetches a link into a local mp4) and `heatmap.py` (accumulates and renders images). A third small module, `analytics.py`, holds pure helpers for the pages. `processor.py` feeds the heatmap and records duration. `database.py` gains a migration and aggregate queries. `app.py` gains a YouTube source, heatmap display, and two new pages. `main.py` accepts YouTube URLs.

**Tech Stack:** Python 3.13, ultralytics YOLO11 + ByteTrack, OpenCV, Streamlit 1.67, pandas, plotly, SQLite, `yt-dlp`, pytest.

**Spec:** `docs/superpowers/specs/2026-11-10-youtube-heatmap-overview-design.md`

## Global Constraints

- All paths and commands are relative to `traffic_monitoring/`. Use `.venv/bin/python`, `.venv/bin/pytest` and `.venv/bin/pip`.
- All user-facing UI text is **Arabic**, matching the existing RTL style. Code identifiers and comments follow the existing style (Arabic docstrings and comments are fine).
- Tests must run **offline**. No test may touch the network or load YOLO.
- `yt-dlp` is added to `requirements.txt` as `yt-dlp>=2025.1.1`. No ffmpeg dependency.
- **YouTube download:**
  - Download format string: `best[ext=mp4][height<={h}][vcodec!=none][acodec!=none]/best[ext=mp4][height<={h}]/best[height<={h}]`, with `max_height` default `720`.
  - YouTube files go to `uploads/youtube/`.
  - A live recording defaults to `60` seconds.
- **Heatmaps:**
  - New config key: `heatmaps_dir: heatmaps`.
  - Image names: `v{video_id}_heat.png` and `v{video_id}_paths.png`.
  - Grid `scale=0.25`. A trajectory point is skipped if it is closer than `3` px to the previous one.
- **Database:** new `videos` columns `source_url TEXT`, `duration_sec REAL`, `heatmap_path TEXT`, `paths_path TEXT`. Existing `traffic.db` data must survive the migration.
- **Page order:** «نظرة عامة» (default)، «تحليل فيديو»، «الإحصائيات»، «مقارنة»، «المركبات المسرعة»، «الإعدادات».
- **Git:** the folder is not yet a git repo. Run commit steps only if `git rev-parse` succeeds; otherwise skip them.

## Review Focus

1. **YouTube link with extra parameters** (`&list=…`, `&t=30s`, `m.youtube.com`, `feature=share` before `v=`): the single video is analysed, never a playlist. Pinned in Task 3: `test_extract_video_id_variants`.
2. **Video with no detected vehicles:** heatmap images are still written (plain background), and the Overview shows the video with total 0 rather than dropping it. Pinned in Task 1 (`test_video_summaries_includes_empty_video`) and Task 4 (`test_processor_writes_images_without_detections`).
3. **User presses «⏹ إيقاف» mid-analysis** (the generator is closed early): heatmap images and `duration_sec` are still saved. Pinned in Task 4: `test_processor_saves_on_early_close`.
4. **Live stream that yields no frames:** a clear `YouTubeError`, not an empty mp4 that crashes later. Pinned in Task 3: `test_record_stream_no_frames_raises`.
5. **Comparison of a video with zero duration or no measured speeds:** shows «—» instead of crashing or dividing by zero. Pinned in Task 7: `test_rate_per_minute_zero_duration`.

---

### Task 1: Database migration and summary queries

**Files:**
- Modify: `database.py`
- Test: `tests/test_logic.py` (append)

**Interfaces:**
- Produces:
  - `Database.add_video(file_name, location, fps, source_url=None) -> int`
  - `Database.set_video_images(video_id, heatmap_path, paths_path) -> None`
  - `Database.set_video_duration(video_id, duration_sec) -> None`
  - `Database.get_video(video_id) -> dict | None` (row as a dict)
  - `Database.video_summaries() -> pd.DataFrame`, with columns `id, file_name, location, source_url, processed_at, duration_sec, heatmap_path, paths_path, total, avg_speed, max_speed, speeding, peak_visible`, ordered by `id DESC`
  - `Database.overall_summary() -> dict`, with keys `videos, vehicles, avg_speed, speeding, speeding_pct`
  - `Database.type_counts() -> pd.DataFrame`, with columns `vehicle_type, count`

- [ ] **Step 1: Write the failing tests**

```python
import sqlite3

def test_migration_adds_columns_to_old_db(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE videos (id INTEGER PRIMARY KEY AUTOINCREMENT, file_name TEXT NOT NULL, "
                 "location TEXT, fps REAL, processed_at TEXT)")
    conn.execute("INSERT INTO videos (file_name) VALUES ('old.mp4')")
    conn.commit(); conn.close()
    db = Database(path)
    cols = {r[1] for r in db.conn.execute("PRAGMA table_info(videos)")}
    assert {"source_url", "duration_sec", "heatmap_path", "paths_path"} <= cols
    assert db.list_videos().loc[0, "file_name"] == "old.mp4"
    db.close()

def test_video_summaries_includes_empty_video(tmp_path):
    db = Database(tmp_path / "t.db")
    a = db.add_video("a.mp4", "loc", 30, source_url="https://youtu.be/abc")
    b = db.add_video("b.mp4", "", 30)
    r1 = db.add_vehicle(a, 1, "car", "down", 1.0); db.set_speed(r1, 50.0, False)
    r2 = db.add_vehicle(a, 2, "bus", "up", 2.0); db.set_speed(r2, 90.0, True)
    db.add_vehicle(a, 3, "car", "down", 3.0)          # no speed measured
    db.add_congestion(a, 0, 4, "light"); db.add_congestion(a, 1, 7, "light")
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
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/pytest tests/test_logic.py -v`
Expected: the 3 new tests FAIL (unexpected `source_url` keyword, or missing methods). The 8 old tests pass.

- [ ] **Step 3: Implement the migration and the methods in `database.py`**

- **Schema:** add the 4 columns to `SCHEMA`.
- **Migration:** add `NEW_VIDEO_COLUMNS = {"source_url": "TEXT", "duration_sec": "REAL", "heatmap_path": "TEXT", "paths_path": "TEXT"}`. In `__init__`, after `executescript`, run `ALTER TABLE videos ADD COLUMN` for each column missing from `PRAGMA table_info(videos)`.
- **`video_summaries`:** one SQL query using scalar subqueries per video, with `COALESCE(...,0)` for `total`, `speeding` and `peak_visible`.
- **`overall_summary`:** returns `speeding_pct = 100 * speeding / vehicles` (`0.0` when there are no vehicles), and `avg_speed = None` when nothing was measured. Cast to plain `int` and `float`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/pytest -v`
Expected: 11 passed.

- [ ] **Step 5: Commit** (only if this is a git repo)

```bash
git add database.py tests/test_logic.py && git commit -m "feat(db): video metadata columns, migration and summary queries"
```

---

### Task 2: Heatmap module

**Files:**
- Create: `heatmap.py`
- Modify: `processor.py` (move `CLASS_COLORS` out of it; import it from `heatmap.py`)
- Test: `tests/test_heatmap.py`

**Interfaces:**
- Produces:
  - `heatmap.CLASS_COLORS: dict[str, tuple[int,int,int]]` (BGR values moved from `processor.py`, unchanged)
  - `class TrafficHeatmap(frame_shape: tuple, scale: float = 0.25)`
  - `.add(track_id: int, class_name: str, point: tuple[float, float]) -> None`
  - `.render_heatmap(background: np.ndarray) -> np.ndarray`
  - `.render_paths(background: np.ndarray) -> np.ndarray`
  - `.grid: np.ndarray` (float32, shape `(round(h*scale), round(w*scale))`)
  - `.paths: dict[int, tuple[str, list[tuple[int,int]]]]`

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from heatmap import TrafficHeatmap

def bg():
    return np.full((200, 400, 3), 120, np.uint8)

def test_accumulates_where_points_added():
    hm = TrafficHeatmap((200, 400, 3))
    for _ in range(10):
        hm.add(1, "car", (300, 100))
    hm.add(2, "car", (20, 20))
    assert hm.grid.shape == (50, 100)
    assert np.unravel_index(hm.grid.argmax(), hm.grid.shape) == (25, 75)

def test_point_outside_frame_ignored():
    hm = TrafficHeatmap((200, 400, 3))
    hm.add(1, "car", (400, 200))   # on the edge
    hm.add(1, "car", (-5, 10))
    assert hm.grid.sum() <= 1      # edge point clamped or dropped, never raises

def test_render_heatmap_shape_and_empty_unchanged():
    hm = TrafficHeatmap((200, 400, 3))
    b = bg()
    assert np.array_equal(hm.render_heatmap(b), b)
    hm.add(1, "car", (200, 100))
    out = hm.render_heatmap(b)
    assert out.shape == b.shape and out.dtype == np.uint8
    assert not np.array_equal(out, b)

def test_paths_only_for_tracks_with_two_points():
    hm = TrafficHeatmap((200, 400, 3))
    hm.add(1, "car", (10, 10))
    b = bg()
    assert np.array_equal(hm.render_paths(b), b)
    hm.add(1, "car", (11, 11))      # < 3 px from previous → skipped
    assert len(hm.paths[1][1]) == 1
    hm.add(1, "car", (100, 150))
    assert not np.array_equal(hm.render_paths(b), b)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/pytest tests/test_heatmap.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'heatmap'`.

- [ ] **Step 3: Implement `heatmap.py`, then make `processor.py` import `CLASS_COLORS` from it**

- **`add`:** points outside `[0,w) × [0,h)` are dropped from the grid, but are still allowed in paths after clamping.
- **`render_heatmap`:**
  1. `cv2.GaussianBlur(grid, (0,0), sigmaX=3)`.
  2. Normalise to 0–255 and `cv2.applyColorMap(..., cv2.COLORMAP_JET)`.
  3. Resize to the background size.
  4. Background ×0.6.
  5. Blend: `alpha = intensity/255 * 0.75`, applied per pixel.
- **`render_paths`:** `cv2.polylines(..., isClosed=False, thickness=2, lineType=cv2.LINE_AA)` over the background ×0.6. Return copies; never mutate `background`.

- [ ] **Step 4: Run all tests**

Run: `.venv/bin/pytest -v`
Expected: 15 passed.

- [ ] **Step 5: Commit** (only if this is a git repo)

```bash
git add heatmap.py processor.py tests/test_heatmap.py && git commit -m "feat: traffic heatmap and trajectory rendering"
```

---

### Task 3: YouTube module

**Files:**
- Create: `youtube.py`
- Modify: `requirements.txt` (add `yt-dlp>=2025.1.1`)
- Test: `tests/test_youtube.py`

**Interfaces:**
- Produces:
  - `class YouTubeError(Exception)`
  - `is_youtube_url(text: str) -> bool`
  - `extract_video_id(url: str) -> str | None` (11-char id)
  - `@dataclass YouTubeVideo(path: Path, title: str, url: str, is_live: bool)`
  - `fetch_youtube(url: str, out_dir, max_height: int = 720, max_seconds: float | None = None) -> YouTubeVideo`
  - `record_stream(cap, out_path: Path, seconds: float) -> int`. It takes an already-opened `cv2.VideoCapture`-like object (`read()`, `get()`, `release()`), writes the mp4 and returns the number of frames written. It raises `YouTubeError` when 0 frames are written, and deletes the empty file.

- [ ] **Step 1: Install the dependency**

Run: `.venv/bin/pip install "yt-dlp>=2025.1.1"`. Then add the line to `requirements.txt`, above the optional section.
Expected: `.venv/bin/python -c "import yt_dlp"` exits 0.

- [ ] **Step 2: Write the failing tests**

```python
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
    def __init__(self, n, fps=10): self.n, self.fps = n, fps
    def read(self):
        if self.n == 0: return False, None
        self.n -= 1; return True, np.zeros((48, 64, 3), np.uint8)
    def get(self, prop): return self.fps
    def release(self): pass

def test_record_stream_writes_limited_frames(tmp_path):
    out = tmp_path / "live.mp4"
    assert record_stream(FakeCap(100, fps=10), out, seconds=2) == 20
    assert out.exists() and out.stat().st_size > 0

def test_record_stream_no_frames_raises(tmp_path):
    out = tmp_path / "live.mp4"
    with pytest.raises(YouTubeError):
        record_stream(FakeCap(0), out, seconds=5)
    assert not out.exists()
```

- [ ] **Step 3: Run them to verify they fail**

Run: `.venv/bin/pytest tests/test_youtube.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'youtube'`.

- [ ] **Step 4: Implement `youtube.py`**

- **`extract_video_id`:**
  - Parse with `urllib.parse`, prefixing `https://` when there is no scheme.
  - Accepted hosts: `youtube.com`, `www.`, `m.`, `music.`, `youtu.be`.
  - The id is the `v` query parameter, or the first path segment after `shorts|live|embed`, or the youtu.be path.
  - It must match `^[A-Za-z0-9_-]{11}$`.
- **`is_youtube_url`:** returns `extract_video_id(text) is not None`.
- **`fetch_youtube`:**
  - Validate the link first (invalid → `YouTubeError("رابط يوتيوب غير صالح")`).
  - Then `extract_info(url, download=False)` with `{"quiet": True, "noplaylist": True, "format": <format string>}`.
  - **Live:** `record_stream(cv2.VideoCapture(info["url"]), out_dir/f"{id}_live_{%Y%m%d_%H%M%S}.mp4", max_seconds or 60)`.
  - **Otherwise:** if `out_dir/f"{id}.mp4"` exists and is not empty, skip; else `ydl.download` with `outtmpl=str(out_dir/f"{id}.%(ext)s")` and `merge_output_format` unset.
  - Wrap `yt_dlp.utils.DownloadError` as `YouTubeError(f"تعذّر جلب الفيديو من يوتيوب: {reason}")`.
  - If the final file is missing after the download, raise `YouTubeError`.
- **`record_stream`:** stop after `int(seconds * fps)` frames. Use the fps from `cap.get(CAP_PROP_FPS)`, falling back to 30 when it is ≤ 1 or > 240 (the same rule as `processor.py`).

- [ ] **Step 5: Run all tests**

Run: `.venv/bin/pytest -v`
Expected: 32 passed.

- [ ] **Step 6: Commit** (only if this is a git repo)

```bash
git add youtube.py requirements.txt tests/test_youtube.py && git commit -m "feat: fetch traffic videos from YouTube links"
```

---

### Task 4: Processor integration (heatmap, duration, max_seconds, source_url)

**Files:**
- Modify: `processor.py` (`TrafficProcessor.__init__` and `run`)
- Modify: `settings.py` (`DEFAULTS["heatmaps_dir"] = "heatmaps"`), `config.yaml` (add `heatmaps_dir: heatmaps` after `snapshots_dir`)
- Test: `tests/test_processor.py`

**Interfaces:**
- Consumes:
  - From Task 1: `add_video(..., source_url)`, `set_video_images`, `set_video_duration`, `get_video`.
  - From Task 2: `TrafficHeatmap`.
- Produces:
  - `TrafficProcessor(config, db, source, location="", output_path=None, max_seconds=None, source_url=None, display_name=None)`
  - `display_name` defaults to `Path(source).name` and is stored as `file_name`.
  - After `run()` finishes or is closed early: `db.get_video(id)["heatmap_path"]`, `["paths_path"]` and `["duration_sec"]` are set.

- [ ] **Step 1: Write the failing tests**

Build a 3-second, 10-fps, 64×48 synthetic mp4 in `tmp_path` with `cv2.VideoWriter`. Replace the detector with `monkeypatch.setattr("processor.VehicleDetector", FakeDetector)`. `FakeDetector.track(frame)` returns one `Detection(track_id=1, class_name="car", confidence=0.9, box=(10, y, 20, y+5))` with `y` increasing by 1 each call, or `[]` for the no-detection variant. The config is `load_config()` with `database_path`, `snapshots_dir` and `heatmaps_dir` pointing into `tmp_path`.

```python
def test_processor_writes_images_and_duration(tmp_path, monkeypatch): ...
    # run all frames; v = db.get_video(stats["video_id"])
    # assert Path(v["heatmap_path"]).exists() and Path(v["paths_path"]).exists()
    # assert v["heatmap_path"].endswith(f"v{stats['video_id']}_heat.png")
    # assert v["duration_sec"] == pytest.approx(2.9, abs=0.11)

def test_processor_writes_images_without_detections(tmp_path, monkeypatch): ...
    # FakeDetector returns []; images still exist

def test_processor_max_seconds_stops_early(tmp_path, monkeypatch): ...
    # max_seconds=1 → last stats["frame_idx"] <= 10; duration_sec <= 1.0

def test_processor_saves_on_early_close(tmp_path, monkeypatch): ...
    # gen = proc.run(); next(gen); next(gen); gen.close()
    # images exist, duration_sec == pytest.approx(0.1)

def test_processor_stores_source_url_and_display_name(tmp_path, monkeypatch): ...
    # source_url="https://youtu.be/x", display_name="My Title" → stored in videos row
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/pytest tests/test_processor.py -v`
Expected: FAIL (unexpected keyword `max_seconds`, or `heatmap_path` is None).

- [ ] **Step 3: Implement the changes**

- In `run`:
  - Create `TrafficHeatmap((height, width))` and set `background = None`.
  - On the first processed frame, set `background = frame.copy()`.
  - Call `heatmap.add(det.track_id, det.class_name, ((x1+x2)/2, y2))` for each detection.
  - Track `last_time_sec`.
  - Break when `max_seconds` is set and `time_sec > max_seconds`.
- In `finally` (after the releases), call a new method `_save_summary(video_id, heatmap, background, last_time_sec)`. It:
  - writes both PNGs into `heatmaps_dir` (created with `mkdir(parents=True, exist_ok=True)`) when `background is not None`;
  - calls `set_video_images` and `set_video_duration`;
  - wraps the image writing in `try/except Exception as err: print(f"تعذّر حفظ خريطة الكثافة: {err}")`.

- [ ] **Step 4: Run all tests**

Run: `.venv/bin/pytest -v`
Expected: 37 passed.

- [ ] **Step 5: Commit** (only if this is a git repo)

```bash
git add processor.py settings.py config.yaml tests/test_processor.py && git commit -m "feat(processor): heatmap images, duration, time limit and source url"
```

---

### Task 5: CLI accepts YouTube links

**Files:**
- Modify: `main.py`

**Interfaces:**
- Consumes:
  - From Task 3: `is_youtube_url`, `fetch_youtube`, `YouTubeError`.
  - From Task 4: the new `TrafficProcessor` keywords.

- [ ] **Step 1: Implement the CLI changes**

- Add `--max-seconds` (`type=float`, default `None`, help «حلّل أول N ثانية فقط»).
- If `is_youtube_url(args.source)`:
  - print «جارٍ جلب الفيديو من يوتيوب...»;
  - `video = fetch_youtube(args.source, Path(__file__).parent / "uploads" / "youtube", max_seconds=args.max_seconds)`;
  - use `source=str(video.path)`, `source_url=args.source`, `display_name=video.title`, and `location=args.location or video.title`.
- On `YouTubeError`, print the message and exit with code 1. Pass `max_seconds` through in all cases.
- Update the module docstring example: `python main.py --source "https://youtu.be/..." --max-seconds 60`.

- [ ] **Step 2: Verify that bad input fails cleanly, offline**

`main.py` catches both `YouTubeError` and the processor's `RuntimeError` («تعذّر فتح مصدر الفيديو»): it prints the message and exits with code 1, with no traceback.

Run: `.venv/bin/python main.py --source "https://youtu.be/bad"; echo $?`
Expected: an Arabic error line, then `1`.

Run: `.venv/bin/python main.py --help`
Expected: `--max-seconds` is listed.

- [ ] **Step 3: Commit** (only if this is a git repo)

```bash
git add main.py && git commit -m "feat(cli): analyse YouTube links with --max-seconds"
```

---

### Task 6: App — YouTube source and heatmaps on the statistics page

**Files:**
- Modify: `app.py` (`page_analyze`, `page_stats`)

**Interfaces:**
- Consumes:
  - From Task 3: `fetch_youtube`, `YouTubeError`, `YouTubeVideo`.
  - From Task 4: `TrafficProcessor(..., max_seconds, source_url, display_name)`.
  - From Task 1: `db.get_video`.

- [ ] **Step 1: Add the YouTube source to `page_analyze`**

- Radio options: `["ملف فيديو", "رابط يوتيوب", "كاميرا"]`.
- **YouTube branch:**
  - `url = st.text_input("رابط فيديو يوتيوب", placeholder="https://www.youtube.com/watch?v=...")`.
  - `minutes = st.number_input("حلّل أول N دقائق (0 = الفيديو كاملًا)", 0, 120, 1)`.
  - Button «⬇ جلب الفيديو». It calls `fetch_youtube(url, UPLOADS_DIR / "youtube", max_seconds=minutes*60 or None)` inside `st.spinner("جارٍ جلب الفيديو من يوتيوب...")` and stores the result in `st.session_state.yt_video`. On `YouTubeError`, call `st.error(str(err))`.
  - If `st.session_state.yt_video` exists **and** its `url == url`, set `source = str(yt_video.path)` and show `st.caption(f"🎬 {yt_video.title}")`.
- **Line preview:** shown for both file and YouTube sources (the condition becomes `source_type != "كاميرا"`).
- **Processor call:** pass `max_seconds=minutes*60 or None`, and for YouTube also `source_url=url`, `display_name=yt_video.title`, `location=location or yt_video.title`.

- [ ] **Step 2: Show the heatmap images on `page_stats`**

After the charts and before the table:
- `info = db.get_video(video_id)`.
- If either image file exists, `st.subheader("خريطة الكثافة ومسارات المركبات")`, then two columns showing `st.image(path, caption="خريطة الكثافة")` and `st.image(path, caption="مسارات المركبات")`.
- Each image is shown only if `Path(...).exists()`.

- [ ] **Step 3: Verify in the browser preview**

1. Start the dev server: `preview_start {name: "traffic-app"}` (`.claude/launch.json` at the repo root).
2. On «تحليل فيديو», choose «رابط يوتيوب» and paste `https://youtu.be/bad`. Expected: `st.error` with «رابط يوتيوب غير صالح», and no traceback in `preview_logs`.
3. Upload or choose `uploads/test_bus.mp4`, run the analysis, then open «الإحصائيات» for that video. Expected: both images are rendered.

- [ ] **Step 4: Commit** (only if this is a git repo)

```bash
git add app.py && git commit -m "feat(app): YouTube source and heatmap display"
```

---

### Task 7: Overview and Comparison pages

**Files:**
- Create: `analytics.py`
- Modify: `app.py` (new `page_overview`, `page_compare`, page list order)
- Test: `tests/test_analytics.py`

**Interfaces:**
- Consumes: from Task 1, `video_summaries`, `overall_summary`, `type_counts`, `get_vehicles`, `get_video`.
- Produces:
  - `analytics.rate_per_minute(total: int, duration_sec: float | None) -> float | None`. Returns `None` when the duration is missing or ≤ 0.
  - `analytics.per_minute_counts(vehicles: pd.DataFrame) -> pd.DataFrame`, with columns `minute, count` and no gaps between minute 0 and the last minute (missing minutes are 0).
  - `analytics.fmt(value, digits=1) -> str`. Returns «—» for `None` or NaN, otherwise `f"{value:.{digits}f}"`.

- [ ] **Step 1: Write the failing tests**

```python
import pandas as pd
import pytest
from analytics import fmt, per_minute_counts, rate_per_minute

def test_rate_per_minute():
    assert rate_per_minute(30, 120) == pytest.approx(15.0)

def test_rate_per_minute_zero_duration():
    assert rate_per_minute(5, 0) is None
    assert rate_per_minute(5, None) is None
    assert rate_per_minute(0, float("nan")) is None

def test_per_minute_counts_fills_gaps():
    v = pd.DataFrame({"time_sec": [5, 30, 130]})
    out = per_minute_counts(v)
    assert out["minute"].tolist() == [0, 1, 2]
    assert out["count"].tolist() == [2, 0, 1]
    assert per_minute_counts(pd.DataFrame({"time_sec": []})).empty

def test_fmt():
    assert fmt(None) == "—" and fmt(float("nan")) == "—"
    assert fmt(70.04) == "70.0"
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/pytest tests/test_analytics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'analytics'`.

- [ ] **Step 3: Implement `analytics.py`**

- [ ] **Step 4: Run all tests**

Run: `.venv/bin/pytest -v`
Expected: 41 passed.

- [ ] **Step 5: Implement `page_overview` in `app.py`**

- If `video_summaries()` is empty, show `st.info("لا توجد نتائج بعد. حلّل فيديو من صفحة «تحليل فيديو».")` and stop.
- **KPIs (4 columns):** «عدد الفيديوهات»، «إجمالي المركبات»، «متوسط السرعة (كم/س)» via `fmt`، «نسبة المسرعة» as `f"{pct:.1f}%"`.
- **Left chart:** `px.bar` of `total` per label, where the label is `location or file_name` and the totals are grouped by label. Title «المركبات حسب الموقع».
- **Right chart:** `px.pie` from `type_counts()`, with names mapped through `TYPE_AR`. Title «أنواع المركبات».
- **Table:** `st.dataframe` of the summaries with Arabic column names:

| Column | Arabic name |
| --- | --- |
| id | # |
| file_name | الفيديو |
| location | الموقع |
| total | المركبات |
| avg_speed | متوسط السرعة |
| max_speed | أعلى سرعة |
| speeding | المسرعة |
| peak_visible | أقصى ازدحام |
| processed_at | التاريخ |
| source_url | الرابط |

  Use `column_config={"الرابط": st.column_config.LinkColumn("الرابط")}` and `hide_index=True`.

- [ ] **Step 6: Implement `page_compare` in `app.py`**

- If there are fewer than 2 videos, show `st.info("تحتاج إلى فيديوهين محلَّلين على الأقل للمقارنة.")`.
- **Selectboxes:** two of them, «الفيديو A» and «الفيديو B», reusing the label format from `page_stats`. B's default index is 1.
- **Metrics:** for each side, `st.metric` for «المركبات», «مركبة/دقيقة» (`fmt(rate_per_minute(...))`), «متوسط السرعة», «المسرعة» and «أقصى ازدحام».
  - On side B, `delta` is the numeric difference B−A when both values are not None; otherwise `delta=None`.
- **Charts:** build one DataFrame with a `الفيديو` column (`"A"`/`"B"`), then:
  - `px.histogram(..., barmode="group")` of type counts;
  - `px.histogram(x="speed_kmh", color="الفيديو", barmode="overlay", opacity=0.6, nbins=20)`;
  - `px.line(per_minute_counts, color="الفيديو", markers=True)`.
- **Images:** both heatmaps side by side, if the files exist.
- **Page registry:** the `st.sidebar.radio` list and the dispatch dict follow the Global Constraints order, with «نظرة عامة» first.

- [ ] **Step 7: Verify in the browser preview**

1. With at least 2 analysed videos in `traffic.db` (run `test_bus.mp4` twice if needed), the app opens on «نظرة عامة».
2. The KPIs, both charts and the table render.
3. On «مقارنة», select two different videos. All three charts, the metrics with deltas, and the heatmaps render.
4. `read_console_messages` and `preview_logs` show no errors. Take a screenshot of each page as proof.

- [ ] **Step 8: Commit** (only if this is a git repo)

```bash
git add analytics.py app.py tests/test_analytics.py && git commit -m "feat(app): overview and comparison pages"
```

---

### Task 8: Docs and end-to-end YouTube run

**Files:**
- Modify: `README.md`, `.gitignore`

- [ ] **Step 1: Update the docs**

- **README (Arabic, existing style):**
  - Add `youtube.py`, `heatmap.py` and `analytics.py` to the project-structure table.
  - New section «تحليل فيديو من يوتيوب», covering the UI steps plus `python main.py --source "https://youtu.be/<id>" --max-seconds 60`, and how live streams are recorded for N seconds.
  - New section «خريطة الكثافة والمقارنة».
  - Note: «استخدم مقاطع مرورية عامة لأغراض البحث والتعليم، واحترم شروط استخدام يوتيوب».
- **`.gitignore`:** add `heatmaps/`. `uploads/` is already ignored.

- [ ] **Step 2: Run a real YouTube video end to end**

1. In the preview, on «تحليل فيديو» → «رابط يوتيوب», paste a public fixed-camera highway traffic video. Search YouTube for "highway traffic camera 4k" and pick a short one; confirm the URL with the user before downloading.
2. Set the limit to 1 minute, fetch, then analyse.
3. Expected:
   - The file appears in `uploads/youtube/<id>.mp4`.
   - The analysis completes, and «الإحصائيات» shows the heatmap and paths.
   - «نظرة عامة» lists the video with its title and a clickable link.
   - Fetching the same URL again is instant (cached).

- [ ] **Step 3: Full test run**

Run: `.venv/bin/pytest -v`
Expected: 41 passed, 0 failed.

- [ ] **Step 4: Commit** (only if this is a git repo)

```bash
git add README.md .gitignore && git commit -m "docs: YouTube source, heatmap and comparison"
```
