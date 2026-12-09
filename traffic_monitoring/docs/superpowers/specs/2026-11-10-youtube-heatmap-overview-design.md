# Design: YouTube Source, Traffic Heatmap, Overview & Comparison

Date: 2026-11-10
Project: AI-Based Intelligent Traffic Monitoring (graduation project, `traffic_monitoring/`)

## Goal

Make the project more feature-complete for the graduation defense by adding three features:

1. Analyse traffic videos directly from a **YouTube link**.
2. A **traffic heatmap** and **vehicle trajectories** image per analysed video.
3. A new **Overview** home page (totals across all videos) and a **Comparison** page (two videos side by side).

The existing pipeline (YOLO11 + ByteTrack → line counting → two-line speed → congestion → SQLite → Streamlit, Arabic RTL UI) stays as it is. The new features plug into it.

### Out of scope

PDF reports, drawing zones/lines by clicking on the frame, real-time live-stream analysis (live streams are recorded first, then analysed), and code restructuring or packaging.

## 1. YouTube source — `youtube.py` (new)

**Dependency:** `yt-dlp` (added to `requirements.txt`). No ffmpeg is needed, because only single-file progressive MP4 formats are requested.

### API

```python
class YouTubeError(Exception):
    """Error with a user-facing Arabic message."""

def is_youtube_url(text: str) -> bool
def extract_video_id(url: str) -> str | None   # handles watch?v=, youtu.be/, shorts/, live/, embed/

@dataclass
class YouTubeVideo:
    path: Path        # local mp4 file
    title: str
    url: str
    is_live: bool

def fetch_youtube(url, out_dir, max_height=720, max_seconds=None) -> YouTubeVideo
```

### Behaviour

- **Validation:** if `is_youtube_url` is false, or no video id can be extracted, raise `YouTubeError("رابط يوتيوب غير صالح")`.
- **Metadata:** `yt_dlp.YoutubeDL({"quiet": True, "noplaylist": True}).extract_info(url, download=False)` provides `title`, `is_live` and `duration`.
- **Normal video:**
  - Download with format `best[ext=mp4][height<={max_height}][vcodec!=none][acodec!=none]/best[ext=mp4][height<={max_height}]/best[height<={max_height}]` to `out_dir/<video_id>.mp4`.
  - If that file already exists and is not empty, skip the download (cache).
  - If `max_seconds` is set, analysis stops at that many seconds (see processor change below). The full file is still downloaded, because a partial download needs ffmpeg.
- **Live stream (`is_live`):**
  - Take the direct stream URL from the chosen format (`info["url"]`).
  - Open it with `cv2.VideoCapture`, record `max_seconds or 60` seconds of frames with `cv2.VideoWriter` (mp4v) to `out_dir/<video_id>_live_<timestamp>.mp4`, then return that file.
- **Error mapping:** any `yt_dlp.utils.DownloadError` (private, removed, geo-blocked, network) becomes a `YouTubeError` with a short Arabic message plus the original reason.

### UI (`app.py`, page «تحليل فيديو»)

- **Source options:** `["ملف فيديو", "رابط يوتيوب", "كاميرا"]`.
- **For «رابط يوتيوب»:**
  - URL `text_input`.
  - `number_input` «حلّل أول N دقائق (0 = الكل)».
  - Button «⬇ جلب الفيديو», which calls `fetch_youtube` inside a spinner.
  - The result is stored in `st.session_state.yt_video`, so Streamlit reruns don't fetch again.
- **Defaults:** if the location field is empty, the video title is used as the location label. `file_name` is stored as the YouTube title.
- **Line preview:** works the same as for uploaded files, because the source is now a local mp4.
- **Errors:** `YouTubeError` is shown with `st.error`.

### CLI (`main.py`)

- If `--source` is a YouTube URL, call `fetch_youtube` first into `uploads/youtube/`.
- New option `--max-seconds`.

### Processor change

- `TrafficProcessor` accepts optional `max_seconds` and `source_url`. The frame loop stops when `time_sec > max_seconds`.
- `source_url` and a display name are passed to `db.add_video`.

## 2. Heatmap & trajectories — `heatmap.py` (new)

### API (pure functions plus one small class, no Streamlit or DB)

```python
class TrafficHeatmap:
    def __init__(self, frame_shape, scale=0.25)
    def add(self, track_id, class_name, point)   # point = (x, y) in full-frame pixels
    def render_heatmap(self, background) -> np.ndarray   # BGR, same size as background
    def render_paths(self, background) -> np.ndarray
```

### Accumulation

- Keeps a `float32` grid of size `(h*scale, w*scale)`.
- Each `add` increments the cell under the point. The point used is the **bottom-centre** of the box, `((x1+x2)/2, y2)`, where the vehicle touches the road.
- Each track keeps a list of full-resolution points, sampled every frame. A point is skipped if it is less than 3 px from the previous one, to keep lists small.

### `render_heatmap`

1. Gaussian blur the grid.
2. Normalise to 0–255.
3. Apply `cv2.COLORMAP_JET`.
4. Resize to the frame size.
5. Alpha-blend over a darkened background, only where intensity > 0, so empty road stays visible.
6. Return the background unchanged if the grid is empty.

### `render_paths`

- Draws each track with ≥ 2 points as an anti-aliased polyline, using the existing `CLASS_COLORS` (moved into `heatmap.py` or imported from `processor.py`; whichever import direction avoids a cycle — `processor.py` imports from `heatmap.py`).

### Integration in `processor.py`

- The heatmap is created after the first frame size is known.
- For every detection, call `heatmap.add(...)`.
- The first processed frame is kept as `background`.
- **In `finally`** (so a stopped or partial run still produces images, if at least one frame was processed):
  - Write `heatmaps/v{video_id}_heat.png` and `heatmaps/v{video_id}_paths.png`.
  - Call `db.set_video_images(video_id, heat_path, paths_path)`.
- The directory comes from a new config key `heatmaps_dir: heatmaps`, added to `DEFAULTS` and `config.yaml`.
- The final `duration_sec` (last `time_sec`) is saved with `db.set_video_duration` in the same place.

### UI

- **«الإحصائيات» page:** a new row with two images, «خريطة الكثافة» and «مسارات المركبات», shown only if the files exist.

## 3. Database changes — `database.py`

### Migration

The new `videos` columns are `source_url TEXT`, `duration_sec REAL`, `heatmap_path TEXT` and `paths_path TEXT`.

- After `executescript(SCHEMA)`, read `PRAGMA table_info(videos)`.
- `ALTER TABLE videos ADD COLUMN ...` for any column that is missing.
- Existing `traffic.db` data is kept.
- `SCHEMA` is also updated, so new databases are created with the columns.

### Method changes

- `add_video(file_name, location, fps, source_url=None)`
- `set_video_images(video_id, heatmap_path, paths_path)`
- `set_video_duration(video_id, duration_sec)`

### `video_summaries() -> DataFrame`

One row per video:

| Column | Meaning |
| --- | --- |
| `id`, `file_name`, `location`, `source_url`, `processed_at`, `duration_sec`, `heatmap_path`, `paths_path` | from `videos` |
| `total` | count of vehicles |
| `avg_speed` | mean of non-null `speed_kmh` |
| `max_speed` | highest `speed_kmh` |
| `speeding` | sum of `is_speeding` |
| `peak_visible` | max of `congestion.vehicle_count` |

Built from LEFT JOINs and subqueries, so videos with zero vehicles still appear.

### `overall_summary() -> dict`

Keys: `videos`, `vehicles`, `avg_speed` (over all measured vehicles), `speeding`, `speeding_pct`. Works on an empty database (zeros or `None`).

## 4. Pages — `app.py`

### Page order

نظرة عامة (default)، تحليل فيديو، الإحصائيات، مقارنة، المركبات المسرعة، الإعدادات.

### «نظرة عامة» (Overview)

- If there are no videos, show an info message pointing to «تحليل فيديو».
- **KPI row:** عدد الفيديوهات، إجمالي المركبات، متوسط السرعة، نسبة المسرعة.
- **Charts:**
  - Bar chart of total vehicles per location (`location`, falling back to `file_name`).
  - Pie chart of vehicle types across all videos (new `db.type_counts()` → DataFrame `vehicle_type, count`).
- **Table:** `video_summaries()` with Arabic column names. YouTube rows show a link column (`st.column_config.LinkColumn`).

### «مقارنة» (Comparison)

- Needs ≥ 2 videos, otherwise show an info message.
- Two selectboxes (A, B); B defaults to a different video than A.
- **Metrics:** two columns with `st.metric` for total, average speed, speeding, and peak congestion.
- **Vehicles per minute:** compared as *vehicles per minute* (total ÷ duration in minutes) so videos of different length are fair. The `delta` on B shows the difference from A.
- **Charts:**
  - Grouped bar chart of type distribution (A vs B).
  - Overlaid speed histogram (`barmode="overlay"`, opacity 0.6).
  - Line chart of vehicles per minute, two series.
- **Images:** both heatmaps side by side, if present.

## 5. Error handling

- **YouTube failures:** shown as `st.error` with the Arabic message. They never crash the page.
- **Live stream that cannot be opened, or 0 frames recorded:** `YouTubeError`.
- **Heatmap writing:** failures are caught and logged with `print` (as in the existing CLI style), so a failed image never loses the counting results.
- **Missing image files:** UI pages check `Path(...).exists()` before showing them.

## 6. Testing (`tests/`)

All tests run offline.

- `tests/test_youtube.py`:
  - `is_youtube_url` and `extract_video_id` for watch, youtu.be, shorts, live and embed links, links with extra query parameters, and invalid links.
  - `fetch_youtube` with an invalid URL raises `YouTubeError` without network access.
- `tests/test_heatmap.py`:
  - Accumulating points produces its maximum where points were added.
  - The render output has the same shape as the background.
  - An empty heatmap returns the background unchanged.
  - Paths are drawn only for tracks with ≥ 2 points.
- `tests/test_logic.py` (extended):
  - Migration adds the new columns to an old-schema database.
  - `video_summaries` counts are correct, including a video with no vehicles.
  - `overall_summary` works on an empty database.
- **Manual end-to-end:** run the Streamlit app through the preview, fetch one short public YouTube traffic video with a 1-minute limit, then check the Overview, Statistics (heatmap shown) and Comparison pages.

## 7. Documentation

- **README:** new sections on analysing a YouTube link (UI and CLI), the heatmap, and the Overview and Comparison pages.
- **Note:** respect YouTube's terms. The feature is for analysing public traffic footage for research or education.
- **`.gitignore`:** add `heatmaps/` and `uploads/youtube/`.
