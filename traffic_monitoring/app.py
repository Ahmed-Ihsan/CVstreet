"""لوحة التحكم — شغّلها بالأمر:  streamlit run app.py"""

import os
from pathlib import Path

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

import samples
import ui
from analytics import fmt, image_exists, per_minute_counts, rate_per_minute, time_buckets
from database import Database
from model_info import available_models, pothole_model_info
from pothole_processor import PotholeProcessor, draw_roi
from processor import TrafficProcessor, draw_lines, read_first_frame
from settings import load_config, save_config
from youtube import DEFAULT_POTHOLE_URL, DEFAULT_URL, YouTubeError, fetch_youtube, find_downloaded

BASE_DIR = Path(__file__).parent
os.chdir(BASE_DIR)  # حتى تُحفظ قاعدة البيانات والصور داخل مجلد المشروع
UPLOADS_DIR = BASE_DIR / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)

TYPE_AR = {"car": "سيارة", "motorcycle": "دراجة نارية", "bus": "حافلة", "truck": "شاحنة"}
LEVEL_AR = {"light": "خفيف", "medium": "متوسط", "heavy": "شديد"}
DIRECTION_AR = {"down": "نزولًا", "up": "صعودًا"}
PAGES = {
    "نظرة عامة": "space_dashboard",
    "تحليل فيديو": "videocam",
    "الإحصائيات": "monitoring",
    "مقارنة": "compare_arrows",
    "المركبات المسرعة": "speed",
    "الحفر": "warning",
    "الإعدادات": "tune",
}
SRC_SAMPLE, SRC_FILE, SRC_YOUTUBE, SRC_CAMERA = "مقطع تجريبي", "ملف فيديو", "رابط يوتيوب", "كاميرا"
LINE_KEYS = ("count_line_y", "speed_line_a_y", "speed_line_b_y")

st.set_page_config(page_title="المراقبة المرورية", page_icon=":material/traffic:", layout="wide")
ui.inject()


@st.cache_resource
def get_db(path):
    return Database(path)


if "config" not in st.session_state:
    st.session_state.config = load_config()
config = st.session_state.config
db = get_db(config["database_path"])


# ---------------------------------------------------------------- صور المقاطع
@st.cache_data(show_spinner=False, max_entries=48)
def poster_b64(path, mtime, at_sec=5.0, lines=None, roi_top=None, width=960):
    """إطار من المقطع عند الثانية at_sec، مع خطوط العدّ أو منطقة الاستبعاد إن طُلبت. mtime لتجديد الذاكرة."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps * at_sec))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    if lines:
        frame = draw_lines(frame, dict(zip(LINE_KEYS, lines)))
    if roi_top:
        frame = draw_roi(frame, int(roi_top * frame.shape[0]))
    return ui.encode_jpeg(frame, width)


def poster(path, **kwargs):
    p = Path(path)
    return poster_b64(str(p), p.stat().st_mtime, **kwargs) if p.exists() else None


@st.cache_data(show_spinner=False, max_entries=8)
def _sample_meta(path, mtime):
    return samples.video_meta(path)


def sample_meta(sample):
    return _sample_meta(str(sample.path), sample.path.stat().st_mtime)


def line_values(cfg):
    return tuple(float(cfg[k]) for k in LINE_KEYS)


def video_name(row):
    """الاسم العربي للمقطع التجريبي بدل عنوان يوتيوب الإنجليزي."""
    return samples.display_name(row.file_name, getattr(row, "source_url", None))


def video_labels(videos):
    labels = {}
    for row in videos.itertuples():
        name = video_name(row)
        place = row.location if row.location and row.location not in (row.file_name, name) else None
        labels[row.id] = f"#{row.id}  {name}" + (f"، {place}" if place else "") + f"  (\u2066{row.processed_at[:16]}\u2069)"
    return labels


# ---------------------------------------------------------------- الشريط الجانبي
ui.sidebar_brand()
page = st.sidebar.radio("الصفحة", list(PAGES), format_func=lambda p: f":material/{PAGES[p]}: {p}",
                        label_visibility="collapsed")
_model = pothole_model_info(config["pothole_model"])
ui.sidebar_status([
    ("نموذج المركبات", Path(config["model"]).stem, (BASE_DIR / config["model"]).exists()),
    ("نموذج الحفر", "جاهز" if _model["exists"] else "غير موجود", _model["exists"]),
    ("حدّ السرعة", f'{config["speed_limit_kmh"]} كم/س', True),
])


# ---------------------------------------------------------------- نظرة عامة
def page_overview():
    ui.page_header("نظرة عامة", "حصيلة كل الفيديوهات التي حُلِّلت حتى الآن.")
    summaries = db.video_summaries()
    if summaries.empty:
        ui.empty("لا توجد نتائج بعد", "حلّل أول فيديو من صفحة «تحليل فيديو» لتظهر الحصيلة هنا.")
        return

    overall = db.overall_summary()
    latest = summaries.sort_values("id").iloc[-1]
    sample = next((s for s in samples.SAMPLES.values() if s.url == latest["source_url"]), None)
    image = poster(sample.path, lines=line_values(config)) if sample and sample.path.exists() else None
    if image is None and image_exists(latest["heatmap_path"]):
        image = ui.encode_jpeg(cv2.imread(latest["heatmap_path"]))

    cam_col, kpi_col = st.columns([1.25, 1], gap="large")
    with cam_col:
        meta = (f'آخر تحليل <span class="tm-num">{latest["processed_at"][:16]}</span>، '
                f'<span class="tm-num">{int(latest["total"])}</span> مركبة')
        ui.camera(image, video_name(latest), meta)
    with kpi_col:
        ui.kpis([
            ("الفيديوهات المحلَّلة", overall["videos"], None, None),
            ("إجمالي المركبات", overall["vehicles"], None, "count"),
            ("متوسط السرعة", fmt(overall["avg_speed"]), "كم/س", "speed"),
            ("نسبة المسرعة", f"{overall['speeding_pct']:.1f}", "%", "alert"),
        ], layout="pair")
        potholes = db.get_potholes()
        if not potholes.empty:
            ui.kpis([
                ("حفر مسجَّلة", len(potholes), None, "hazard"),
                ("بانتظار المراجعة", int((potholes["status"] == "pending").sum()), None, "count"),
                ("مؤكدة", int((potholes["status"] == "confirmed").sum()), None, "go"),
            ], layout="trio")

    left, right = st.columns(2, gap="large")
    per_video = summaries.sort_values("id").assign(الفيديو=lambda d: "#" + d["id"].astype(str))
    fig = px.bar(per_video, x="الفيديو", y="total", title="المركبات في كل تحليل",
                 labels={"total": "المركبات"}, color_discrete_sequence=[ui.OCHRE], text="total")
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(title=None, type="category")
    ui.chart(fig, left)
    types = db.type_counts()
    if not types.empty:
        types["النوع"] = types["vehicle_type"].map(TYPE_AR).fillna(types["vehicle_type"])
        total = types["count"].sum()
        types["الوسيلة"] = types.apply(lambda r: f"\u200f{r['النوع']}  {100 * r['count'] / total:.0f}%\u200f", axis=1)
        fig = px.pie(types, names="الوسيلة", values="count", title="أنواع المركبات", hole=0.62)
        fig.update_traces(textinfo="none", sort=False)
        fig.update_layout(legend=dict(orientation="v", y=0.5, yanchor="middle", x=1.02, xanchor="left"))
        ui.chart(fig, right)

    ui.section("كل الفيديوهات")
    table = summaries.assign(الاسم=[video_name(r) for r in summaries.itertuples()])
    table = table[["id", "الاسم", "total", "avg_speed", "max_speed", "speeding", "peak_visible", "processed_at",
                   "source_url"]].rename(columns={
        "id": "#", "total": "المركبات", "avg_speed": "متوسط السرعة", "max_speed": "أعلى سرعة",
        "speeding": "المسرعة", "peak_visible": "أقصى ازدحام", "processed_at": "التاريخ", "source_url": "الرابط",
    })
    st.dataframe(
        table.round({"متوسط السرعة": 1, "أعلى سرعة": 1}),
        hide_index=True,
        column_config={"الرابط": st.column_config.LinkColumn("الرابط", display_text="فتح")},
    )


# ---------------------------------------------------------------- مقارنة
def page_compare():
    ui.page_header("مقارنة فيديوهين", "ضع موقعين أو فترتين جنبًا إلى جنب. الفرق يُحسب من A إلى B.")
    summaries = db.video_summaries()
    if len(summaries) < 2:
        ui.empty("تحتاج إلى فيديوهين محلَّلين", "حلّل فيديو آخر من صفحة «تحليل فيديو» ثم عد إلى هنا.")
        return

    labels = video_labels(summaries)
    ids = list(labels)
    col_a, col_b = st.columns(2, gap="large")
    id_a = col_a.selectbox("الفيديو A", ids, index=0, format_func=labels.get)
    id_b = col_b.selectbox("الفيديو B", ids, index=1, format_func=labels.get)
    rows = summaries.set_index("id")
    a, b = rows.loc[id_a], rows.loc[id_b]

    def values(row):
        return {
            "المركبات": row["total"],
            "مركبة في الدقيقة": rate_per_minute(row["total"], row["duration_sec"]),
            "متوسط السرعة (كم/س)": None if pd.isna(row["avg_speed"]) else row["avg_speed"],
            "المسرعة": row["speeding"],
            "أقصى ازدحام": row["peak_visible"],
        }

    worse_when_up = {"المسرعة", "أقصى ازدحام"}  # الزيادة فيهما سيئة، وباقي المقاييس وصف لا حكم
    vals_a, vals_b = values(a), values(b)
    table = []
    for name in vals_a:
        va, vb = vals_a[name], vals_b[name]
        digits = 0 if name in ("المركبات", "المسرعة", "أقصى ازدحام") else 1
        if va is None or vb is None:
            delta, verdict = "—", None
        else:
            diff = round(float(vb - va), digits)
            delta = "بلا تغيير" if diff == 0 else f"{diff:+.{digits}f}"
            verdict = "flat" if diff == 0 or name not in worse_when_up else ("bad" if diff > 0 else "good")
        table.append((name, fmt(va, digits), fmt(vb, digits), delta, verdict))
    ui.compare_table(table)

    vehicles = []
    for tag, video_id in (("A", id_a), ("B", id_b)):
        v = db.get_vehicles(video_id)
        v["الفيديو"] = tag
        vehicles.append(v)
    both = pd.concat(vehicles, ignore_index=True)
    if both.empty:
        ui.empty("لا توجد مركبات معدودة", "لم يُعدّ أي مركبة في الفيديوهين. راجع موقع خط العدّ في الإعدادات.")
        return
    both["النوع"] = both["vehicle_type"].map(TYPE_AR).fillna(both["vehicle_type"])
    colors = dict(color_discrete_map=ui.VIDEO_COLORS, category_orders={"الفيديو": ["A", "B"]})

    left, right = st.columns(2, gap="large")
    ui.chart(px.histogram(both, x="النوع", color="الفيديو", barmode="group", title="المركبات حسب النوع",
                          **colors).update_yaxes(title="عدد المركبات").update_xaxes(title=None), left)
    speeds = both.dropna(subset=["speed_kmh"])
    if not speeds.empty:
        ui.chart(px.histogram(speeds, x="speed_kmh", color="الفيديو", barmode="overlay", opacity=0.7,
                              nbins=20, title="توزيع السرعات", labels={"speed_kmh": "السرعة (كم/س)"},
                              **colors).update_yaxes(title="عدد المركبات"), right)

    short_clips = all(v.empty or v["time_sec"].max() < 120 for v in vehicles)
    if short_clips:  # دقيقة واحدة تعطي نقطة واحدة، فنعدّ كل 10 ثوانٍ
        over_time = pd.concat([time_buckets(v, 10).assign(الفيديو=v["الفيديو"].iloc[0]) for v in vehicles
                               if not v.empty], ignore_index=True)
        x, title, x_label = "start", "عدد المركبات كل 10 ثوانٍ", "الثانية"
    else:
        over_time = pd.concat([per_minute_counts(v).assign(الفيديو=v["الفيديو"].iloc[0]) for v in vehicles
                               if not v.empty], ignore_index=True)
        x, title, x_label = "minute", "عدد المركبات في كل دقيقة", "الدقيقة"
    fig = px.line(over_time, x=x, y="count", color="الفيديو", markers=True, title=title,
                  labels={x: x_label, "count": "العدد"}, **colors)
    fig.update_traces(line=dict(width=2.5))
    ui.chart(fig, height=300)

    images = [(tag, row["heatmap_path"]) for tag, row in (("A", a), ("B", b))]
    if any(image_exists(path) for _, path in images):
        ui.section("خريطة الكثافة")
        for col, (tag, path) in zip(st.columns(2, gap="large"), images):
            if image_exists(path):
                col.image(path, caption=f"الفيديو {tag}")


# ---------------------------------------------------------------- تحليل فيديو
def live_kpis_potholes(stats):
    return ui.kpis_html([
        ("الحفر المسجَّلة", stats["total"], None, "hazard"),
        ("الظاهرة الآن", stats["visible"], None, "count"),
        ("سرعة المعالجة", f"{stats['processing_fps']:.1f}", "إطار/ث", "speed"),
    ], layout="vertical")


def live_kpis(stats):
    return ui.kpis_html([
        ("إجمالي المركبات", stats["total"], None, "count"),
        ("المسرعة", stats["speeding"], None, "alert"),
        ("الازدحام", LEVEL_AR[stats["congestion"]], None, "go"),
        ("سرعة المعالجة", f"{stats['processing_fps']:.1f}", "إطار/ث", "speed"),
    ], layout="vertical")


def pothole_settings(source, source_type, sample):
    """بطاقة الموديل وإعدادات الكشف لهذا التحليل. تُرجع (معلومات الموديل، إعدادات التشغيل)."""
    info = pothole_model_info(config["pothole_model"])
    ui.model_card(info)
    run_config = dict(config)
    with st.expander("إعدادات الكشف لهذا التحليل", icon=":material/tune:"):
        run_config["pothole_confidence"] = st.slider(
            "أقل ثقة للكشف", 0.1, 0.9, float(config["pothole_confidence"]), 0.05, key="run_pothole_conf",
            help="ارفعها لتقليل الإنذارات الكاذبة، واخفضها إذا فاتته حفر")
        run_config["pothole_roi_top"] = st.slider(
            "استبعاد أعلى الصورة", 0.0, 0.7, float(config["pothole_roi_top"]), 0.05, key="run_pothole_roi",
            help="منطقة السماء والأشجار؛ لا يُكشف فيها شيء")
        if sample:
            ui.image(poster(sample.path, roi_top=run_config["pothole_roi_top"]))
            st.caption("المنطقة المعتّمة مستبعدة من الكشف.")
        elif source and source_type != SRC_CAMERA:
            frame = read_first_frame(source)
            if frame is not None:
                st.image(draw_roi(frame, int(run_config["pothole_roi_top"] * frame.shape[0])), channels="BGR")
                st.caption("المنطقة المعتّمة مستبعدة من الكشف.")
    return info, run_config


def lines_preview(source, source_type, sample):
    with st.expander("معاينة مواقع الخطوط", icon=":material/straighten:"):
        if sample:
            ui.image(poster(sample.path, lines=line_values(config)))
        else:
            frame = read_first_frame(source)
            if frame is None:
                st.caption("تعذّرت قراءة أول إطار من الفيديو.")
                return
            st.image(draw_lines(frame, config), channels="BGR")
        st.caption("الأصفر خط العدّ، والسماويان خطا السرعة. عدّلها من صفحة الإعدادات.")


def page_analyze():
    ui.page_header("تحليل فيديو", "اختر ما تريد كشفه ومن أين يأتي الفيديو، ثم ابدأ. تُحفظ النتائج تلقائيًا.")

    ui.step(1, "ما الذي تريد كشفه؟")
    task = st.segmented_control("نوع التحليل", ["مركبات", "حفر"], default="مركبات", label_visibility="collapsed",
                                help="حفر: يستخدم موديل كشف الحفر من الإعدادات") or "مركبات"
    task = "potholes" if task == "حفر" else "vehicles"
    sample = samples.available(task)

    ui.step(2, "من أين الفيديو؟")
    options = ([SRC_SAMPLE] if sample else []) + [SRC_FILE, SRC_YOUTUBE, SRC_CAMERA]
    source_type = st.segmented_control("مصدر الفيديو", options, default=options[0],
                                       label_visibility="collapsed", key=f"src_{task}") or options[0]
    source, yt_video, max_seconds, minutes_col = None, None, None, None
    using_sample = source_type == SRC_SAMPLE and sample is not None

    if using_sample:
        meta = sample_meta(sample)
        specs = [("المدة", samples.duration_text(meta[0])), ("الدقة", f"{meta[1]}×{meta[2]}"),
                 ("الإطارات", f"{meta[3]:.0f} في الثانية")] if meta else []
        ui.sample_card(poster(sample.path, width=480), sample.title, sample.scene, specs)
        source = str(sample.path)
        if st.toggle("شغّل المقطع هنا", key=f"play_{task}"):
            st.video(source, muted=True)
    elif source_type == SRC_YOUTUBE:
        url_col, minutes_col = st.columns([3, 1], gap="medium")
        url = url_col.text_input("رابط فيديو يوتيوب", value=DEFAULT_POTHOLE_URL if task == "potholes" else DEFAULT_URL,
                                 placeholder="https://www.youtube.com/watch?v=...").strip()
        downloaded = find_downloaded(url, UPLOADS_DIR / "youtube")  # نُزِّل سابقًا: لا حاجة للجلب
        if not downloaded and st.button("جلب الفيديو", icon=":material/download:", disabled=not url):
            try:
                with st.spinner("جارٍ جلب الفيديو من يوتيوب..."):
                    st.session_state.yt_video = fetch_youtube(url, UPLOADS_DIR / "youtube")
            except YouTubeError as err:
                st.session_state.pop("yt_video", None)
                st.error(str(err))
        cached = downloaded or st.session_state.get("yt_video")
        if cached and cached.url == url:
            yt_video, source = cached, str(cached.path)
            title = samples.TITLE_BY_URL.get(url, yt_video.title)
            st.success(f"جاهز للتحليل: {title}" + (" (مقطع مسجَّل من بث مباشر)" if yt_video.is_live else ""),
                       icon=":material/check_circle:")
    elif source_type == SRC_FILE:
        uploaded = st.file_uploader("ارفع فيديو مرور", type=["mp4", "avi", "mov", "mkv"])
        if uploaded:
            path = UPLOADS_DIR / uploaded.name
            if not path.exists() or path.stat().st_size != uploaded.size:
                path.write_bytes(uploaded.getbuffer())
            source = str(path)
    else:
        source = st.text_input("رقم كاميرا الويب (0) أو رابط RTSP", value="0")

    if not source:
        ui.empty("لم يُختَر فيديو بعد", "ارفع ملفًا، أو اضغط «جلب الفيديو» لرابط يوتيوب، أو أدخل رقم الكاميرا.")
        return

    ui.step(3, "اضبط التحليل")
    loc_col, min_col = st.columns([3, 1], gap="medium")
    location = loc_col.text_input("الموقع (اختياري)", placeholder="مثال: تقاطع الجامعة")
    if source_type != SRC_CAMERA:
        minutes = min_col.number_input("حلّل أول N دقائق", 0, 120, 1, help="0 = الفيديو كاملًا")
        max_seconds = minutes * 60 or None

    pothole_info, run_config = None, config
    if task == "potholes":
        pothole_info, run_config = pothole_settings(source, source_type, sample if using_sample else None)
    elif source_type != SRC_CAMERA:
        lines_preview(source, source_type, sample if using_sample else None)

    col_start, col_stop, _ = st.columns([2, 2, 3])
    start = col_start.button("ابدأ التحليل", type="primary", icon=":material/play_arrow:", width="stretch",
                             disabled=bool(pothole_info and not pothole_info["exists"]))
    col_stop.button("إيقاف", icon=":material/stop:", width="stretch")  # الضغط يعيد تشغيل الصفحة فيتوقف التحليل

    if not start:
        return

    extra = {"max_seconds": max_seconds}
    title = location or "تحليل مباشر"
    if using_sample:
        extra.update(source_url=sample.url, display_name=sample.title)
        location = location or sample.title
        title = location
    elif yt_video:
        name = samples.TITLE_BY_URL.get(yt_video.url, yt_video.title)
        extra.update(source_url=yt_video.url, display_name=name)
        location = location or name
        title = location

    road_slot = st.empty()
    road_slot.markdown(ui.road_html(running=True), unsafe_allow_html=True)
    progress = st.progress(0.0)
    view_col, kpi_col = st.columns([2.6, 1], gap="large")
    with view_col:
        bar_slot = st.empty()
        bar_slot.markdown(ui.livebar_html(title, live=True), unsafe_allow_html=True)
        frame_slot = st.empty()
    kpi_slot = kpi_col.empty()

    if task == "potholes":
        processor, kpis_for = PotholeProcessor(run_config, db, source, location, **extra), live_kpis_potholes
    else:
        processor, kpis_for = TrafficProcessor(config, db, source, location, **extra), live_kpis
    stats = None
    try:
        with st.spinner("جارٍ تحميل النموذج والتحليل..."):
            for i, (frame, stats) in enumerate(processor.run()):
                if i % 2 == 0:  # عرض إطار من كل اثنين لتسريع الواجهة
                    frame_slot.image(frame, channels="BGR")
                    kpi_slot.markdown(kpis_for(stats), unsafe_allow_html=True)
                    if stats["total_frames"]:
                        progress.progress(min(stats["frame_idx"] / stats["total_frames"], 1.0))
    except RuntimeError as err:
        road_slot.empty()
        bar_slot.empty()
        st.error(str(err))
        return

    road_slot.markdown(ui.road_html(), unsafe_allow_html=True)
    bar_slot.markdown(ui.livebar_html(title, live=False), unsafe_allow_html=True)
    progress.progress(1.0)
    if stats and task == "potholes":
        kpi_slot.markdown(kpis_for(stats), unsafe_allow_html=True)
        st.success(f"اكتمل التحليل: سُجِّلت {stats['total']} حفرة. راجعها في صفحة «الحفر».",
                   icon=":material/check_circle:")
    elif stats:
        kpi_slot.markdown(kpis_for(stats), unsafe_allow_html=True)
        st.success(f"اكتمل التحليل: {stats['total']} مركبة، منها {stats['speeding']} مسرعة. "
                   "التفاصيل في صفحة «الإحصائيات».", icon=":material/check_circle:")


# ---------------------------------------------------------------- الإحصائيات
def page_stats():
    ui.page_header("الإحصائيات", "تفاصيل فيديو واحد: الأنواع، السرعات، والازدحام عبر الزمن.")
    videos = db.list_videos()
    if videos.empty:
        ui.empty("لا توجد نتائج بعد", "حلّل فيديو من صفحة «تحليل فيديو» أولًا.")
        return

    labels = video_labels(videos)
    video_id = st.selectbox("الفيديو", list(labels), format_func=labels.get)
    vehicles = db.get_vehicles(video_id)
    congestion = db.get_congestion(video_id)

    if vehicles.empty:
        ui.empty("لم تُعدّ أي مركبة في هذا الفيديو", "تأكد أن خط العدّ يقطع الطريق، من صفحة الإعدادات.")
        return

    speeds = vehicles["speed_kmh"].dropna()
    ui.kpis([
        ("إجمالي المركبات", len(vehicles), None, "count"),
        ("متوسط السرعة", f"{speeds.mean():.1f}" if not speeds.empty else "—", "كم/س", "speed"),
        ("أعلى سرعة", f"{speeds.max():.1f}" if not speeds.empty else "—", "كم/س", "speed"),
        ("المسرعة", int(vehicles["is_speeding"].sum()), None, "alert"),
    ])

    vehicles["النوع"] = vehicles["vehicle_type"].map(TYPE_AR).fillna(vehicles["vehicle_type"])
    vehicles["الاتجاه"] = vehicles["direction"].map(DIRECTION_AR)
    vehicles["الدقيقة"] = (vehicles["time_sec"] // 60).astype(int)

    left, right = st.columns(2, gap="large")
    by_type = vehicles["النوع"].value_counts().reset_index()
    by_type.columns = ["النوع", "العدد"]
    fig = px.bar(by_type, x="النوع", y="العدد", title="المركبات حسب النوع", text="العدد",
                 color_discrete_sequence=[ui.OCHRE])
    fig.update_traces(textposition="outside", cliponaxis=False)
    ui.chart(fig.update_xaxes(title=None), left)
    if vehicles["الدقيقة"].nunique() > 1:
        per_minute = vehicles.groupby("الدقيقة").size().reset_index(name="العدد")
        fig = px.line(per_minute, x="الدقيقة", y="العدد", markers=True, title="المركبات في كل دقيقة",
                      color_discrete_sequence=[ui.GREEN])
    else:  # مقطع أقصر من دقيقتين: نقطة واحدة لا تقول شيئًا، فنعدّ كل 10 ثوانٍ
        per_10s = time_buckets(vehicles, 10).rename(columns={"start": "الثانية", "count": "العدد"})
        fig = px.bar(per_10s, x="الثانية", y="العدد", title="المركبات كل 10 ثوانٍ", color_discrete_sequence=[ui.GREEN])
    ui.chart(fig, right)

    left, right = st.columns(2, gap="large")
    if not speeds.empty:
        fig = px.histogram(vehicles.dropna(subset=["speed_kmh"]), x="speed_kmh", nbins=20,
                           title="توزيع السرعات", labels={"speed_kmh": "السرعة (كم/س)"},
                           color_discrete_sequence=[ui.CYAN])
        fig.update_yaxes(title="عدد المركبات")
        fig.add_vline(x=config["speed_limit_kmh"], line_color=ui.RED, line_dash="dash", line_width=2,
                      annotation_text=f'الحد {config["speed_limit_kmh"]}', annotation_position="top right",
                      annotation_font_color=ui.RED)
        ui.chart(fig, left)
    if not congestion.empty:
        fig = px.area(congestion, x="time_sec", y="vehicle_count", title="المركبات الظاهرة معًا (الازدحام)",
                      labels={"time_sec": "الثانية", "vehicle_count": "عدد المركبات"},
                      color_discrete_sequence=[ui.GREEN])
        fig.update_traces(line=dict(width=1.5))
        ui.chart(fig, right)

    info = db.get_video(video_id) or {}
    images = [(info.get("heatmap_path"), "خريطة الكثافة"), (info.get("paths_path"), "مسارات المركبات")]
    images = [(path, caption) for path, caption in images if image_exists(path)]
    if images:
        ui.section("أين تتحرك المركبات", "الكثافة تراكم المرور في كل نقطة، والمسارات خط سير كل مركبة.")
        for col, (path, caption) in zip(st.columns(2, gap="large"), images):
            col.image(path, caption=caption)

    ui.section("سجل المركبات", f"{len(vehicles)} مركبة")
    vehicles["plate_text"] = vehicles["plate_text"].fillna("—")
    table = vehicles[["track_id", "النوع", "الاتجاه", "speed_kmh", "time_sec", "plate_text"]].rename(
        columns={"track_id": "رقم التتبع", "speed_kmh": "السرعة (كم/س)", "time_sec": "الثانية", "plate_text": "اللوحة"}
    )
    st.dataframe(table.round({"السرعة (كم/س)": 1, "الثانية": 1}), hide_index=True,
                 column_config={"السرعة (كم/س)": st.column_config.NumberColumn(format="%.1f")})
    st.download_button(
        "تصدير CSV",
        table.to_csv(index=False).encode("utf-8-sig"),  # utf-8-sig حتى تظهر العربية في Excel
        file_name=f"traffic_video_{video_id}.csv",
        mime="text/csv",
        icon=":material/download:",
    )


# ---------------------------------------------------------------- المسرعة
CARD_PAGE_SIZE = 12


def more_button(key, remaining):
    """زر «عرض المزيد»؛ يزيد العدد المعروض بمقدار صفحة."""
    if remaining > 0 and st.button(f"عرض المزيد ({remaining} متبقية)", icon=":material/expand_more:", key=f"more_{key}"):
        st.session_state[key] = st.session_state.get(key, CARD_PAGE_SIZE) + CARD_PAGE_SIZE
        st.rerun()


def page_speeding():
    limit = config["speed_limit_kmh"]
    ui.page_header("المركبات المسرعة", f"كل مركبة تجاوزت {limit} كم/س، مع لقطة لحظة المخالفة.")
    speeding = db.get_speeding()
    if speeding.empty:
        ui.empty("لا توجد مخالفات", f"لم تتجاوز أي مركبة {limit} كم/س. يمكنك تعديل حدّ السرعة من الإعدادات.")
        return

    ids = sorted(speeding["video_id"].unique(), reverse=True)
    col_video, col_sort = st.columns([3, 2], gap="medium")
    choice = col_video.selectbox("الفيديو", [None] + ids,
                                 format_func=lambda v: "كل الفيديوهات" if v is None else f"الفيديو #{v}")
    order = col_sort.selectbox("الترتيب", ["الأسرع أولًا", "حسب وقت المخالفة"])
    shown = speeding if choice is None else speeding[speeding["video_id"] == choice]
    shown = (shown.sort_values("speed_kmh", ascending=False) if order == "الأسرع أولًا"
             else shown.sort_values(["video_id", "time_sec"]))

    ui.kpis([("عدد المخالفات", len(shown), None, "alert"),
             ("أعلى سرعة", f"{shown['speed_kmh'].max():.0f}", "كم/س", "speed"),
             ("متوسط التجاوز", f"{(shown['speed_kmh'] - limit).mean():.1f}", "كم/س", "count"),
             ("حدّ السرعة", limit, "كم/س", None)])

    key = "speeding_limit"
    count = st.session_state.get(key, CARD_PAGE_SIZE)
    cols = st.columns(4, gap="medium")
    for i, row in enumerate(shown.head(count).itertuples()):
        with cols[i % 4]:
            ui.speeding_case(row.speed_kmh, limit, TYPE_AR.get(row.vehicle_type, row.vehicle_type), row.video_id,
                             row.time_sec, row.snapshot_path if image_exists(row.snapshot_path) else None,
                             row.plate_text)
    more_button(key, len(shown) - count)


# ---------------------------------------------------------------- الحفر
def review_pothole(row_id, status):
    db.set_pothole_status(row_id, status)
    st.toast({"confirmed": "أُكِّدت الحفرة", "rejected": "رُفضت الحفرة", "pending": "أُعيدت الحفرة للمراجعة"}[status],
             icon=":material/check_circle:")


def page_potholes():
    ui.page_header("الحفر المسجَّلة", "راجع كل حفرة كشفها الموديل: أكّدها أو ارفضها حتى تبقى النتائج موثوقة.")
    ui.model_card(pothole_model_info(config["pothole_model"]))
    videos = db.list_videos(task="potholes")
    if videos.empty:
        ui.empty("لا توجد حفر مسجَّلة بعد", "حلّل فيديو من صفحة «تحليل فيديو» واختر «حفر».")
        return

    labels = video_labels(videos)
    col_video, col_status, col_conf = st.columns([3, 2, 2], gap="medium")
    choice = col_video.selectbox("الفيديو", [None] + list(labels),
                                 format_func=lambda v: "كل الفيديوهات" if v is None else labels[v])
    status_choice = col_status.selectbox("الحالة", ["all"] + list(ui.STATUS_AR),
                                         format_func=lambda s: "كل الحالات" if s == "all" else ui.STATUS_AR[s])
    min_conf = col_conf.slider("أقل ثقة", 0, 100, 0, 5, format="%d%%") / 100

    scope = db.get_potholes(choice)
    counts = scope["status"].value_counts()
    confirmed, rejected = int(counts.get("confirmed", 0)), int(counts.get("rejected", 0))
    reviewed = confirmed + rejected
    ui.kpis([
        ("الحفر المسجَّلة", len(scope), None, "hazard"),
        ("بانتظار المراجعة", int(counts.get("pending", 0)), None, "count"),
        ("مؤكدة", confirmed, None, "go"),
        ("مرفوضة", rejected, None, None),
        ("الدقة بعد المراجعة", f"{100 * confirmed / reviewed:.0f}" if reviewed else "—", "%" if reviewed else None, None),
    ])
    if not reviewed:
        st.caption("الدقة بعد المراجعة تظهر عندما تؤكد أو ترفض حفرة واحدة على الأقل، وهي دقة الموديل الفعلية على فيديوهاتك.")

    potholes = scope[scope["confidence"] >= min_conf]
    if status_choice != "all":
        potholes = potholes[potholes["status"] == status_choice]
    if potholes.empty:
        ui.empty("لا توجد حفر بهذه الشروط", "غيّر الفيديو أو الحالة أو أقل ثقة لتظهر النتائج.")
        return

    order = {"pending": 0, "confirmed": 1, "rejected": 2}
    queue = potholes.assign(_order=potholes["status"].map(order)).sort_values(
        ["_order", "confidence"], ascending=[True, False])
    pending = int((potholes["status"] == "pending").sum())
    ui.section("طابور المراجعة", f"{pending} بانتظارك" if pending else "راجعت كل الحفر المعروضة")
    key = "pothole_limit"
    limit = st.session_state.get(key, CARD_PAGE_SIZE)
    cols = st.columns(3, gap="medium")
    for i, row in enumerate(queue.head(limit).itertuples()):
        with cols[i % 3]:
            ui.pothole_case(row.confidence, row.time_sec, row.video_id, row.status,
                            row.snapshot_path if image_exists(row.snapshot_path) else None)
            if row.status == "pending":
                ok_col, no_col = st.columns(2, gap="small")
                ok_col.button("تأكيد", key=f"ph_ok_{row.id}", icon=":material/check:", width="stretch",
                              type="primary", on_click=review_pothole, args=(row.id, "confirmed"))
                no_col.button("رفض", key=f"ph_no_{row.id}", icon=":material/close:", width="stretch",
                              on_click=review_pothole, args=(row.id, "rejected"))
            else:
                st.button("إعادة للمراجعة", key=f"ph_undo_{row.id}", icon=":material/undo:", width="stretch",
                          type="tertiary", on_click=review_pothole, args=(row.id, "pending"))
    more_button(key, len(queue) - limit)

    shown = potholes.assign(الحالة=potholes["status"].map(ui.STATUS_AR))
    status_colors = {ui.STATUS_AR[k]: v for k, v in ui.STATUS_COLORS.items()}
    ui.section("أين ومتى تظهر الحفر")
    left, right = st.columns(2, gap="large")
    for col, x, title, label, bins in ((left, "time_sec", "الحفر عبر زمن الفيديو", "الثانية", 12),
                                       (right, "confidence", "توزيع ثقة الكشف", "الثقة", 10)):
        fig = px.histogram(shown, x=x, color="الحالة", nbins=bins, title=title, labels={x: label},
                           color_discrete_map=status_colors,
                           category_orders={"الحالة": list(ui.STATUS_AR.values())})
        fig.update_yaxes(title="عدد الحفر")
        fig.update_layout(legend=dict(orientation="h", y=-0.3, yanchor="top", x=0.5, xanchor="center", title=None))
        ui.chart(fig, col, height=320)

    ui.section("سجل الحفر")
    table = shown[["video_id", "file_name", "time_sec", "confidence", "الحالة"]].rename(columns={
        "video_id": "الفيديو #", "file_name": "اسم الفيديو", "time_sec": "الثانية", "confidence": "الثقة %"})
    table["اسم الفيديو"] = table["اسم الفيديو"].map(samples.display_name)
    table["الثقة %"] = (table["الثقة %"] * 100).round(1)
    table["الثانية"] = table["الثانية"].round(1)
    st.dataframe(table, hide_index=True)
    st.download_button(
        "تصدير CSV",
        table.to_csv(index=False).encode("utf-8-sig"),
        file_name="potholes.csv" if choice is None else f"potholes_video_{choice}.csv",
        mime="text/csv",
        icon=":material/download:",
    )


# ---------------------------------------------------------------- الإعدادات
def page_settings():
    ui.page_header("الإعدادات", "تُطبَّق على التحليلات القادمة فقط، ولا تغيّر النتائج المحفوظة.")
    new = dict(config)
    tab_model, tab_lines, tab_potholes, tab_extra = st.tabs(
        ["النموذج", "الخطوط والسرعة", "كشف الحفر", "الإضافات"])

    with tab_model:
        col, _ = st.columns([1, 1])
        models = ["yolo11n.pt", "yolo11s.pt", "yolov8n.pt", "yolov8s.pt"]
        new["model"] = col.selectbox("نموذج YOLO", models,
                                     index=models.index(config["model"]) if config["model"] in models else 0,
                                     help="n أسرع، s أدق")
        new["confidence"] = col.slider("أقل ثقة للكشف", 0.1, 0.9, float(config["confidence"]), 0.05)
        new["frame_skip"] = col.number_input("تخطّي الإطارات (1 = بدون تخطٍّ)", 1, 5, int(config["frame_skip"]))

    with tab_lines:
        controls, preview = st.columns([1, 1.3], gap="large")
        with controls:
            ui.section("مواقع الخطوط", "نسبة من ارتفاع الصورة")
            new["count_line_y"] = st.slider("خط العدّ", 0.05, 0.95, float(config["count_line_y"]), 0.01)
            new["speed_line_a_y"] = st.slider("خط السرعة A", 0.05, 0.95, float(config["speed_line_a_y"]), 0.01)
            new["speed_line_b_y"] = st.slider("خط السرعة B", 0.05, 0.95, float(config["speed_line_b_y"]), 0.01)
            if abs(new["speed_line_a_y"] - new["speed_line_b_y"]) < 0.05:
                st.warning("خطا السرعة متقاربان جدًا؛ ستكون السرعة غير دقيقة.")
            ui.section("السرعة والازدحام")
            new["distance_m"] = st.number_input("المسافة الحقيقية بين خطي السرعة (متر)", 1.0, 200.0,
                                                float(config["distance_m"]))
            new["speed_limit_kmh"] = st.number_input("حدّ السرعة (كم/س)", 10, 200, int(config["speed_limit_kmh"]))
            light_col, medium_col = st.columns(2)
            new["congestion_light_max"] = light_col.number_input("خفيف حتى", 1, 100,
                                                                 int(config["congestion_light_max"]),
                                                                 help="عدد المركبات الظاهرة معًا")
            new["congestion_medium_max"] = medium_col.number_input("متوسط حتى", 2, 200,
                                                                   int(config["congestion_medium_max"]))
        sample = samples.available("vehicles")
        if sample:
            preview.markdown("<div style='height:3.4rem'></div>", unsafe_allow_html=True)
            ui.camera(poster(sample.path, lines=line_values(new)), sample.title,
                      "الأصفر خط العدّ، والسماويان خطا السرعة", container=preview)

    with tab_potholes:
        controls, preview = st.columns([1, 1.3], gap="large")
        with controls:
            pothole_models = available_models(BASE_DIR, config["pothole_model"])
            current = Path(config["pothole_model"]).name
            new["pothole_model"] = st.selectbox("ملف موديل الحفر", pothole_models,
                                                index=pothole_models.index(current),
                                                help="ملفات .pt في مجلد المشروع، ينتجها train_potholes.py")
            new["pothole_confidence"] = st.slider("أقل ثقة لكشف الحفرة", 0.1, 0.9,
                                                  float(config["pothole_confidence"]), 0.05)
            new["pothole_roi_top"] = st.slider("استبعاد أعلى الصورة", 0.0, 0.7,
                                               float(config["pothole_roi_top"]), 0.05,
                                               help="منطقة السماء والأشجار؛ لا يُكشف فيها شيء")
            ui.model_card(pothole_model_info(new["pothole_model"]))
        sample = samples.available("potholes")
        if sample:
            ui.camera(poster(sample.path, roi_top=new["pothole_roi_top"]), sample.title,
                      "المنطقة المعتّمة مستبعدة من الكشف", container=preview)

    with tab_extra:
        new["save_snapshots"] = st.toggle("حفظ صورة لكل مركبة مسرعة", bool(config["save_snapshots"]))
        new["enable_ocr"] = st.toggle("قراءة اللوحات بـ EasyOCR", bool(config["enable_ocr"]),
                                      help="يتطلب pip install easyocr")

    changed = new != config
    if st.button("حفظ الإعدادات", type="primary", icon=":material/save:", disabled=not changed):
        save_config(new)
        st.session_state.config = new
        st.toast("حُفظت الإعدادات", icon=":material/check_circle:")
        st.rerun()


{
    "نظرة عامة": page_overview,
    "تحليل فيديو": page_analyze,
    "الإحصائيات": page_stats,
    "مقارنة": page_compare,
    "المركبات المسرعة": page_speeding,
    "الحفر": page_potholes,
    "الإعدادات": page_settings,
}[page]()
