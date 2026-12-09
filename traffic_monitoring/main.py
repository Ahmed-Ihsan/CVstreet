"""تشغيل سريع من سطر الأوامر بدون الواجهة.

أمثلة:
    python main.py --source traffic.mp4 --show
    python main.py --source traffic.mp4 --output result.mp4
    python main.py --source 0 --show          # كاميرا الويب
    python main.py --source "https://youtu.be/..." --max-seconds 60   # فيديو من يوتيوب
    python main.py --task potholes --source road.mp4 --show           # كشف الحفر
"""

import argparse
import sys
from pathlib import Path

import cv2

from database import Database
from processor import TrafficProcessor
from settings import load_config
from youtube import DEFAULT_URL, YouTubeError, fetch_youtube, is_youtube_url

YOUTUBE_DIR = Path(__file__).parent / "uploads" / "youtube"


def main():
    parser = argparse.ArgumentParser(description="AI-Based Intelligent Traffic Monitoring")
    parser.add_argument("--source", default=DEFAULT_URL,
                        help="مسار الفيديو أو رقم الكاميرا أو رابط RTSP أو رابط يوتيوب (الافتراضي: فيديو يوتيوب المحفوظ)")
    parser.add_argument("--output", help="حفظ الفيديو المعالج في هذا المسار (mp4)")
    parser.add_argument("--location", default="", help="اسم الموقع")
    parser.add_argument("--show", action="store_true", help="عرض الفيديو أثناء المعالجة (اضغط q للخروج)")
    parser.add_argument("--max-seconds", type=float, default=None, help="حلّل أول N ثانية فقط")
    parser.add_argument("--task", choices=["vehicles", "potholes"], default=None,
                        help="المهمة: المركبات أو الحفر (الافتراضي من config.yaml)")
    args = parser.parse_args()

    source, location = args.source, args.location
    extra = {"max_seconds": args.max_seconds}
    looks_youtube = "youtu" in args.source.lower() and not Path(args.source).exists()
    if is_youtube_url(args.source) or looks_youtube:  # الرابط الخاطئ يُعطي رسالة واضحة
        print("جارٍ جلب الفيديو من يوتيوب...")
        try:
            video = fetch_youtube(args.source, YOUTUBE_DIR, max_seconds=args.max_seconds)
        except YouTubeError as err:
            print(err)
            sys.exit(1)
        source, location = str(video.path), location or video.title
        extra.update(source_url=args.source, display_name=video.title)

    config = load_config()
    if args.task:
        config["task"] = args.task
    db = Database(config["database_path"])
    if config["task"] == "potholes":
        from pothole_processor import PotholeProcessor
        processor = PotholeProcessor(config, db, source, location, args.output, **extra)
    else:
        processor = TrafficProcessor(config, db, source, location, args.output, **extra)

    stats = None
    try:
        for frame, stats in processor.run():
            if args.show:
                cv2.imshow("Traffic Monitoring", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif stats["frame_idx"] % 100 == 0:
                extra_info = "" if config["task"] == "potholes" else f"  speeding={stats['speeding']}"
                print(f"frame {stats['frame_idx']}/{stats['total_frames']}  total={stats['total']}"
                      f"{extra_info}  fps={stats['processing_fps']:.1f}")
    except RuntimeError as err:
        print(err)
        db.close()
        sys.exit(1)

    cv2.destroyAllWindows()
    if stats and config["task"] == "potholes":
        print("\n===== النتيجة =====")
        print(f"عدد الحفر المسجَّلة: {stats['total']}")
        print(f"رقم الفيديو في قاعدة البيانات: {stats['video_id']}")
    elif stats:
        print("\n===== النتيجة =====")
        print(f"إجمالي المركبات: {stats['total']}")
        for name, n in sorted(stats["by_type"].items()):
            print(f"  {name}: {n}")
        print(f"المركبات المسرعة: {stats['speeding']}")
        print(f"رقم الفيديو في قاعدة البيانات: {stats['video_id']}")
    db.close()


if __name__ == "__main__":
    main()
