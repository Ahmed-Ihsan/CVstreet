"""اختبارات مكوّنات الواجهة الخاصة بالحفر: بطاقة الموديل وبطاقة الحفرة واللقطة المصغّرة."""

import cv2
import numpy as np
import pytest

import ui


@pytest.fixture
def captured(monkeypatch):
    """يلتقط HTML الذي تكتبه المكوّنات عبر st.markdown."""
    chunks = []
    monkeypatch.setattr(ui.st, "markdown", lambda body, **kwargs: chunks.append(body))
    return chunks


def info(**over):
    base = {"name": "potholes.pt", "exists": True, "size_mb": 18.3, "modified": "2026-11-24 06:11",
            "meta": {"precision": 0.73, "recall": 0.61, "map50": 0.69, "map5095": 0.37,
                     "base_model": "yolo11s.pt", "images": {"train": 994, "val": 249}}}
    base.update(over)
    return base


def test_model_card_shows_metrics(captured):
    ui.model_card(info())
    html = captured[0]
    assert "potholes.pt" in html and "جاهز" in html
    assert ">73<" in html and ">61<" in html and ">69<" in html and ">37<" in html
    assert "994 صورة" in html


def test_model_card_without_meta_says_so(captured):
    ui.model_card(info(meta=None))
    assert "لا توجد قياسات تدريب" in captured[0] and "tm-specs" not in captured[0]


def test_model_card_missing_file_guides_user(captured):
    ui.model_card(info(exists=False, meta=None, size_mb=None, modified=None))
    assert "غير موجود" in captured[0] and "train_potholes.py" in captured[0] and "off" in captured[0]


def test_model_card_escapes_names(captured):
    ui.model_card(info(name="<script>x</script>.pt"))
    assert "<script>" not in captured[0]


def test_pothole_case_hides_chip_while_pending(captured):
    ui.pothole_case(0.54, 2.0, 11, "pending")
    assert "54" in captured[0] and "tm-chip" not in captured[0]


@pytest.mark.parametrize("status,text", [("confirmed", "مؤكدة"), ("rejected", "مرفوضة")])
def test_pothole_case_shows_chip_after_review(captured, status, text):
    ui.pothole_case(0.9, 5.0, 3, status)
    assert text in captured[0] and f"tm-case {status}" in captured[0]


def test_pothole_case_clamps_confidence(captured):
    ui.pothole_case(1.7, 0, 1, "pending")
    assert "width:100%" in captured[0]


def test_thumb_placeholder_when_missing():
    assert "لا توجد لقطة" in ui.thumb_html(None)
    assert "لا توجد لقطة" in ui.thumb_html("/no/such/file.jpg")


def test_thumb_embeds_resized_jpeg(tmp_path):
    path = tmp_path / "snap.jpg"
    cv2.imwrite(str(path), np.full((600, 800, 3), 120, np.uint8))
    html = ui.thumb_html(str(path))
    assert html.startswith('<img class="tm-thumb"') and "data:image/jpeg;base64," in html
    assert len(html) < 40_000   # مصغّرة، لا الصورة الأصلية


def test_thumb_unreadable_file_falls_back(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")
    assert "لا توجد لقطة" in ui.thumb_html(str(path))
