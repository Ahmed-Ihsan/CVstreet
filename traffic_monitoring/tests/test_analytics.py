"""اختبارات دوال صفحتي النظرة العامة والمقارنة."""

import pandas as pd
import pytest

from analytics import fmt, per_minute_counts, rate_per_minute, time_buckets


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


def test_time_buckets_fills_gaps():
    v = pd.DataFrame({"time_sec": [1.5, 4, 25]})
    out = time_buckets(v, 10)
    assert out["start"].tolist() == [0, 10, 20]
    assert out["count"].tolist() == [2, 0, 1]
    assert time_buckets(pd.DataFrame({"time_sec": []}), 10).empty


def test_fmt():
    assert fmt(None) == "—" and fmt(float("nan")) == "—"
    assert fmt(70.04) == "70.0"


def test_image_exists_handles_missing_values(tmp_path):
    from analytics import image_exists
    img = tmp_path / "a.png"
    img.write_bytes(b"x")
    assert image_exists(str(img))
    assert not image_exists(str(tmp_path / "missing.png"))
    assert not image_exists(None)
    assert not image_exists(float("nan"))  # من pandas للفيديوهات القديمة
