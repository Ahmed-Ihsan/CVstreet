"""دوال مساعدة لصفحتي النظرة العامة والمقارنة."""

import math
from pathlib import Path

import pandas as pd


def _missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def rate_per_minute(total, duration_sec):
    """عدد المركبات في الدقيقة، حتى تكون المقارنة عادلة بين فيديوهات مختلفة الطول."""
    if _missing(duration_sec) or duration_sec <= 0:
        return None
    return total / (duration_sec / 60)


def per_minute_counts(vehicles):
    """عدد المركبات في كل دقيقة، مع إظهار الدقائق الفارغة بصفر."""
    if vehicles.empty:
        return pd.DataFrame({"minute": [], "count": []})
    minutes = (vehicles["time_sec"] // 60).astype(int)
    counts = minutes.value_counts().reindex(range(minutes.max() + 1), fill_value=0)
    return pd.DataFrame({"minute": counts.index, "count": counts.values})


def time_buckets(vehicles, seconds):
    """عدد المركبات في كل فترة طولها seconds، مع إظهار الفترات الفارغة بصفر."""
    if vehicles.empty:
        return pd.DataFrame({"start": [], "count": []})
    buckets = (vehicles["time_sec"] // seconds).astype(int)
    counts = buckets.value_counts().reindex(range(buckets.max() + 1), fill_value=0)
    return pd.DataFrame({"start": counts.index * seconds, "count": counts.values})


def fmt(value, digits=1):
    return "—" if _missing(value) else f"{value:.{digits}f}"


def image_exists(path):
    """يقبل None أو NaN (قيم pandas الفارغة) دون خطأ."""
    return isinstance(path, str) and bool(path) and Path(path).exists()
