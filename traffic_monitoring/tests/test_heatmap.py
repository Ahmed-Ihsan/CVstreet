"""اختبارات خريطة الكثافة ومسارات المركبات."""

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
    hm.add(1, "car", (400, 200))  # على الحافة
    hm.add(1, "car", (-5, 10))
    assert hm.grid.sum() <= 1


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
    hm.add(1, "car", (11, 11))  # أقرب من 3 بكسل: يُتجاهل
    assert len(hm.paths[1][1]) == 1
    hm.add(1, "car", (100, 150))
    assert not np.array_equal(hm.render_paths(b), b)
