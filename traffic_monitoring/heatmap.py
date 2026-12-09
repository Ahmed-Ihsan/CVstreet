"""خريطة كثافة حركة المركبات ومساراتها لكل فيديو."""

import math

import cv2
import numpy as np

# الألوان بصيغة BGR (المستخدمة في OpenCV)
CLASS_COLORS = {
    "car": (255, 140, 0),
    "motorcycle": (0, 200, 255),
    "bus": (0, 190, 0),
    "truck": (200, 0, 200),
}

MIN_STEP_PX = 3   # تُتجاهل النقطة الأقرب من هذا إلى سابقتها في المسار
DIM = 0.6         # تعتيم الخلفية حتى تظهر الألوان


class TrafficHeatmap:
    def __init__(self, frame_shape, scale=0.25):
        self.height, self.width = frame_shape[:2]
        self.scale = scale
        self.grid = np.zeros((round(self.height * scale), round(self.width * scale)), np.float32)
        self.paths = {}  # track_id -> (class_name, [(x, y), ...])

    def add(self, track_id, class_name, point):
        """point هي نقطة تلامس المركبة مع الطريق (منتصف أسفل الصندوق) بإحداثيات الإطار الكامل."""
        x, y = point
        if 0 <= x < self.width and 0 <= y < self.height:
            gy = min(int(y * self.scale), self.grid.shape[0] - 1)
            gx = min(int(x * self.scale), self.grid.shape[1] - 1)
            self.grid[gy, gx] += 1

        px = int(min(max(x, 0), self.width - 1))
        py = int(min(max(y, 0), self.height - 1))
        _, points = self.paths.setdefault(track_id, (class_name, []))
        if points and math.dist(points[-1], (px, py)) < MIN_STEP_PX:
            return
        points.append((px, py))

    def render_heatmap(self, background):
        if not self.grid.any():
            return background.copy()
        h, w = background.shape[:2]
        blurred = cv2.GaussianBlur(self.grid, (0, 0), sigmaX=3)
        intensity = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        intensity = cv2.resize(intensity, (w, h), interpolation=cv2.INTER_LINEAR)
        colored = cv2.applyColorMap(intensity, cv2.COLORMAP_JET).astype(np.float32)
        alpha = (intensity.astype(np.float32) / 255 * 0.75)[..., None]
        base = background.astype(np.float32) * DIM
        return (base * (1 - alpha) + colored * alpha).clip(0, 255).astype(np.uint8)

    def render_paths(self, background):
        drawable = [(name, pts) for name, pts in self.paths.values() if len(pts) >= 2]
        if not drawable:
            return background.copy()
        out = (background.astype(np.float32) * DIM).astype(np.uint8)
        for name, pts in drawable:
            color = CLASS_COLORS.get(name, (255, 255, 255))
            cv2.polylines(out, [np.array(pts, np.int32)], isClosed=False, color=color,
                          thickness=2, lineType=cv2.LINE_AA)
        return out
