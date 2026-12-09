"""تقدير السرعة بطريقة الخطين.

يُرسم خطان A و B على الطريق، والمسافة الحقيقية بينهما D معروفة.
السرعة (كم/س) = D ÷ (عدد الإطارات بين العبورين ÷ FPS) × 3.6
"""

from counter import crossed


def compute_speed_kmh(distance_m, frames_between, fps):
    if frames_between <= 0 or fps <= 0:
        return None
    seconds = frames_between / fps
    return distance_m / seconds * 3.6


class SpeedEstimator:
    def __init__(self, line_a_y, line_b_y, distance_m, fps):
        self.line_a_y = line_a_y
        self.line_b_y = line_b_y
        self.distance_m = distance_m
        self.fps = fps if fps and fps > 0 else 30.0
        self.speeds = {}          # track_id -> السرعة بعد حسابها
        self._last_y = {}
        self._frame_a = {}
        self._frame_b = {}

    def update(self, track_id, cy, frame_idx):
        """يرجع السرعة مرة واحدة عند اكتمال عبور الخطين، وإلا None."""
        prev_y = self._last_y.get(track_id)
        self._last_y[track_id] = cy
        if prev_y is None or track_id in self.speeds:
            return None

        if track_id not in self._frame_a and crossed(prev_y, cy, self.line_a_y):
            self._frame_a[track_id] = frame_idx
        if track_id not in self._frame_b and crossed(prev_y, cy, self.line_b_y):
            self._frame_b[track_id] = frame_idx

        if track_id in self._frame_a and track_id in self._frame_b:
            frames = abs(self._frame_b[track_id] - self._frame_a[track_id])
            speed = compute_speed_kmh(self.distance_m, frames, self.fps)
            if speed is not None:
                self.speeds[track_id] = speed
            return speed
        return None
