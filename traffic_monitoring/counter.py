"""عدّ المركبات عند عبور خط أفقي، وحساب مستوى الازدحام."""

from collections import defaultdict


def crossed(prev_y, cur_y, line_y):
    """يرجع 'down' أو 'up' إذا عبرت النقطة الخط بين إطارين، وإلا None."""
    if prev_y < line_y <= cur_y:
        return "down"
    if prev_y > line_y >= cur_y:
        return "up"
    return None


class LineCounter:
    """يعدّ كل مركبة (رقم تتبع) مرة واحدة فقط عند عبورها خط العدّ."""

    def __init__(self, line_y):
        self.line_y = line_y
        self.total = 0
        self.by_type = defaultdict(int)
        self.by_direction = defaultdict(int)
        self._last_y = {}
        self._counted = set()

    def update(self, track_id, cy, vehicle_type):
        """يحدّث موقع المركبة؛ يرجع الاتجاه إذا عُدّت الآن، وإلا None."""
        prev_y = self._last_y.get(track_id)
        self._last_y[track_id] = cy
        if prev_y is None or track_id in self._counted:
            return None

        direction = crossed(prev_y, cy, self.line_y)
        if direction is None:
            return None

        self._counted.add(track_id)
        self.total += 1
        self.by_type[vehicle_type] += 1
        self.by_direction[direction] += 1
        return direction


def congestion_level(vehicle_count, light_max=10, medium_max=25):
    """يحوّل عدد المركبات الظاهرة في الصورة إلى مستوى ازدحام."""
    if vehicle_count <= light_max:
        return "light"
    if vehicle_count <= medium_max:
        return "medium"
    return "heavy"
