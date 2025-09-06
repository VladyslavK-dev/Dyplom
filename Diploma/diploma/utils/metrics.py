from typing import Iterable, List, Sequence, Tuple

import numpy as np

Point = Tuple[int, int]


def compute_path_length(path: Sequence[Point]) -> float:
    if len(path) < 2:
        return 0.0
    total = 0.0
    for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
        dx = x1 - x0
        dy = y1 - y0
        total += float(np.hypot(dx, dy))
    return total


def compute_num_maneuvers(path: Sequence[Point]) -> int:
    if len(path) < 3:
        return 0
    maneuvers = 0
    prev_dx = path[1][0] - path[0][0]
    prev_dy = path[1][1] - path[0][1]
    for i in range(2, len(path)):
        dx = path[i][0] - path[i - 1][0]
        dy = path[i][1] - path[i - 1][1]
        if (dx, dy) != (prev_dx, prev_dy):
            maneuvers += 1
        prev_dx, prev_dy = dx, dy
    return maneuvers


def compute_min_clearance(distance_map: np.ndarray, path: Sequence[Point]) -> float:
    if len(path) == 0:
        return 0.0
    values = [float(distance_map[x, y]) for x, y in path]
    return float(np.min(values)) if len(values) else 0.0


