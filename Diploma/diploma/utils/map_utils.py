import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage


Grid = np.ndarray  # dtype bool or uint8; True/1 means obstacle
Point = Tuple[int, int]


def generate_binary_map(height: int, width: int, obstacle_density: float, rng: np.random.Generator) -> Grid:
    """
    Generate a random binary occupancy grid of shape (H, W).
    True/1 indicates an obstacle; False/0 indicates free space.
    """
    density = float(np.clip(obstacle_density, 0.0, 0.9))
    grid = rng.random((height, width)) < density
    return grid.astype(np.bool_)


def apply_safety_buffer(obstacles: Grid, buffer_cells: int) -> Grid:
    """
    Dilate obstacles by 'buffer_cells' using a square structuring element
    to ensure paths keep distance from buildings.
    """
    if buffer_cells <= 0:
        return obstacles.copy()
    structure = np.ones((2 * buffer_cells + 1, 2 * buffer_cells + 1), dtype=np.uint8)
    dilated = ndimage.binary_dilation(obstacles, structure=structure)
    return dilated.astype(np.bool_)


def compute_distance_transform(obstacles: Grid) -> np.ndarray:
    """
    Compute Euclidean distance transform from obstacles for each free cell.
    Obstacles get distance 0.
    """
    free = ~obstacles
    dist = ndimage.distance_transform_edt(free)
    return dist


def bresenham_line(p0: Point, p1: Point) -> List[Point]:
    """Generate grid cells for a discrete line between p0 and p1 (inclusive)."""
    (x0, y0), (x1, y1) = p0, p1
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x, y = x0, y0
    sx = 1 if x1 >= x0 else -1
    sy = 1 if y1 >= y0 else -1
    points: List[Point] = []
    if dy <= dx:
        err = dx // 2
        while x != x1:
            points.append((x, y))
            err -= dy
            if err < 0:
                y += sy
                err += dx
            x += sx
        points.append((x1, y1))
    else:
        err = dy // 2
        while y != y1:
            points.append((x, y))
            err -= dx
            if err < 0:
                x += sx
                err += dy
            y += sy
        points.append((x1, y1))
    return points


def within_bounds(grid: Grid, p: Point) -> bool:
    return 0 <= p[0] < grid.shape[0] and 0 <= p[1] < grid.shape[1]


def has_line_of_sight(obstacles: Grid, p0: Point, p1: Point) -> bool:
    """
    Check unobstructed line of sight between two cells using Bresenham sampling.
    Cells are blocked if obstacles[y, x] is True.
    """
    for x, y in bresenham_line(p0, p1):
        if obstacles[x, y]:
            return False
    return True


def get_free_neighbors8(obstacles: Grid, p: Point) -> List[Point]:
    H, W = obstacles.shape
    res: List[Point] = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nx, ny = p[0] + dx, p[1] + dy
            if 0 <= nx < H and 0 <= ny < W and not obstacles[nx, ny]:
                res.append((nx, ny))
    return res


def sample_free_cell(obstacles: Grid, rng: np.random.Generator) -> Point:
    free_indices = np.argwhere(~obstacles)
    if free_indices.size == 0:
        raise ValueError("No free cells to sample")
    idx = rng.integers(0, free_indices.shape[0])
    x, y = free_indices[idx]
    return int(x), int(y)


def reachable_mask8(obstacles: Grid, start: Point) -> np.ndarray:
    """
    Compute boolean mask of free cells reachable from `start` using 8-connectivity.
    """
    H, W = obstacles.shape
    if not (0 <= start[0] < H and 0 <= start[1] < W) or obstacles[start]:
        return np.zeros((H, W), dtype=bool)
    visited = np.zeros((H, W), dtype=bool)
    stack: List[Point] = [start]
    visited[start] = True
    while stack:
        x, y = stack.pop()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < H and 0 <= ny < W and not obstacles[nx, ny] and not visited[nx, ny]:
                    visited[nx, ny] = True
                    stack.append((nx, ny))
    return visited


def is_reachable8(obstacles: Grid, start: Point, goal: Point) -> bool:
    """
    True if `goal` is reachable from `start` via free cells using 8-connected moves.
    """
    if obstacles[start] or obstacles[goal]:
        return False
    mask = reachable_mask8(obstacles, start)
    return bool(mask[goal])


