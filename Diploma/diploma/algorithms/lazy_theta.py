import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from diploma.utils.map_utils import get_free_neighbors8, has_line_of_sight


Point = Tuple[int, int]


def _heuristic(a: Point, b: Point) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


@dataclass
class Node:
    g: float
    f: float
    parent: Optional[Point]


def _reconstruct_path(parent_map: Dict[Point, Optional[Point]], goal: Point) -> List[Point]:
    path: List[Point] = []
    cur: Optional[Point] = goal
    while cur is not None:
        path.append(cur)
        cur = parent_map[cur]
    path.reverse()
    return path


def lazy_theta_star(obstacles: np.ndarray, start: Point, goal: Point) -> Optional[List[Point]]:
    """
    Lazy Theta* path planning on an 8-connected grid with any-angle line-of-sight checks.
    Returns a list of (x, y) grid cells from start to goal, or None if not found.
    """
    H, W = obstacles.shape
    if obstacles[start] or obstacles[goal]:
        return None

    open_heap: List[Tuple[float, Point]] = []
    nodes: Dict[Point, Node] = {}

    start_node = Node(g=0.0, f=_heuristic(start, goal), parent=None)
    nodes[start] = start_node
    heapq.heappush(open_heap, (start_node.f, start))

    closed: Dict[Point, bool] = {}

    def set_parent(u: Point, v: Point) -> None:
        pu = nodes[u].parent
        if pu is not None and has_line_of_sight(obstacles, pu, v):
            # try connecting v directly to parent's parent (line of sight shortcut)
            tentative_g = nodes[pu].g + _heuristic(pu, v)
            if tentative_g < nodes[v].g:
                nodes[v].g = tentative_g
                nodes[v].parent = pu
        else:
            tentative_g = nodes[u].g + _heuristic(u, v)
            if tentative_g < nodes[v].g:
                nodes[v].g = tentative_g
                nodes[v].parent = u

    while open_heap:
        _, u = heapq.heappop(open_heap)
        if closed.get(u, False):
            continue
        closed[u] = True
        if u == goal:
            return _reconstruct_path({p: nodes[p].parent for p in nodes}, goal)

        for v in get_free_neighbors8(obstacles, u):
            if closed.get(v, False):
                continue
            if v not in nodes:
                nodes[v] = Node(g=np.inf, f=np.inf, parent=None)
            old_g = nodes[v].g
            set_parent(u, v)
            if nodes[v].g < old_g:
                nodes[v].f = nodes[v].g + _heuristic(v, goal)
                heapq.heappush(open_heap, (nodes[v].f, v))

    return None


