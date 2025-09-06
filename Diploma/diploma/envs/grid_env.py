from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from diploma.utils.map_utils import (
    apply_safety_buffer,
    compute_distance_transform,
    generate_binary_map,
    sample_free_cell,
    within_bounds,
    is_reachable8,
)


Point = Tuple[int, int]


@dataclass
class EnvConfig:
    height: int = 64
    width: int = 64
    obstacle_density: float = 0.25
    buffer_cells: int = 2
    window: int = 17
    max_steps_factor: int = 4
    seed: Optional[int] = None


class GridUavEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, config: EnvConfig):
        super().__init__()
        self.config = config
        self.rng = np.random.default_rng(config.seed)

        self.height = int(config.height)
        self.width = int(config.width)
        self.window = int(config.window)
        assert self.window % 2 == 1, "window must be odd"

        # Observation: dict with image (2, win, win) and goal vector (2,)
        self.observation_space = spaces.Dict(
            {
                "grid": spaces.Box(low=0.0, high=1.0, shape=(2, self.window, self.window), dtype=np.float32),
                "goal": spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
            }
        )
        # 8-connected moves
        self.action_space = spaces.Discrete(8)

        self.obstacles: np.ndarray = np.zeros((self.height, self.width), dtype=bool)
        self.distance_map: np.ndarray = np.zeros_like(self.obstacles, dtype=float)
        self.start: Point = (0, 0)
        self.goal: Point = (self.height - 1, self.width - 1)
        self.pos: Point = self.start
        self.current_step: int = 0
        self.max_steps: int = self.config.max_steps_factor * (self.height + self.width)

        self.fixed_map: Optional[np.ndarray] = None
        self.fixed_start: Optional[Point] = None
        self.fixed_goal: Optional[Point] = None

        # curriculum/difficulty knobs (optional)
        self._difficulty_density: Optional[float] = None
        self._difficulty_buffer: Optional[int] = None

    # --------- Public helpers for evaluation ---------
    def set_fixed_scenario(self, obstacles: np.ndarray, start: Point, goal: Point) -> None:
        self.fixed_map = obstacles.copy()
        self.fixed_start = start
        self.fixed_goal = goal

    def clear_fixed_scenario(self) -> None:
        self.fixed_map = None
        self.fixed_start = None
        self.fixed_goal = None

    def set_difficulty(self, obstacle_density: Optional[float] = None, buffer_cells: Optional[int] = None) -> None:
        """Optionally override density/buffer for map generation (for curriculum)."""
        self._difficulty_density = obstacle_density
        self._difficulty_buffer = buffer_cells

    # --------- Gym API ---------
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.fixed_map is not None:
            self.obstacles = self.fixed_map.copy()
            self.start = self.fixed_start  # type: ignore
            self.goal = self.fixed_goal  # type: ignore
        else:
            # Robust map generation: ensure sufficient free space after buffering
            min_free_fraction = 0.10
            attempts = 0
            buffered = None
            buffer_cells = int(self.config.buffer_cells)
            while attempts < 50:
                density = self._difficulty_density if self._difficulty_density is not None else self.config.obstacle_density
                raw = generate_binary_map(self.height, self.width, density, self.rng)
                use_buffer = self._difficulty_buffer if self._difficulty_buffer is not None else buffer_cells
                buffered = apply_safety_buffer(raw, use_buffer)
                free_count = int((~buffered).sum())
                obstacle_frac = float(buffered.mean())
                if free_count >= max(2, int(min_free_fraction * self.height * self.width)) and obstacle_frac <= 0.5:
                    break
                attempts += 1
                # if too dense, temporarily reduce buffer to increase free space
                if attempts % 10 == 0 and buffer_cells > 0:
                    buffer_cells -= 1
            if buffered is None:
                buffered = np.ones((self.height, self.width), dtype=bool)
            self.obstacles = buffered
            # sample start/goal sufficiently apart and reachable
            for _ in range(5000):
                self.start = sample_free_cell(self.obstacles, self.rng)
                # pick goal and ensure reachability under 8-connected free space
                inner_tries = 0
                while inner_tries < 2000:
                    g = sample_free_cell(self.obstacles, self.rng)
                    if np.hypot(g[0] - self.start[0], g[1] - self.start[1]) >= 0.25 * (self.height + self.width) and is_reachable8(self.obstacles, self.start, g):
                        self.goal = g
                        inner_tries = -1  # success flag
                        break
                    inner_tries += 1
                if inner_tries == -1:
                    break

        self.distance_map = compute_distance_transform(self.obstacles)
        self.pos = self.start
        self.current_step = 0
        self.max_steps = self.config.max_steps_factor * (self.height + self.width)
        obs = self._get_observation()
        info = {"start": self.start, "goal": self.goal}
        return obs, info

    def step(self, action: int):
        self.current_step += 1
        dxdy = [
            (-1, 0), (1, 0), (0, -1), (0, 1),  # N, S, W, E
            (-1, -1), (-1, 1), (1, -1), (1, 1),  # NW, NE, SW, SE
        ][int(action)]
        nx = self.pos[0] + dxdy[0]
        ny = self.pos[1] + dxdy[1]
        moved = False
        reward = -0.01  # small step penalty to prefer shorter paths
        terminated = False
        truncated = False

        if 0 <= nx < self.height and 0 <= ny < self.width and not self.obstacles[nx, ny]:
            # valid move
            cost = float(np.hypot(dxdy[0], dxdy[1]))
            prev_dist = self._goal_distance(self.pos)
            self.pos = (nx, ny)
            new_dist = self._goal_distance(self.pos)
            progress = prev_dist - new_dist
            reward += 0.6 * progress - 0.03 * cost
            # heading alignment bonus
            move_vec = np.array([dxdy[0], dxdy[1]], dtype=np.float32)
            mv = float(np.linalg.norm(move_vec))
            if mv > 0:
                goal_vec = self._goal_vector()
                heading = float(np.dot(move_vec / mv, goal_vec))  # cos(angle)
                reward += 0.05 * heading
            moved = True
        else:
            reward -= 0.2  # bumping into obstacle/wall

        # proximity encouragement
        clearance = float(self.distance_map[self.pos])
        reward += 0.02 * np.tanh(clearance / 3.0)

        if self.pos == self.goal:
            reward += 10.0
            terminated = True

        if self.current_step >= self.max_steps:
            truncated = True
            reward -= 2.0  # discourage timeouts

        obs = self._get_observation()
        info = {"pos": self.pos, "moved": moved, "clearance": clearance}
        return obs, reward, terminated, truncated, info

    # --------- Observation helpers ---------
    def _get_observation(self) -> Dict[str, np.ndarray]:
        half = self.window // 2
        x0 = self.pos[0] - half
        x1 = self.pos[0] + half + 1
        y0 = self.pos[1] - half
        y1 = self.pos[1] + half + 1

        padded_obs = np.pad(self.obstacles.astype(np.float32), pad_width=half, mode="constant", constant_values=1.0)
        padded_dist = np.pad(self.distance_map.astype(np.float32), pad_width=half, mode="edge")

        sx0 = x0 + half
        sx1 = x1 + half
        sy0 = y0 + half
        sy1 = y1 + half

        tile_obs = padded_obs[sx0:sx1, sy0:sy1]
        tile_dist = padded_dist[sx0:sx1, sy0:sy1]

        # normalize distance channel to [0,1] by dividing by max window value
        denom = max(1e-6, float(np.max(tile_dist)))
        tile_dist_norm = tile_dist / denom

        grid = np.stack([tile_obs, tile_dist_norm], axis=0).astype(np.float32)
        goal_vec = self._goal_vector().astype(np.float32)
        return {"grid": grid, "goal": goal_vec}

    def _goal_vector(self) -> np.ndarray:
        vec = np.array([self.goal[0] - self.pos[0], self.goal[1] - self.pos[1]], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def _goal_distance(self, p: Point) -> float:
        return float(np.hypot(self.goal[0] - p[0], self.goal[1] - p[1]))


