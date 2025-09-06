#!/usr/bin/env python3
"""
UAV trajectory planning comparison:
- Lazy Theta* (any‑angle classical) vs PPO (RL via Stable‑Baselines3)
- 2‑D city‑style grid with random rectangular buildings
- Uses NumPy + SciPy (if available) for morphology & distance maps
- Saves CSV results and comparison plots
- Optional live playback with Pygame
Author: VK
"""

# ─── Imports ────────────────────────────────────────────────────────────────
from __future__ import annotations

import argparse
import logging
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Third‑party
import numpy as np
import pandas as pd

# Matplotlib (non‑interactive, suitable for CI servers)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Optional SciPy (preferred for distance transform & morphology)
try:
    from scipy import ndimage as ndi
    _SCIPY_AVAILABLE = True
except Exception:  # pragma: no cover
    _SCIPY_AVAILABLE = False



# Stable–Baselines3
from stable_baselines3 import PPO

# Project‑specific modules (ensure these exist in PYTHONPATH)
from diploma.envs import GridUavEnv, EnvConfig
from diploma.algorithms import lazy_theta_star
from diploma.utils.map_utils import (
    apply_safety_buffer as _apply_safety_buffer_ext,
    sample_free_cell,
)
from diploma.utils.metrics import (
    compute_num_maneuvers,
    compute_path_length,
)

# ─── Typing ────────────────────────────────────────────────────────────────
Point = Tuple[int, int]

# ─── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.WARNING, format="%(levelname)s - %(message)s")
logger = logging.getLogger("uav-compare")


# ─── Utility helpers ───────────────────────────────────────────────────────

def _apply_safety_buffer_local(obstacles: np.ndarray, buffer_cells: int) -> np.ndarray:
    """Apply a morphological safety buffer with SciPy if available, otherwise fallback."""
    if buffer_cells <= 0:
        return obstacles.copy()

    if _SCIPY_AVAILABLE:
        # 8‑connected disc (approximated by a square structuring element)
        s = ndi.generate_binary_structure(2, 2)
        dil = obstacles.copy()
        for _ in range(int(buffer_cells)):
            dil = ndi.binary_dilation(dil, structure=s)
        return dil
    else:
        try:
            return _apply_safety_buffer_ext(obstacles, int(buffer_cells))
        except Exception:
            logger.warning("SciPy not available – returning original map.")
            return obstacles.copy()


def _distance_map_from_obstacles(obstacles: np.ndarray) -> np.ndarray:
    """Return Euclidean distance to nearest obstacle for every free cell."""
    if _SCIPY_AVAILABLE:
        free = ~obstacles
        dist = ndi.distance_transform_edt(free)
        dist[~free] = 0.0
        return dist.astype(np.float32)
    else:
        logger.debug("SciPy not available – distance map will be zeros.")
        return np.zeros_like(obstacles, dtype=np.float32)


def _min_clearance_from_path(obstacles: np.ndarray, path: List[Point]) -> float:
    """Minimum obstacle clearance along a path."""
    if not path:
        return float("nan")
    dist = _distance_map_from_obstacles(obstacles)
    ys, xs = zip(*path)
    vals = dist[np.array(ys, dtype=int), np.array(xs, dtype=int)]
    return float(vals.min())


# ─── City‑style map generator ─────────────────────────────────────────────

def generate_city_map(
    height: int,
    width: int,
    obstacle_density: float = 0.25,
    seed: np.random.Generator | int = 42,
) -> np.ndarray:
    """Create a random city map with rectangular buildings and roads."""
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    grid = np.zeros((height, width), dtype=np.uint8)

    # Target coverage based on obstacle_density
    target_coverage = obstacle_density

    # Block size ranges - adapt to grid size
    block_min = max(4, height // 20)
    block_max = max(8, height // 8)
    elongate_prob = 0.25
    max_blocks = 1200

    # Add roads (horizontal and vertical)
    road_width = 2
    for i in range(0, height, height // 5):
        grid[i:i + road_width, :] = 0  # Horizontal roads
    for j in range(0, width, width // 5):
        grid[:, j:j + road_width] = 0  # Vertical roads

    for _ in range(max_blocks):
        bw = int(rng.integers(block_min, block_max + 1))
        bh = int(rng.integers(block_min, block_max + 1))
        bx = int(rng.integers(0, width - bw + 1))
        by = int(rng.integers(0, height - bh + 1))

        if rng.random() < elongate_prob:
            if rng.random() < 0.5:
                bw = min(bw * 2, width - bx)
            else:
                bh = min(bh * 2, height - by)

        # Ensure buildings don't overlap roads
        if not (grid[by:by + bh, bx:bx + bw].any()):
            grid[by:by + bh, bx:bx + bw] = 1
        if grid.mean() >= target_coverage:
            break

    # Add tiny random noise
    noise_p = float(rng.uniform(0.0, 0.02))
    if noise_p > 0:
        noise = (rng.random(grid.shape) < noise_p).astype(np.uint8)
        grid = np.clip(grid + noise, 0, 1)

    return grid.astype(bool)


# ─── Visualization (matplotlib + optional Pygame) ─────────────────────────

def create_detailed_map_visualization(
    obstacles: np.ndarray,
    start: Point,
    goal: Point,
    lt_path: List[Point],
    ppo_path: List[Point],
    episode_id: int,
    out_path: Path,
) -> None:
    """Save a single‑frame map showing both trajectories, with a legend and roads."""
    H, W = obstacles.shape
    fig, ax = plt.subplots(figsize=(8, 8), dpi=200)

    # Base map with roads and buildings
    img = np.zeros((H, W, 3), dtype=float)
    img[~obstacles] = (0.95, 0.95, 0.95)  # free space (roads and open areas)
    img[obstacles] = (0.30, 0.30, 0.30)   # buildings

    # Highlight roads (assuming roads are free spaces)
    road_color = (0.85, 0.85, 0.85)
    for i in range(0, H, H // 5):
        img[i:i + 2, :] = road_color  # Horizontal roads
    for j in range(0, W, W // 5):
        img[:, j:j + 2] = road_color  # Vertical roads

    ax.imshow(img, interpolation="nearest")

    # Lazy Theta* path
    if lt_path and len(lt_path) > 1:
        ys, xs = zip(*lt_path)
        ax.plot(xs, ys, "-", color="#1f77b4", linewidth=3, label="Lazy Theta*")
        ax.scatter(xs, ys, s=18, c="#1f77b4", alpha=0.6)

    # PPO path
    if ppo_path and len(ppo_path) > 1:
        ys, xs = zip(*ppo_path)
        ax.plot(xs, ys, "-", color="#FF6B35", linewidth=3, label="PPO")
        ax.scatter(xs, ys, s=22, c="#FF6B35", marker="s", alpha=0.7)

    # Start / Goal
    ax.scatter([start[1]], [start[0]], s=200, c="#2ca02c",
               edgecolors="black", linewidths=2, marker="o", label="Start", zorder=10)
    ax.scatter([goal[1]], [goal[0]], s=250, c="#d62728",
               edgecolors="black", linewidths=2, marker="*", label="Goal", zorder=10)

    # Grid
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    ax.set_xticks(np.arange(0, W, max(10, W // 10)))
    ax.set_yticks(np.arange(0, H, max(10, H // 10)))
    ax.set_title(
        f"UAV Trajectory Comparison – Episode {episode_id}\nCity‑style Delivery Scenario",
        fontsize=12,
        fontweight="bold",
        pad=16,
    )
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    ax.axis("off")
    ax.invert_yaxis()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=200, facecolor="white")
    plt.close(fig)





# ─── Experiment class ─────────────────────────────────────────────────────

@dataclass
class Args:
    grid_size: int = 50
    obstacle_density: float = 0.25
    buffer: int = 2
    window: int = 25
    model: str = "models/ppo_best.zip"
    outdir: str = "experiment_output"
    collect_successes: int = 50
    max_attempts: int = 200000
    seed: int = 123
    verbose: bool = False
    no_plots: bool = False
    detailed_metrics: bool = True
    detailed_visuals: bool = False

    workers: int = 1
    save_every: int = 0


class TrajectoryComparisonExperiment:
    """Runs Lazy Theta and PPO on city‑style maps and collects metrics."""

    def __init__(self, args: Args):
        self.args = args
        self.outdir = Path(args.outdir)
        self._setup_dirs()

        # Reproducibility
        self.rng = np.random.default_rng(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)
        os.environ["PYTHONHASHSEED"] = str(args.seed)

        # PPO model
        logger.info(f"Loading PPO model from {args.model}")
        self.model = PPO.load(args.model)

        # Env config
        self.cfg = EnvConfig(
            height=args.grid_size,
            width=args.grid_size,
            obstacle_density=args.obstacle_density,
            buffer_cells=args.buffer,
            window=args.window,
            seed=args.seed,
        )
        self.env = GridUavEnv(self.cfg)

    def _setup_dirs(self) -> None:
        (self.outdir / "maps").mkdir(parents=True, exist_ok=True)
        (self.outdir / "plots").mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------------
    # Map and reachability helpers
    # ----------------------------------------------------------------------
    def is_reachable(self, obstacles: np.ndarray, start: Point, goal: Point) -> bool:
        """Breadth‑first search in 8‑neighbour connectivity."""
        H, W = obstacles.shape
        stack = [start]
        visited = np.zeros_like(obstacles, dtype=bool)
        visited[start] = True
        while stack:
            x, y = stack.pop()
            if (x, y) == goal:
                return True
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if (0 <= nx < H and 0 <= ny < W and not obstacles[nx, ny]
                            and not visited[nx, ny]):
                        visited[nx, ny] = True
                        stack.append((nx, ny))
        return False

    def _make_obstacle_map(self, buffer_cells: int) -> np.ndarray:
        """Return a city‑style map with optional safety buffer."""
        raw = generate_city_map(
            self.cfg.height, self.cfg.width,
            obstacle_density=self.cfg.obstacle_density,
            seed=self.rng,
        )
        # The safety buffer is applied as an 8‑connectivity dilation
        return _apply_safety_buffer_local(raw, buffer_cells)

    def generate_valid_scenario(self) -> Tuple[np.ndarray, Point, Point]:
        """Generate a map that is navigable and contains a valid start/goal pair."""
        min_free_fraction = 0.10
        max_attempts = 60
        buffer_cells = int(self.cfg.buffer_cells)

        for _ in range(max_attempts):
            obstacles = self._make_obstacle_map(buffer_cells)
            free_count = int((~obstacles).sum())
            obstacle_frac = float(obstacles.mean())
            if free_count >= max(2, int(min_free_fraction * self.cfg.height * self.cfg.width)) \
                    and obstacle_frac <= 0.6:
                break

            # Shrink buffer if map is too dense
            if buffer_cells > 0 and _ % 8 == 0:
                buffer_cells -= 1
                logger.debug(f"Reduced buffer to {buffer_cells}")

        # Find a start/goal that are far apart and reachable
        min_distance = 0.25 * (self.cfg.height + self.cfg.width)
        max_tries = 5000
        for _ in range(max_tries):
            start = sample_free_cell(obstacles, self.rng)
            goal = sample_free_cell(obstacles, self.rng)
            if (np.hypot(goal[0] - start[0], goal[1] - start[1]) >= min_distance
                    and self.is_reachable(obstacles, start, goal)):
                return obstacles, start, goal

        # Fallback: still return something, even if not reachiable
        logger.warning("Could not find a suitable start/goal pair – returning random ones.")
        return obstacles, sample_free_cell(obstacles, self.rng), sample_free_cell(obstacles, self.rng)

    # ----------------------------------------------------------------------
    # Trajectory simulation and metrics
    # ----------------------------------------------------------------------
    def run_ppo_trajectory(self, obstacles: np.ndarray, start: Point, goal: Point) -> Dict[str, Any]:
        """Run the PPO controller in the fixed scenario."""
        self.env.set_fixed_scenario(obstacles, start, goal)
        obs, _ = self.env.reset()

        ppo_path: List[Point] = [self.env.start]
        decision_times: List[float] = []
        moved_steps = 0

        done, truncated = False, False
        while not (done or truncated):
            t0 = time.time()
            action, _ = self.model.predict(obs, deterministic=True)
            decision_times.append((time.time() - t0) * 1000.0)

            obs, reward, done, truncated, info = self.env.step(int(action))
            ppo_path.append(self.env.pos)
            if info.get("moved"):
                moved_steps += 1

            if len(ppo_path) > self.env.max_steps + 5:
                logger.warning("PPO trajectory exceeded max_steps – terminating.")
                break

        success = 1 if self.env.pos == self.env.goal else 0
        path_length = compute_path_length(ppo_path)
        if self.args.detailed_metrics:
            dmin = _min_clearance_from_path(obstacles, ppo_path)
        else:
            dmin = float("nan")
        maneuvers = compute_num_maneuvers(ppo_path)
        avg_decision = np.mean(decision_times) if decision_times else float("nan")

        return {
            "success": success,
            "path": ppo_path,
            "path_length": path_length,
            "steps": moved_steps,
            "min_clearance": dmin,
            "num_maneuvers": maneuvers,
            "avg_decision_time_ms": avg_decision,
            "total_decision_time_ms": float(np.sum(decision_times)),
            "planning_time_ms": float(np.sum(decision_times)),
        }

    def run_lazy_theta_trajectory(self, obstacles: np.ndarray, start: Point, goal: Point) -> Dict[str, Any]:
        """Run the Lazy Theta* planner."""
        t0 = time.time()
        lt_path = lazy_theta_star(obstacles, start, goal)
        planning_time_ms = (time.time() - t0) * 1000.0

        if lt_path and lt_path[-1] == goal:
            success = 1
            path_length = compute_path_length(lt_path)
            steps = len(lt_path) - 1
            if self.args.detailed_metrics:
                dmin = _min_clearance_from_path(obstacles, lt_path)
            else:
                dmin = float("nan")
            maneuvers = compute_num_maneuvers(lt_path)
        else:
            success = 0
            path_length = np.nan
            steps = np.nan
            dmin = np.nan
            maneuvers = np.nan

        return {
            "success": success,
            "path": lt_path or [],
            "path_length": path_length,
            "steps": steps,
            "min_clearance": dmin,
            "num_maneuvers": maneuvers,
            "planning_time_ms": planning_time_ms,
            "avg_decision_time_ms": np.nan,
        }

    # ----------------------------------------------------------------------
    # Episode execution helper
    # ----------------------------------------------------------------------
    def run_single_episode(self, episode_id: int) -> Optional[Dict[str, Any]]:
        obstacles, start, goal = self.generate_valid_scenario()

        ppo_res = self.run_ppo_trajectory(obstacles, start, goal)
        if ppo_res["success"] == 0:
            return None  # keep only successful PPO episodes

        lt_res = self.run_lazy_theta_trajectory(obstacles, start, goal)

        if self.args.detailed_visuals:
            map_path = self.outdir / "maps" / f"run_{episode_id:03d}_map.png"
            create_detailed_map_visualization(
                obstacles, start, goal,
                lt_res["path"], ppo_res["path"],
                episode_id, map_path,
            )



        return {
            "episode": episode_id,
            # PPO
            "ppo_success": ppo_res["success"],
            "ppo_path_length": ppo_res["path_length"],
            "ppo_steps": ppo_res["steps"],
            "ppo_min_clearance": ppo_res["min_clearance"],
            "ppo_num_maneuvers": ppo_res["num_maneuvers"],
            "ppo_avg_decision_time_ms": ppo_res["avg_decision_time_ms"],
            "ppo_planning_time_ms": ppo_res["planning_time_ms"],
            # Lazy Theta*
            "lazy_theta_success": lt_res["success"],
            "lazy_theta_path_length": lt_res["path_length"],
            "lazy_theta_steps": lt_res["steps"],
            "lazy_theta_min_clearance": lt_res["min_clearance"],
            "lazy_theta_num_maneuvers": lt_res["num_maneuvers"],
            "lazy_theta_planning_time_ms": lt_res["planning_time_ms"],
        }

    # ----------------------------------------------------------------------
    # Main experiment loop
    # ----------------------------------------------------------------------
    def run_experiment(self) -> List[Dict[str, Any]]:
        from tqdm import tqdm

        desired_successes = max(0, int(self.args.collect_successes))
        results: List[Dict[str, Any]] = []
        collected = 0
        attempts = 0

        with tqdm(total=desired_successes, desc="Processing episodes", unit="ep") as pbar:
            while collected < desired_successes and attempts < self.args.max_attempts:
                attempts += 1
                data = self.run_single_episode(collected)
                if data is None:
                    continue
                results.append(data)
                collected += 1
                pbar.update(1)

                if self.args.save_every and (collected % self.args.save_every == 0):
                    self._save_partial(results)

        return results

    # ----------------------------------------------------------------------
    # Persistence & reporting
    # ----------------------------------------------------------------------
    def _save_partial(self, results: List[Dict[str, Any]]) -> None:
        df = pd.DataFrame(results)
        csv_path = self.outdir / "results_partial.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved partial results to {csv_path}")

    def save_results(self, results: List[Dict[str, Any]]) -> None:
        out_csv = self.outdir / "results.csv"
        df = pd.DataFrame(results)
        df.to_csv(out_csv, index=False)
        logger.info(f"Saved detailed results to {out_csv}")

        self._generate_comparison_plots(df)

    # ----------------------------------------------------------------------
    # Comparison plots (side‑by‑side bars)
    # ----------------------------------------------------------------------
    def _generate_comparison_plots(self, df: pd.DataFrame) -> None:
        if self.args.no_plots:
            return

        plot_dir = self.outdir / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)

        def make_bar(metric: str, ylabel: str, filename: str, log: bool = False) -> None:
            succ = df["ppo_success"] == 1

            # Handle different column naming patterns for PPO vs Lazy Theta
            if metric == "avg_decision_time_ms":
                # PPO has avg_decision_time_ms, Lazy Theta has planning_time_ms for comparison
                ppo_col = "ppo_avg_decision_time_ms"
                lt_col = "lazy_theta_planning_time_ms"
            elif metric == "planning_time_ms":
                # Both have planning_time_ms, but PPO doesn't have this metric
                ppo_col = "ppo_planning_time_ms"  # This might not exist, handle gracefully
                lt_col = "lazy_theta_planning_time_ms"
            else:
                # For other metrics, use standard naming
                ppo_col = f"ppo_{metric}"
                lt_col = f"lazy_theta_{metric}"

            # Get values, handling missing columns gracefully
            try:
                ppo_val = df.loc[succ, ppo_col]
            except KeyError:
                logger.warning(f"PPO column {ppo_col} not found, using NaN")
                ppo_val = pd.Series([np.nan] * succ.sum())

            try:
                lt_val = df.loc[succ, lt_col]
            except KeyError:
                logger.warning(f"Lazy Theta column {lt_col} not found, using NaN")
                lt_val = pd.Series([np.nan] * succ.sum())

            fig, ax = plt.subplots(figsize=(6, 4), dpi=140)

            ppo_mean = ppo_val.mean()
            lt_mean = lt_val.mean()
            ppo_err = 1.96 * ppo_val.std() / np.sqrt(len(ppo_val))
            lt_err = 1.96 * lt_val.std() / np.sqrt(len(lt_val))

            x = np.arange(2)
            bars = ax.bar(
                x,
                [ppo_mean, lt_mean],
                width=0.35,
                yerr=[ppo_err, lt_err],
                capsize=5,
                color=[plt.cm.tab10(0.25), plt.cm.tab10(0.75)],
                edgecolor="k",
            )

            ax.set_xticks(x)
            ax.set_xticklabels(["PPO", "Lazy Theta*"])
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} (successful episodes only)")
            ax.grid(axis="y", linestyle="--", alpha=0.4)

            for bar_i, v in zip(bars, [ppo_mean, lt_mean]):
                y = bar_i.get_height()
                if log:
                    y = np.log10(y)
                ax.annotate(
                    f"{v:.2f}",
                    xy=(bar_i.get_x() + bar_i.get_width() / 2, y),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

            fig.tight_layout()
            fig.savefig(plot_dir / filename, dpi=140)
            plt.close(fig)

        # Path length
        make_bar("path_length", "Avg Path Length (cells)", "comparison_path_length.png")
        # Steps
        make_bar("steps", "Avg Steps", "comparison_steps.png")
        # Maneuvers
        make_bar("num_maneuvers", "Avg No. of Maneuvers", "comparison_maneuvers.png")
        # Timing – choose decision or planning time based on config
        if self.args.detailed_metrics:
            # For detailed metrics, compare PPO decision time vs Lazy Theta planning time
            time_metric = "avg_decision_time_ms"
            ylabel = "Avg Decision Time (ms)"
        else:
            # For fast mode, compare planning times (Lazy Theta only has planning time)
            time_metric = "planning_time_ms"
            ylabel = "Avg Planning Time (ms)"
        make_bar(time_metric, ylabel, "comparison_time.png", log=True)

        logger.info(f"Generated comparison plots in {plot_dir}")


# ─── CLI parsing ───────────────────────────────────────────────────────────

def parse_args(argv: Optional[List[str]] = None) -> Args:
    p = argparse.ArgumentParser(
        description=(
            "Compare Lazy Theta (classical) vs PPO (RL) for UAV path planning "
            "in a city‑style grid. The script records success rate, path length, "
            "maneuvers, obstacle clearance, and timing metrics for both algorithms."
        )
    )
    p.add_argument("--grid-size", type=int, default=50, help="grid height/width (square)")
    p.add_argument("--obstacle-density", type=float, default=0.25, help="raw obstacle density (unused – map is city‐shaped)")
    p.add_argument("--buffer", type=int, default=2, help="safety buffer (cells) around buildings")
    p.add_argument("--window", type=int, default=25, help="local observation window – not used by the map")
    p.add_argument("--model", type=str, default="models/ppo_best.zip", help="path to PPO model (SB3)")
    p.add_argument("--outdir", type=str, default="experiment_output", help="output directory")
    p.add_argument("--collect-successes", type=int, default=50, help="number of successful PPO episodes to collect")
    p.add_argument("--max-attempts", type=int, default=200000, help="max attempts to hit target successes")
    p.add_argument("--seed", type=int, default=123, help="RNG seed for reproducibility")
    p.add_argument("--verbose", action="store_true", help="enable DEBUG logging")
    p.add_argument("--no-plots", action="store_true", help="skip generating comparison plots")
    p.add_argument("--fast", action="store_true", help="skip detailed metrics and visuals")
    p.add_argument("--detailed-visuals", action="store_true", default=True, help="save per‑episode map PNGs")

    p.add_argument("--workers", type=int, default=1, help="concurrency (unused in this single‑threaded version)")
    p.add_argument("--save-every", type=int, default=0, help="write partial CSV every N successes (0=no partial saves)")
    ns = p.parse_args(argv)

    if ns.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    return Args(
        grid_size=ns.grid_size,
        obstacle_density=ns.obstacle_density,
        buffer=ns.buffer,
        window=ns.window,
        model=ns.model,
        outdir=ns.outdir,
        collect_successes=ns.collect_successes,
        max_attempts=ns.max_attempts,
        seed=ns.seed,
        verbose=ns.verbose,
        no_plots=ns.no_plots,
        detailed_metrics=not ns.fast,
        detailed_visuals=ns.detailed_visuals,

        workers=max(1, ns.workers),
        save_every=max(0, ns.save_every),
    )


# ─── Entry point ───────────────────────────────────────────────────────────

def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)



    exp = TrajectoryComparisonExperiment(args)

    try:
        results = exp.run_experiment()
        exp.save_results(results)
    except KeyboardInterrupt:
        logger.info("Experiment interrupted by user")
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        raise


if __name__ == "__main__":
    main()
