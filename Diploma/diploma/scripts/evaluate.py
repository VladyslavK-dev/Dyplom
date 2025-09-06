import argparse
import os
import time
from typing import List, Tuple

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from diploma.envs import GridUavEnv, EnvConfig
from diploma.algorithms import lazy_theta_star
from diploma.utils.map_utils import apply_safety_buffer, generate_binary_map, sample_free_cell
from diploma.utils.metrics import compute_min_clearance, compute_num_maneuvers, compute_path_length


Point = Tuple[int, int]


def plan_lazy_theta(env: GridUavEnv, obstacles: np.ndarray, start: Point, goal: Point):
    t0 = time.time()
    path = lazy_theta_star(obstacles, start, goal)
    dt_ms = (time.time() - t0) * 1000.0
    success = path is not None and len(path) > 0 and path[-1] == goal
    if not success:
        return {
            "success": 0,
            "path_length": np.nan,
            "steps": np.nan,
            "min_clearance": np.nan,
            "planning_time_ms": dt_ms,
            "decision_time_ms": np.nan,
        }
    dist_map = env.distance_map
    return {
        "success": 1,
        "path_length": compute_path_length(path),
        "steps": len(path) - 1,
        "min_clearance": compute_min_clearance(dist_map, path),
        "planning_time_ms": dt_ms,
        "decision_time_ms": np.nan,
    }


def rollout_ppo(env: GridUavEnv, model: PPO):
    obs, _ = env.reset()
    done = False
    truncated = False
    path = [env.start]
    decision_times: List[float] = []
    while not (done or truncated):
        t0 = time.time()
        action, _ = model.predict(obs, deterministic=True)
        decision_times.append((time.time() - t0) * 1000.0)
        obs, reward, done, truncated, info = env.step(int(action))
        path.append(env.pos)
        if len(path) > env.max_steps + 5:
            break
    success = int(env.pos == env.goal)
    dist_map = env.distance_map
    return {
        "success": success,
        "path_length": compute_path_length(path),
        "steps": len(path) - 1,
        "min_clearance": compute_min_clearance(dist_map, path),
        "planning_time_ms": np.nan,
        "decision_time_ms": float(np.mean(decision_times)) if decision_times else np.nan,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--obstacle-density", type=float, default=0.25)
    parser.add_argument("--buffer", type=int, default=2)
    parser.add_argument("--window", type=int, default=17)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--out", type=str, default="results/eval.csv")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    cfg = EnvConfig(
        height=args.grid_size,
        width=args.grid_size,
        obstacle_density=args.obstacle_density,
        buffer_cells=args.buffer,
        window=args.window,
        seed=args.seed,
    )
    env = GridUavEnv(cfg)
    model = PPO.load(args.model)

    rng = np.random.default_rng(args.seed)
    records = []
    for ep in range(args.episodes):
        raw = generate_binary_map(cfg.height, cfg.width, cfg.obstacle_density, rng)
        obstacles = apply_safety_buffer(raw, cfg.buffer_cells)
        # consistent start/goal across both algorithms
        start = sample_free_cell(obstacles, rng)
        goal = sample_free_cell(obstacles, rng)
        env.set_fixed_scenario(obstacles, start, goal)
        env.reset()

        r1 = rollout_ppo(env, model)
        r1["algo"] = "PPO"
        r1["episode"] = ep
        records.append(r1)

        env.set_fixed_scenario(obstacles, start, goal)
        env.reset()
        r2 = plan_lazy_theta(env, obstacles, start, goal)
        r2["algo"] = "LazyTheta*"
        r2["episode"] = ep
        records.append(r2)

    df = pd.DataFrame.from_records(records)
    df.to_csv(args.out, index=False)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()


