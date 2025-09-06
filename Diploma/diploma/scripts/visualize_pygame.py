import argparse
import time

import numpy as np
import pygame
from stable_baselines3 import PPO

from diploma.envs import GridUavEnv, EnvConfig
from diploma.utils.map_utils import apply_safety_buffer, generate_binary_map, sample_free_cell


def draw_grid(screen, cell, obstacles, start, goal, agent_pos, path):
    H, W = obstacles.shape
    for x in range(H):
        for y in range(W):
            rect = pygame.Rect(y * cell, x * cell, cell, cell)
            color = (40, 40, 40) if obstacles[x, y] else (220, 220, 220)
            pygame.draw.rect(screen, color, rect)
    # path
    for p in path:
        rect = pygame.Rect(p[1] * cell, p[0] * cell, cell, cell)
        pygame.draw.rect(screen, (200, 100, 255), rect)
    # start/goal
    pygame.draw.rect(screen, (80, 180, 80), pygame.Rect(start[1] * cell, start[0] * cell, cell, cell))
    pygame.draw.rect(screen, (200, 60, 60), pygame.Rect(goal[1] * cell, goal[0] * cell, cell, cell))
    # agent
    pygame.draw.circle(screen, (30, 30, 220), (agent_pos[1] * cell + cell // 2, agent_pos[0] * cell + cell // 2), max(3, cell // 3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--obstacle-density", type=float, default=0.25)
    parser.add_argument("--buffer", type=int, default=2)
    parser.add_argument("--window", type=int, default=17)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--cell", type=int, default=10)
    args = parser.parse_args()

    cfg = EnvConfig(height=args.grid_size, width=args.grid_size, obstacle_density=args.obstacle_density, buffer_cells=args.buffer, window=args.window, seed=args.seed)
    env = GridUavEnv(cfg)
    model = PPO.load(args.model)

    rng = np.random.default_rng(args.seed)
    raw = generate_binary_map(cfg.height, cfg.width, cfg.obstacle_density, rng)
    obstacles = apply_safety_buffer(raw, cfg.buffer_cells)
    start = sample_free_cell(obstacles, rng)
    goal = sample_free_cell(obstacles, rng)
    env.set_fixed_scenario(obstacles, start, goal)
    obs, _ = env.reset()

    pygame.init()
    screen = pygame.display.set_mode((args.grid_size * args.cell, args.grid_size * args.cell))
    pygame.display.set_caption("UAV PPO Visualization")
    clock = pygame.time.Clock()

    running = True
    path = [env.start]
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(int(action))
        path.append(env.pos)

        screen.fill((255, 255, 255))
        draw_grid(screen, args.cell, obstacles, start, goal, env.pos, path)
        pygame.display.flip()
        clock.tick(20)

        if done or truncated:
            time.sleep(1.0)
            running = False

    pygame.quit()


if __name__ == "__main__":
    main()


