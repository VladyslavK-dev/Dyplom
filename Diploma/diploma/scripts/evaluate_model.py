#!/usr/bin/env python3
"""
Comprehensive evaluation script for UAV path planning models.
Tests success rate, path quality metrics, and generalization across difficulty levels.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import csv

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from diploma.envs.grid_env import GridUavEnv, EnvConfig
from diploma.utils.metrics import compute_path_length, compute_num_maneuvers, compute_min_clearance
from diploma.algorithms.lazy_theta import lazy_theta_star


@dataclass
class EvaluationConfig:
    """Configuration for model evaluation."""
    model_path: str
    n_episodes: int = 1000
    difficulty_levels: List[Dict[str, Any]] = None
    save_results: bool = True
    output_dir: str = "evaluation_results"
    deterministic: bool = True
    render: bool = False

    def __post_init__(self):
        if self.difficulty_levels is None:
            self.difficulty_levels = [
                {'name': 'easy', 'obstacle_density': 0.15, 'buffer_cells': 3},
                {'name': 'medium', 'obstacle_density': 0.25, 'buffer_cells': 2},
                {'name': 'hard', 'obstacle_density': 0.35, 'buffer_cells': 1},
                {'name': 'expert', 'obstacle_density': 0.45, 'buffer_cells': 1},
            ]


@dataclass
class EpisodeResult:
    """Result of a single episode evaluation."""
    success: bool
    reward: float
    steps: int
    path_length: float
    num_maneuvers: int
    min_clearance: float
    start_pos: Tuple[int, int]
    goal_pos: Tuple[int, int]
    final_pos: Tuple[int, int]
    distance_to_goal: float
    planning_time_ms: float = 0.0


class ModelEvaluator:
    """Comprehensive model evaluator for UAV path planning."""

    def __init__(self, config: EvaluationConfig):
        self.config = config
        self.results: List[EpisodeResult] = []

        # Load the model
        print(f"Loading model from {config.model_path}")
        self.model = PPO.load(config.model_path, device="auto")

        # Create evaluation environments for different difficulty levels
        self.eval_envs = {}
        for level in config.difficulty_levels:
            env_config = EnvConfig(
                height=64,
                width=64,
                obstacle_density=level['obstacle_density'],
                buffer_cells=level['buffer_cells'],
                window=17,
                max_steps_factor=4,
                seed=999
            )
            env = Monitor(GridUavEnv(env_config))
            self.eval_envs[level['name']] = env

    def evaluate_single_episode(self, env: GridUavEnv, deterministic: bool = True) -> EpisodeResult:
        """Evaluate a single episode."""
        obs, info = env.reset()
        start_pos = info['start']
        goal_pos = info['goal']

        path = [start_pos]
        total_reward = 0
        steps = 0
        terminated = truncated = False

        start_time = time.time()

        while not (terminated or truncated):
            action, _ = self.model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            steps += 1
            path.append(info['pos'])

        planning_time = (time.time() - start_time) * 1000  # Convert to ms

        # Compute path metrics
        path_length = compute_path_length(path)
        num_maneuvers = compute_num_maneuvers(path)
        min_clearance = compute_min_clearance(env.distance_map, path)

        # Check success criteria
        success = (
            terminated and not truncated and  # Reached goal without timeout
            total_reward > 8.0  # High reward indicates success
        )

        final_pos = info['pos']
        distance_to_goal = np.hypot(final_pos[0] - goal_pos[0], final_pos[1] - goal_pos[1])

        return EpisodeResult(
            success=success,
            reward=total_reward,
            steps=steps,
            path_length=path_length,
            num_maneuvers=num_maneuvers,
            min_clearance=min_clearance,
            start_pos=start_pos,
            goal_pos=goal_pos,
            final_pos=final_pos,
            distance_to_goal=distance_to_goal,
            planning_time_ms=planning_time
        )

    def evaluate_difficulty_level(self, level_name: str, n_episodes: int) -> Dict[str, Any]:
        """Evaluate model on a specific difficulty level."""
        print(f"\nEvaluating on {level_name} difficulty ({n_episodes} episodes)...")

        env = self.eval_envs[level_name]
        level_results = []

        for i in range(n_episodes):
            if (i + 1) % 100 == 0:
                print(f"  Episode {i + 1}/{n_episodes}...")

            result = self.evaluate_single_episode(env, self.config.deterministic)
            level_results.append(result)

        # Compute statistics
        success_rate = np.mean([r.success for r in level_results])
        avg_reward = np.mean([r.reward for r in level_results])
        avg_steps = np.mean([r.steps for r in level_results])
        avg_path_length = np.mean([r.path_length for r in level_results])
        avg_maneuvers = np.mean([r.num_maneuvers for r in level_results])
        avg_clearance = np.mean([r.min_clearance for r in level_results])
        avg_planning_time = np.mean([r.planning_time_ms for r in level_results])

        # Success statistics
        successful_results = [r for r in level_results if r.success]
        if successful_results:
            success_avg_reward = np.mean([r.reward for r in successful_results])
            success_avg_steps = np.mean([r.steps for r in successful_results])
            success_avg_path_length = np.mean([r.path_length for r in successful_results])
        else:
            success_avg_reward = success_avg_steps = success_avg_path_length = 0

        stats = {
            'difficulty': level_name,
            'n_episodes': n_episodes,
            'success_rate': success_rate,
            'avg_reward': avg_reward,
            'avg_steps': avg_steps,
            'avg_path_length': avg_path_length,
            'avg_maneuvers': avg_maneuvers,
            'avg_clearance': avg_clearance,
            'avg_planning_time_ms': avg_planning_time,
            'success_avg_reward': success_avg_reward,
            'success_avg_steps': success_avg_steps,
            'success_avg_path_length': success_avg_path_length,
            'episode_results': level_results
        }

        return stats

    def evaluate_all_levels(self) -> Dict[str, Any]:
        """Evaluate model across all difficulty levels."""
        print("Starting comprehensive evaluation...")

        all_stats = {}
        overall_results = []

        for level in self.config.difficulty_levels:
            level_name = level['name']
            stats = self.evaluate_difficulty_level(level_name, self.config.n_episodes)
            all_stats[level_name] = stats
            overall_results.extend(stats['episode_results'])

        # Compute overall statistics
        overall_success_rate = np.mean([r.success for r in overall_results])
        overall_avg_reward = np.mean([r.reward for r in overall_results])

        overall_stats = {
            'model_path': self.config.model_path,
            'total_episodes': len(overall_results),
            'overall_success_rate': overall_success_rate,
            'overall_avg_reward': overall_avg_reward,
            'difficulty_breakdown': all_stats,
            'evaluation_config': self.config.__dict__
        }

        return overall_stats

    def save_results(self, results: Dict[str, Any], output_dir: Optional[str] = None):
        """Save evaluation results to files."""
        if output_dir is None:
            output_dir = self.config.output_dir

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save overall results
        with open(output_path / "evaluation_results.json", "w") as f:
            # Convert results to serializable format
            serializable_results = self._make_serializable(results)
            json.dump(serializable_results, f, indent=2)

        # Save CSV summary
        self._save_csv_summary(results, output_path / "evaluation_summary.csv")

        # Save detailed episode results
        self._save_detailed_results(results, output_path / "detailed_results.csv")

        print(f"Results saved to {output_path}")

    def _make_serializable(self, obj):
        """Make object serializable by converting numpy types and tuples."""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, tuple):
            return list(obj)
        elif isinstance(obj, np.number):
            return obj.item()
        elif isinstance(obj, EpisodeResult):
            return {
                'success': obj.success,
                'reward': float(obj.reward),
                'steps': obj.steps,
                'path_length': float(obj.path_length),
                'num_maneuvers': obj.num_maneuvers,
                'min_clearance': float(obj.min_clearance),
                'start_pos': list(obj.start_pos),
                'goal_pos': list(obj.goal_pos),
                'final_pos': list(obj.final_pos),
                'distance_to_goal': float(obj.distance_to_goal),
                'planning_time_ms': float(obj.planning_time_ms)
            }
        else:
            return obj

    def _save_csv_summary(self, results: Dict[str, Any], csv_path: Path):
        """Save summary statistics to CSV."""
        with open(csv_path, 'w', newline='') as csvfile:
            fieldnames = ['difficulty', 'success_rate', 'avg_reward', 'avg_steps',
                         'avg_path_length', 'avg_maneuvers', 'avg_clearance']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()

            for level_name, level_stats in results['difficulty_breakdown'].items():
                writer.writerow({
                    'difficulty': level_name,
                    'success_rate': ".4f",
                    'avg_reward': ".4f",
                    'avg_steps': ".2f",
                    'avg_path_length': ".4f",
                    'avg_maneuvers': ".2f",
                    'avg_clearance': ".4f"
                })

    def _save_detailed_results(self, results: Dict[str, Any], csv_path: Path):
        """Save detailed episode results to CSV."""
        with open(csv_path, 'w', newline='') as csvfile:
            fieldnames = ['difficulty', 'episode', 'success', 'reward', 'steps',
                         'path_length', 'num_maneuvers', 'min_clearance',
                         'start_x', 'start_y', 'goal_x', 'goal_y',
                         'final_x', 'final_y', 'distance_to_goal', 'planning_time_ms']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()

            episode_counter = 0
            for level_name, level_stats in results['difficulty_breakdown'].items():
                for result in level_stats['episode_results']:
                    writer.writerow({
                        'difficulty': level_name,
                        'episode': episode_counter,
                        'success': result.success,
                        'reward': ".4f",
                        'steps': result.steps,
                        'path_length': ".4f",
                        'num_maneuvers': result.num_maneuvers,
                        'min_clearance': ".4f",
                        'start_x': result.start_pos[0],
                        'start_y': result.start_pos[1],
                        'goal_x': result.goal_pos[0],
                        'goal_y': result.goal_pos[1],
                        'final_x': result.final_pos[0],
                        'final_y': result.final_pos[1],
                        'distance_to_goal': ".4f",
                        'planning_time_ms': ".2f"
                    })
                    episode_counter += 1


def print_evaluation_summary(results: Dict[str, Any]):
    """Print a formatted summary of evaluation results."""
    print("\n" + "="*80)
    print("MODEL EVALUATION SUMMARY")
    print("="*80)
    print(".1%")
    print(".4f")
    print(f"Total Episodes: {results['total_episodes']}")
    print()

    print("PER-DIFFICULTY BREAKDOWN:")
    print("-" * 40)

    for level_name, level_stats in results['difficulty_breakdown'].items():
        print(f"\n{level_name.upper()} ({level_stats['n_episodes']} episodes):")
        print(".1%")
        print(".4f")
        print(".2f")
        print(".4f")
        print(".2f")
        print(".4f")
        print(".2f")

    print("\n" + "="*80)

    # Check if we achieved 99%+ success rate
    if results['overall_success_rate'] >= 0.99:
        print("🎉 SUCCESS! Model achieved 99%+ success rate!")
    elif results['overall_success_rate'] >= 0.95:
        print("✅ Excellent! Model achieved 95%+ success rate!")
    elif results['overall_success_rate'] >= 0.90:
        print("👍 Good! Model achieved 90%+ success rate!")
    else:
        print("⚠️  Model needs improvement. Success rate below 90%.")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate UAV path planning model")
    parser.add_argument("model_path", help="Path to the trained model")
    parser.add_argument("--episodes", type=int, default=1000,
                       help="Number of episodes per difficulty level")
    parser.add_argument("--output-dir", default="evaluation_results",
                       help="Output directory for results")
    parser.add_argument("--no-save", action="store_true",
                       help="Don't save results to files")
    parser.add_argument("--stochastic", action="store_true",
                       help="Use stochastic actions instead of deterministic")

    args = parser.parse_args()

    # Create evaluation configuration
    config = EvaluationConfig(
        model_path=args.model_path,
        n_episodes=args.episodes,
        save_results=not args.no_save,
        output_dir=args.output_dir,
        deterministic=not args.stochastic
    )

    # Create evaluator and run evaluation
    evaluator = ModelEvaluator(config)
    results = evaluator.evaluate_all_levels()

    # Print summary
    print_evaluation_summary(results)

    # Save results if requested
    if config.save_results:
        evaluator.save_results(results, config.output_dir)


if __name__ == "__main__":
    main()
