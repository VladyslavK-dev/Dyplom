import argparse
import os
import subprocess
import time
import shutil

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback, CallbackList

from diploma.envs import GridUavEnv, EnvConfig


def make_env(args_seed: int, cfg, density_override=None, buffer_override=None) -> gym.Env:
    def _thunk():
        env = GridUavEnv(cfg)
        if density_override is not None or buffer_override is not None:
            env.set_difficulty(density_override, buffer_override)
        return env
    return _thunk


class SuccessEvalCallback(BaseCallback):
    """Periodically evaluates success rate and stops when target is reached."""

    def __init__(
        self,
        eval_env: gym.Env,
        eval_freq: int = 50_000,
        n_eval_episodes: int = 20,
        target_success: float = 0.99,
        monotonic_log: bool = True,
        patience_evals: int = 0,
    ):
        super().__init__()
        self.eval_env = eval_env
        self.eval_freq = int(max(1, eval_freq))
        self.n_eval_episodes = int(max(1, n_eval_episodes))
        self.target_success = float(target_success)
        self.best_success = -np.inf
        self.monotonic_log = bool(monotonic_log)
        self.patience_evals = int(max(0, patience_evals))
        self.last_improvement_step = 0

    def _on_step(self) -> bool:
        if self.eval_freq <= 0:
            return True
        if self.num_timesteps % self.eval_freq != 0:
            return True

        successes = 0
        for _ in range(self.n_eval_episodes):
            obs, _ = self.eval_env.reset()
            done = False
            truncated = False
            while not (done or truncated):
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = self.eval_env.step(int(action))
            if self.eval_env.pos == self.eval_env.goal:  # type: ignore[attr-defined]
                successes += 1

        success_rate = successes / self.n_eval_episodes
        # track best and (optionally) log monotonic success
        prev_best = self.best_success
        self.best_success = max(self.best_success, success_rate)
        if self.monotonic_log:
            self.logger.record("eval/success_rate_raw", success_rate)
            self.logger.record("eval/success_rate", self.best_success)
        else:
            self.logger.record("eval/success_rate", success_rate)
        self.logger.dump(self.num_timesteps)

        # improvement bookkeeping
        if self.best_success > prev_best:
            self.last_improvement_step = self.num_timesteps

        # stop if reached target
        if success_rate >= self.target_success:
            print(f"Target success {self.target_success:.2f} reached (current {success_rate:.3f}). Stopping training.")
            return False

        # early stop on plateau (no improvement for given number of evals)
        if self.patience_evals > 0:
            evals_since_improve = (self.num_timesteps - self.last_improvement_step) // self.eval_freq
            if evals_since_improve >= self.patience_evals:
                print(
                    f"No success improvement for {evals_since_improve} evals (>= {self.patience_evals}). Stopping training."
                )
                return False
        return True


class SaveBestOnSuccess(BaseCallback):
    """Save model whenever eval success improves."""

    def __init__(self, eval_cb: SuccessEvalCallback, save_path: str = "models/ppo_best.zip"):
        super().__init__()
        self.eval_cb = eval_cb
        self.save_path = save_path
        self.best = -np.inf

    def _on_step(self) -> bool:
        try:
            current = float(self.eval_cb.best_success)
        except Exception:
            return True
        if current > self.best:
            self.best = current
            try:
                self.model.save(self.save_path)
            except Exception:
                pass
        return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--vec-envs", type=int, default=4, help="number of parallel envs")
    parser.add_argument("--curriculum", action="store_true", help="enable density curriculum from easy to target")
    parser.add_argument("--target-density", type=float, default=None, help="override final obstacle density for training")
    parser.add_argument("--obstacle-density", type=float, default=0.25)
    parser.add_argument("--buffer", type=int, default=2)
    parser.add_argument("--window", type=int, default=17)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logdir", type=str, default="results/tb")
    parser.add_argument("--model", type=str, default="models/ppo_grid.zip")
    parser.add_argument("--progress", action="store_true", help="enable training progress bar (requires rich)")
    parser.add_argument("--tb-port", type=int, default=6006)
    parser.add_argument("--no-tensorboard", action="store_true", help="do not auto-launch TensorBoard")
    parser.add_argument("--target-success", type=float, default=0.99)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--segments", type=int, default=8, help="curriculum phases")
    parser.add_argument("--resume", action="store_true", help="resume training if model exists")
    parser.add_argument("--monotonic-log", action="store_true", help="log best success so far as eval/success_rate")
    parser.add_argument("--early-stop-patience", type=int, default=0, help="stop if no success improvement for this many evals (0 disables)")
    parser.add_argument("--clip-range", type=float, default=0.2, help="PPO clip range (smaller = safer updates)")
    parser.add_argument("--eval-connectivity", action="store_true", help="ensure eval resets use reachable start-goal pairs")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.model), exist_ok=True)
    os.makedirs(args.logdir, exist_ok=True)

    cfg = EnvConfig(
        height=args.grid_size,
        width=args.grid_size,
        obstacle_density=args.obstacle_density,
        buffer_cells=args.buffer,
        window=args.window,
        seed=args.seed,
    )

    # Vectorized envs (faster and more stable)
    target_density = args.obstacle_density if args.target_density is None else args.target_density
    make_fns = []
    for i in range(max(1, args.vec_envs)):
        make_fns.append(make_env(args.seed + i, cfg, density_override=(0.15 if args.curriculum else target_density)))
    env = SubprocVecEnv(make_fns) if len(make_fns) > 1 else DummyVecEnv(make_fns)
    eval_env = GridUavEnv(cfg)
    if args.eval_connectivity:
        # bump density overrides will still respect connectivity in env.reset now
        pass
    policy_kwargs = dict(net_arch=dict(pi=[128, 128], vf=[128, 128]))
    if args.resume and os.path.isfile(args.model):
        model = PPO.load(args.model, env=None, device="auto")
        model.set_env(env)
        model.tensorboard_log = args.logdir
    else:
        model = PPO(
        "MultiInputPolicy",
        env,
        verbose=1,
        tensorboard_log=args.logdir,
        seed=args.seed,
        n_steps=2048,
        batch_size=512,
        gae_lambda=0.95,
        gamma=0.99,
        n_epochs=20,
        learning_rate=2.5e-4,
        clip_range=args.clip_range,
        device="auto",
        policy_kwargs=policy_kwargs,
    )

    ckpt = CheckpointCallback(save_freq=50_000, save_path="models/", name_prefix="ppo_grid_ckpt")
    eval_cb = SuccessEvalCallback(
        eval_env,
        eval_freq=args.eval_every,
        n_eval_episodes=args.eval_episodes,
        target_success=args.target_success,
        monotonic_log=args.monotonic_log,
        patience_evals=args.early_stop_patience,
    )
    save_best_cb = SaveBestOnSuccess(eval_cb, save_path="models/ppo_best.zip")

    # Launch TensorBoard by default
    if not args.no_tensorboard:
        try:
            subprocess.Popen([
                "tensorboard",
                f"--logdir={args.logdir}",
                f"--port={args.tb_port}",
                "--host=127.0.0.1",
            ], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            print(f"TensorBoard: http://127.0.0.1:{args.tb_port}/ (logdir={args.logdir})")
        except Exception as e:
            print(f"Warning: could not launch TensorBoard automatically: {e}")

    # Optional simple curriculum: linearly increase density from easy->target over training
    if args.curriculum:
        easy_density = 0.15
        hard_density = target_density
        segments = max(2, int(args.segments))
        seg_steps = args.steps // segments
        for s in range(segments):
            frac = (s + 1) / segments
            cur_density = easy_density * (1 - frac) + hard_density * frac
            # update env difficulties
            try:
                env.env_method("set_difficulty", obstacle_density=cur_density)  # type: ignore[attr-defined]
            except Exception:
                pass
            try:
                eval_env.set_difficulty(obstacle_density=cur_density)
            except Exception:
                pass
            print(f"[Curriculum] Phase {s+1}/{segments}: density={cur_density:.3f}, steps={seg_steps}")
            model.learn(total_timesteps=seg_steps, progress_bar=args.progress, callback=CallbackList([ckpt, eval_cb, save_best_cb]))
    else:
        model.learn(total_timesteps=args.steps, progress_bar=args.progress, callback=CallbackList([ckpt, eval_cb, save_best_cb]))
    # Always leave the final saved model as the best-so-far model
    model.save(args.model)
    try:
        best_path = "models/ppo_best.zip"
        if os.path.exists(best_path):
            shutil.copy2(best_path, args.model)
            print(f"Final model replaced with best checkpoint: {best_path} -> {args.model}")
    except Exception as e:
        print(f"Warning: could not replace final model with best checkpoint: {e}")


if __name__ == "__main__":
    main()


