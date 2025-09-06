from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def binom_ci_wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return center - margin, center + margin


def plot_eval_summary(csv_path: str, out_dir: Optional[str] = None) -> None:
    df = pd.read_csv(csv_path)
    if out_dir is None:
        out_dir = "plots"

    sns.set(style="whitegrid")

    # Success rate with 95% CI
    fig, ax = plt.subplots(figsize=(6, 4))
    rows = []
    for algo, group in df.groupby("algo"):
        s = int(group["success"].sum())
        n = int(group.shape[0])
        lo, hi = binom_ci_wilson(s, n)
        rows.append({"algo": algo, "success_rate": s / n, "lo": lo, "hi": hi})
    sdf = pd.DataFrame(rows)
    ax.bar(sdf["algo"], sdf["success_rate"], color=["#4C78A8", "#F58518"]) 
    ax.errorbar(sdf["algo"], sdf["success_rate"], yerr=[sdf["success_rate"] - sdf["lo"], sdf["hi"] - sdf["success_rate"]], fmt="none", ecolor="black", capsize=4)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Success rate")
    plt.tight_layout()
    fig.savefig(f"{out_dir}/success_rate.png", dpi=150)
    plt.close(fig)

    # Box plots
    for metric in ["path_length", "steps", "min_clearance", "planning_time_ms", "decision_time_ms"]:
        if metric not in df.columns:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df, x="algo", y=metric, ax=ax)
        plt.tight_layout()
        fig.savefig(f"{out_dir}/{metric}.png", dpi=150)
        plt.close(fig)


