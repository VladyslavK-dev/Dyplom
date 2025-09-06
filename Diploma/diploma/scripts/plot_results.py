import argparse
import os

from diploma.utils.plotting import plot_eval_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="results/eval.csv")
    parser.add_argument("--outdir", type=str, default="plots")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    plot_eval_summary(args.csv, args.outdir)
    print(f"Saved plots to {args.outdir}")


if __name__ == "__main__":
    main()


