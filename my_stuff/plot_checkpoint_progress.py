import argparse
import csv
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "my_stuff/.matplotlib_cache")
os.environ.setdefault("XDG_CACHE_HOME", "my_stuff/.cache")

import matplotlib.pyplot as plt


DEFAULT_RUN = Path("outputs/train/act_pusht_chunk50_nact10_seed1000_50k")
DEFAULT_EVAL_ROOT = Path("outputs/eval/checkpoint_progress")
DEFAULT_PLOT_ROOT = Path("my_stuff/experiment_notes/training_curves")
METRICS = [
    ("pc_success", "Success (%)"),
    ("avg_sum_reward", "Average Sum Reward"),
    ("avg_max_reward", "Average Max Reward"),
]


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def checkpoint_step(checkpoint_dir: Path) -> int:
    return int(checkpoint_dir.name)


def discover_checkpoints(run_dir: Path, start: int, stop: int, interval: int) -> list[Path]:
    checkpoints = []
    for step in range(start, stop + 1, interval):
        checkpoint_dir = run_dir / "checkpoints" / f"{step:06d}"
        pretrained_model = checkpoint_dir / "pretrained_model"
        if not pretrained_model.is_dir():
            raise FileNotFoundError(f"Missing checkpoint: {pretrained_model}")
        checkpoints.append(checkpoint_dir)
    return checkpoints


def command_text(command: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def build_eval_command(
    eval_command: str,
    checkpoint_dir: Path,
    output_dir: Path,
    device: str,
    episodes: int,
    batch_size: int,
    seed: int,
) -> list[str]:
    return [
        eval_command,
        f"--policy.path={checkpoint_dir / 'pretrained_model'}",
        "--env.type=pusht",
        f"--eval.n_episodes={episodes}",
        f"--eval.batch_size={batch_size}",
        "--eval.use_async_envs=false",
        f"--policy.device={device}",
        f"--seed={seed}",
        f"--output_dir={output_dir}",
    ]


def evaluate_checkpoints(
    args: argparse.Namespace,
    checkpoints: list[Path],
    eval_run_dir: Path,
) -> None:
    for checkpoint_dir in checkpoints:
        step = checkpoint_step(checkpoint_dir)
        output_dir = eval_run_dir / f"{step:06d}"
        eval_info = output_dir / "eval_info.json"
        command = build_eval_command(
            args.eval_command,
            checkpoint_dir,
            output_dir,
            args.device,
            args.episodes,
            args.batch_size,
            args.seed,
        )

        if eval_info.exists() and not args.force:
            print(f"[{step:06d}] existing evaluation: {eval_info}")
            continue

        print(f"[{step:06d}] {command_text(command)}")
        if not args.run:
            continue

        output_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(command, check=True)


def load_results(checkpoints: list[Path], eval_run_dir: Path) -> list[dict[str, Any]]:
    results = []
    missing = []
    for checkpoint_dir in checkpoints:
        step = checkpoint_step(checkpoint_dir)
        eval_info_path = eval_run_dir / f"{step:06d}" / "eval_info.json"
        if not eval_info_path.exists():
            missing.append(eval_info_path)
            continue

        eval_info = load_json(eval_info_path)
        overall = eval_info.get("overall", {})
        results.append(
            {
                "step": step,
                "checkpoint": str(checkpoint_dir / "pretrained_model"),
                "eval_info": str(eval_info_path),
                "n_episodes": overall.get("n_episodes"),
                "pc_success": overall.get("pc_success"),
                "avg_sum_reward": overall.get("avg_sum_reward"),
                "avg_max_reward": overall.get("avg_max_reward"),
            }
        )

    if missing:
        print(f"{len(missing)} checkpoint evaluation(s) are not complete yet.")
    return results


def write_csv(results: list[dict[str, Any]], output: Path) -> None:
    columns = [
        "step",
        "n_episodes",
        "pc_success",
        "avg_sum_reward",
        "avg_max_reward",
        "checkpoint",
        "eval_info",
    ]
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)


def write_json(results: list[dict[str, Any]], output: Path, args: argparse.Namespace) -> None:
    data = {
        "run_name": args.run_dir.name,
        "run_dir": str(args.run_dir),
        "evaluation": {
            "episodes": args.episodes,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "device": args.device,
        },
        "checkpoints": results,
    }
    with output.open("w") as f:
        json.dump(data, f, indent=2)


def plot_results(results: list[dict[str, Any]], output: Path, run_name: str) -> None:
    steps = [result["step"] for result in results]
    step_labels = [f"{step // 1000}k" for step in steps]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(16, 4.8))

    for axis, (metric, title) in zip(axes, METRICS, strict=True):
        values = [result[metric] for result in results]
        axis.plot(steps, values, marker="o", linewidth=2)
        for step, value in zip(steps, values, strict=True):
            axis.annotate(
                f"{value:.3g}",
                (step, value),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        axis.set_title(title)
        axis.set_xticks(steps, step_labels)
        axis.set_xlabel("Training Step")
        axis.grid(alpha=0.3)

    fig.suptitle(f"Checkpoint Performance: {run_name}")
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved LeRobot checkpoints and graph performance over training."
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--start", type=int, default=10_000)
    parser.add_argument("--stop", type=int, default=50_000)
    parser.add_argument("--interval", type=int, default=10_000)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--eval-command", default="lerobot-eval")
    parser.add_argument(
        "--run",
        action="store_true",
        help="Run missing evaluations. Without this option, only print their commands.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Repeat evaluations even when eval_info.json already exists.",
    )
    args = parser.parse_args()

    checkpoints = discover_checkpoints(args.run_dir, args.start, args.stop, args.interval)
    eval_run_dir = DEFAULT_EVAL_ROOT / args.run_dir.name
    plot_dir = DEFAULT_PLOT_ROOT / args.run_dir.name

    evaluate_checkpoints(args, checkpoints, eval_run_dir)
    results = load_results(checkpoints, eval_run_dir)
    if not results:
        if not args.run:
            print("\nNo checkpoint results to graph yet. Re-run with --run to evaluate them.")
        return

    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_path = plot_dir / "checkpoint_performance.png"
    csv_path = plot_dir / "checkpoint_performance.csv"
    json_path = plot_dir / "checkpoint_performance.json"
    plot_results(results, plot_path, args.run_dir.name)
    write_csv(results, csv_path)
    write_json(results, json_path, args)

    print(f"\nGraphed {len(results)} checkpoint evaluation(s)")
    print(f"Plot: {plot_path}")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
