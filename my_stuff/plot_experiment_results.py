import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "my_stuff/.matplotlib_cache")
os.environ.setdefault("XDG_CACHE_HOME", "my_stuff/.cache")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def load_summaries(paths: list[Path]) -> list[dict]:
    records = []
    for path in paths:
        with path.open() as f:
            data = json.load(f)
        summary = data.get("summary")
        if summary is None:
            print(f"Skipping {path}: no top-level summary object")
            continue
        performance = summary.get("performance", {})
        params = summary.get("key_model_parameters", {})
        training = summary.get("training", {})
        records.append(
            {
                "path": path,
                "run_name": summary.get("run_name") or path.stem,
                "timestamp": summary.get("experiment_timestamp"),
                "steps": training.get("steps"),
                "chunk_size": params.get("chunk_size"),
                "n_action_steps": params.get("n_action_steps"),
                "pc_success": performance.get("pc_success"),
                "avg_sum_reward": performance.get("avg_sum_reward"),
                "avg_max_reward": performance.get("avg_max_reward"),
                "n_episodes": performance.get("n_episodes"),
            }
        )
    return records


def policy_group(record: dict) -> str:
    return str(record["run_name"])


def group_colors(records: list[dict]) -> dict[str, tuple[float, float, float, float]]:
    groups = sorted({policy_group(record) for record in records})
    cmap = plt.get_cmap("tab10")
    return {group: cmap(index % cmap.N) for index, group in enumerate(groups)}


def trial_label(record: dict) -> str:
    return (
        f"{record['timestamp']}\n"
        f"steps={record['steps']}, chunk={record['chunk_size']}, exec={record['n_action_steps']}"
    )


def plot_bar(records: list[dict], metric: str, ylabel: str, output: Path) -> None:
    colors_by_group = group_colors(records)
    colors = [colors_by_group[policy_group(record)] for record in records]
    fig, ax = plt.subplots(figsize=(max(8, len(records) * 1.7), 5.5))
    xs = list(range(len(records)))
    values = [record[metric] for record in records]
    labels = [trial_label(record) for record in records]

    bars = ax.bar(xs, values, color=colors)
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3g}" if isinstance(value, float) else str(value),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Experiment Comparison: {ylabel}")
    ax.grid(axis="y", alpha=0.25)
    handles = [Patch(color=color, label=group) for group, color in colors_by_group.items()]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_combined(records: list[dict], output: Path) -> None:
    colors_by_group = group_colors(records)
    colors = [colors_by_group[policy_group(record)] for record in records]
    metrics = [
        ("pc_success", "Success (%)"),
        ("avg_sum_reward", "Avg Sum Reward"),
        ("avg_max_reward", "Avg Max Reward"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 5.5))
    xs = list(range(len(records)))
    labels = [trial_label(record) for record in records]

    for ax, (metric, title) in zip(axes, metrics, strict=True):
        values = [record[metric] for record in records]
        bars = ax.bar(xs, values, color=colors)
        for bar, value in zip(bars, values, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.3g}" if isinstance(value, float) else str(value),
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(i + 1) for i in xs])
        ax.grid(axis="y", alpha=0.25)

    eval_handles = [Patch(color=colors[i], label=f"{i + 1}: {label}") for i, label in enumerate(labels)]
    group_handles = [Patch(color=color, label=group) for group, color in colors_by_group.items()]
    fig.legend(handles=eval_handles, loc="lower center", ncol=2, fontsize=8)
    axes[-1].legend(handles=group_handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.subplots_adjust(bottom=0.34, right=0.81, wspace=0.3)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def write_csv(records: list[dict], output: Path) -> None:
    columns = [
        "run_name",
        "policy_group",
        "timestamp",
        "steps",
        "chunk_size",
        "n_action_steps",
        "n_episodes",
        "pc_success",
        "avg_sum_reward",
        "avg_max_reward",
        "path",
    ]
    with output.open("w") as f:
        f.write(",".join(columns) + "\n")
        for record in records:
            row = [policy_group(record) if col == "policy_group" else str(record.get(col, "")) for col in columns]
            f.write(",".join(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Plot LeRobot experiment note summaries.")
    parser.add_argument(
        "notes",
        nargs="*",
        type=Path,
        help="Experiment note JSON files. Defaults to my_stuff/experiment_notes/*.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("my_stuff/experiment_notes/plots"),
        help="Directory where plots and CSV are written.",
    )
    args = parser.parse_args()

    note_paths = args.notes or sorted(Path("my_stuff/experiment_notes").glob("*.json"))
    records = load_summaries(note_paths)
    if not records:
        raise SystemExit("No experiment summaries found.")

    records.sort(key=lambda record: (record["timestamp"] or "", record["run_name"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_combined(records, args.output_dir / "experiment_metrics_combined.png")
    plot_bar(records, "pc_success", "Success (%)", args.output_dir / "experiment_pc_success.png")
    plot_bar(
        records,
        "avg_sum_reward",
        "Avg Sum Reward",
        args.output_dir / "experiment_avg_sum_reward.png",
    )
    plot_bar(
        records,
        "avg_max_reward",
        "Avg Max Reward",
        args.output_dir / "experiment_avg_max_reward.png",
    )
    write_csv(records, args.output_dir / "experiment_metrics.csv")

    print(f"Loaded {len(records)} experiment summaries")
    print(f"Wrote plots and CSV to {args.output_dir}")


if __name__ == "__main__":
    main()
