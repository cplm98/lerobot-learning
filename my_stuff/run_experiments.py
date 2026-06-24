import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_CONFIG = Path("my_stuff/act_experiment_grid.json")
DEFAULT_TRAIN_ROOT = Path("outputs/train")
DEFAULT_EVAL_ROOT = Path("outputs/eval")
DEFAULT_NOTES_ROOT = Path("my_stuff/experiment_notes")
DEFAULT_MANIFEST_ROOT = DEFAULT_NOTES_ROOT / "run_manifests"


@dataclass
class Experiment:
    name: str
    dataset_repo_id: str
    policy_type: str
    device: str
    seed: int
    batch_size: int
    steps: int
    eval_episodes: int
    eval_batch_size: int
    policy: dict[str, Any]


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def merge_experiment(defaults: dict[str, Any], raw: dict[str, Any]) -> Experiment:
    merged = {**defaults, **raw}
    policy = dict(defaults.get("policy", {}))
    policy.update(raw.get("policy", {}))
    return Experiment(
        name=merged["name"],
        dataset_repo_id=merged.get("dataset_repo_id", "lerobot/pusht"),
        policy_type=merged.get("policy_type", "act"),
        device=merged.get("device", "mps"),
        seed=int(merged.get("seed", 1000)),
        batch_size=int(merged.get("batch_size", 8)),
        steps=int(merged.get("steps", 10000)),
        eval_episodes=int(merged.get("eval_episodes", 50)),
        eval_batch_size=int(merged.get("eval_batch_size", 1)),
        policy=policy,
    )


def load_experiments(path: Path) -> list[Experiment]:
    config = load_json(path)
    defaults = config.get("defaults", {})
    experiments = [merge_experiment(defaults, raw) for raw in config.get("experiments", [])]
    if not experiments:
        raise SystemExit(f"No experiments found in {path}")
    return experiments


def cli_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return str(value)


def step_dir_name(steps: int) -> str:
    return f"{steps:06d}"


def command_text(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def run_command(cmd: list[str], *, dry_run: bool) -> None:
    print(command_text(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def dated_eval_dir(eval_root: Path, name: str) -> Path:
    now = datetime.now()
    return eval_root / now.strftime("%Y-%m-%d") / f"{now.strftime('%H-%M-%S')}_{name}"


def build_train_cmd(args: argparse.Namespace, exp: Experiment, train_dir: Path) -> list[str]:
    cmd = [
        args.train_cmd,
        f"--dataset.repo_id={exp.dataset_repo_id}",
        f"--policy.type={exp.policy_type}",
        f"--policy.device={exp.device}",
        f"--output_dir={train_dir}",
        f"--job_name={exp.name}",
        f"--batch_size={exp.batch_size}",
        f"--steps={exp.steps}",
        f"--save_freq={exp.steps}",
        f"--seed={exp.seed}",
        "--wandb.enable=false",
        "--policy.push_to_hub=false",
    ]
    for key, value in sorted(exp.policy.items()):
        cmd.append(f"--policy.{key}={cli_value(value)}")
    return cmd


def build_eval_cmd(args: argparse.Namespace, exp: Experiment, checkpoint: Path, eval_dir: Path) -> list[str]:
    return [
        args.eval_cmd,
        f"--policy.path={checkpoint}",
        "--env.type=pusht",
        f"--eval.n_episodes={exp.eval_episodes}",
        f"--eval.batch_size={exp.eval_batch_size}",
        "--eval.use_async_envs=false",
        f"--policy.device={exp.device}",
        f"--seed={exp.seed}",
        f"--output_dir={eval_dir}",
    ]


def build_summary_cmd(checkpoint: Path, eval_info: Path) -> list[str]:
    return [
        sys.executable,
        "my_stuff/summarize_experiment.py",
        f"--checkpoint={checkpoint}",
        f"--eval-info={eval_info}",
    ]


def build_plot_cmd(output_dir: Path) -> list[str]:
    return [
        sys.executable,
        "my_stuff/plot_experiment_results.py",
        f"--output-dir={output_dir}",
    ]


def write_manifest(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=2)


def select_experiments(experiments: list[Experiment], only: list[str]) -> list[Experiment]:
    if not only:
        return experiments
    wanted = set(only)
    selected = [exp for exp in experiments if exp.name in wanted]
    missing = sorted(wanted - {exp.name for exp in selected})
    if missing:
        raise SystemExit(f"Unknown experiment name(s): {', '.join(missing)}")
    return selected


def run_experiment(args: argparse.Namespace, exp: Experiment) -> dict[str, Any]:
    train_dir = args.train_root / exp.name
    checkpoint = train_dir / "checkpoints" / step_dir_name(exp.steps) / "pretrained_model"
    eval_dir = dated_eval_dir(args.eval_root, exp.name)
    eval_info = eval_dir / "eval_info.json"
    manifest_path = args.manifest_root / f"{exp.name}.json"

    train_cmd = build_train_cmd(args, exp, train_dir)
    eval_cmd = build_eval_cmd(args, exp, checkpoint, eval_dir)
    summary_cmd = build_summary_cmd(checkpoint, eval_info)

    manifest: dict[str, Any] = {
        "name": exp.name,
        "status": "planned" if args.dry_run else "running",
        "experiment": {
            "dataset_repo_id": exp.dataset_repo_id,
            "policy_type": exp.policy_type,
            "device": exp.device,
            "seed": exp.seed,
            "batch_size": exp.batch_size,
            "steps": exp.steps,
            "eval_episodes": exp.eval_episodes,
            "eval_batch_size": exp.eval_batch_size,
            "policy": exp.policy,
        },
        "paths": {
            "train_dir": str(train_dir),
            "checkpoint": str(checkpoint),
            "eval_dir": str(eval_dir),
            "eval_info": str(eval_info),
        },
        "commands": {
            "train": command_text(train_cmd),
            "eval": command_text(eval_cmd),
            "summarize": command_text(summary_cmd),
        },
    }
    if not args.dry_run:
        write_manifest(manifest_path, manifest)

    if args.skip_train:
        print(f"\n[{exp.name}] train skipped")
    elif checkpoint.exists() and not args.force_train:
        print(f"\n[{exp.name}] checkpoint exists, train skipped: {checkpoint}")
    else:
        print(f"\n[{exp.name}] train")
        run_command(train_cmd, dry_run=args.dry_run)

    if not args.dry_run and not checkpoint.exists():
        raise FileNotFoundError(f"Expected checkpoint not found: {checkpoint}")

    if args.skip_eval:
        print(f"\n[{exp.name}] eval skipped")
    else:
        print(f"\n[{exp.name}] eval")
        run_command(eval_cmd, dry_run=args.dry_run)

    if not args.dry_run and not args.skip_eval and not eval_info.exists():
        raise FileNotFoundError(f"Expected eval_info.json not found: {eval_info}")

    if args.skip_summary:
        print(f"\n[{exp.name}] summary skipped")
    else:
        print(f"\n[{exp.name}] summarize")
        run_command(summary_cmd, dry_run=args.dry_run)

    manifest["status"] = "planned" if args.dry_run else "complete"
    if not args.dry_run:
        write_manifest(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run repeatable LeRobot train/eval/summarize experiment sweeps."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="JSON experiment grid. Defaults to my_stuff/act_experiment_grid.json.",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Actually execute commands. Without this, the runner prints the plan only.",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=[],
        help="Optional experiment names to run from the config.",
    )
    parser.add_argument("--train-root", type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument("--notes-root", type=Path, default=DEFAULT_NOTES_ROOT)
    parser.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST_ROOT)
    parser.add_argument("--train-cmd", default="lerobot-train")
    parser.add_argument("--eval-cmd", default="lerobot-eval")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-summary", action="store_true")
    parser.add_argument("--skip-plot", action="store_true")
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="Train again even if the expected checkpoint already exists.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue to later experiments if one experiment fails.",
    )
    args = parser.parse_args()
    args.dry_run = not args.run

    experiments = select_experiments(load_experiments(args.config), args.only)
    mode = "DRY RUN" if args.dry_run else "RUN"
    print(f"{mode}: {len(experiments)} experiment(s) from {args.config}")

    failures = []
    for exp in experiments:
        try:
            run_experiment(args, exp)
        except Exception as exc:
            failures.append((exp.name, exc))
            print(f"\n[{exp.name}] failed: {exc}", file=sys.stderr)
            if not args.continue_on_error:
                break

    if not args.skip_plot:
        print("\n[all] plot summaries")
        run_command(build_plot_cmd(args.notes_root / "plots"), dry_run=args.dry_run)

    if failures:
        print("\nFailures:", file=sys.stderr)
        for name, exc in failures:
            print(f"- {name}: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
