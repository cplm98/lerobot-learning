import argparse
import json
from pathlib import Path


POLICY_KEYS = [
    "type",
    "n_obs_steps",
    "chunk_size",
    "n_action_steps",
    "vision_backbone",
    "pretrained_backbone_weights",
    "dim_model",
    "n_heads",
    "dim_feedforward",
    "n_encoder_layers",
    "n_decoder_layers",
    "use_vae",
    "latent_dim",
    "n_vae_encoder_layers",
    "temporal_ensemble_coeff",
    "dropout",
    "kl_weight",
    "optimizer_lr",
    "optimizer_weight_decay",
    "optimizer_lr_backbone",
]

TRAIN_KEYS = [
    "output_dir",
    "job_name",
    "seed",
    "batch_size",
    "steps",
    "save_freq",
    "eval_freq",
    "num_workers",
    "use_policy_training_preset",
]


def load_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def pick(data: dict, keys: list[str]) -> dict:
    return {key: data.get(key) for key in keys if key in data}


def timestamp_from_eval_info_path(path: Path) -> str:
    """Extract YYYY-MM-DD_HH-MM-SS from outputs/eval/YYYY-MM-DD/HH-MM-SS_run/eval_info.json."""
    if len(path.parts) >= 3:
        date_part = path.parent.parent.name
        time_and_name = path.parent.name
        time_part = "_".join(time_and_name.split("_")[:1])
        if date_part.count("-") == 2 and time_part.count("-") == 2:
            return f"{date_part}_{time_part}"
    return "unknown-time"


def safe_filename_part(value: str | None) -> str:
    if not value:
        return "unknown-run"
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in value)


def main():
    parser = argparse.ArgumentParser(description="Summarize a LeRobot training checkpoint and eval result.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/train/act_pusht_smoke/checkpoints/001000/pretrained_model"),
        help="Path to a saved pretrained_model checkpoint directory.",
    )
    parser.add_argument(
        "--eval-info",
        type=Path,
        default=Path("outputs/eval/2026-06-21/15-53-36_pusht_act/eval_info.json"),
        help="Path to eval_info.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Where to write the compact summary JSON.",
    )
    args = parser.parse_args()

    policy_config = load_json(args.checkpoint / "config.json")
    train_config = load_json(args.checkpoint / "train_config.json")
    eval_info = load_json(args.eval_info)
    timestamp = timestamp_from_eval_info_path(args.eval_info)
    run_name = train_config.get("job_name") or Path(train_config.get("output_dir", "")).name
    if args.output is None:
        args.output = Path(f"my_stuff/experiment_notes/{timestamp}_{safe_filename_part(run_name)}.json")
    overall_eval = eval_info.get("overall", {})
    policy_summary = pick(
        policy_config,
        [
            "type",
            "n_obs_steps",
            "chunk_size",
            "n_action_steps",
            "vision_backbone",
            "use_vae",
            "latent_dim",
            "temporal_ensemble_coeff",
        ],
    )

    summary = {
        "summary": {
            "run_name": run_name,
            "experiment_timestamp": timestamp,
            "dataset": train_config.get("dataset", {}).get("repo_id"),
            "checkpoint_step": (args.checkpoint.parent.name if args.checkpoint.name == "pretrained_model" else None),
            "key_model_parameters": policy_summary,
            "training": {
                "steps": train_config.get("steps"),
                "batch_size": train_config.get("batch_size"),
                "device": policy_config.get("device"),
                "optimizer": train_config.get("optimizer", {}).get("type"),
                "learning_rate": train_config.get("optimizer", {}).get("lr"),
            },
            "performance": {
                "pc_success": overall_eval.get("pc_success"),
                "avg_sum_reward": overall_eval.get("avg_sum_reward"),
                "avg_max_reward": overall_eval.get("avg_max_reward"),
                "n_episodes": overall_eval.get("n_episodes"),
            },
            "metric_notes": {
                "pc_success": "Percent of eval episodes where the environment reported success at least once.",
                "avg_sum_reward": "Mean total reward accumulated over each eval episode.",
                "avg_max_reward": "Mean best single-step reward reached during each eval episode; useful for partial progress.",
            },
        },
        "checkpoint": str(args.checkpoint),
        "eval_info": str(args.eval_info),
        "dataset": train_config.get("dataset", {}),
        "policy": pick(policy_config, POLICY_KEYS),
        "input_features": policy_config.get("input_features", {}),
        "output_features": policy_config.get("output_features", {}),
        "training": pick(train_config, TRAIN_KEYS),
        "optimizer": train_config.get("optimizer"),
        "scheduler": train_config.get("scheduler"),
        "eval": {
            "overall": overall_eval,
            "per_group": eval_info.get("per_group"),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
