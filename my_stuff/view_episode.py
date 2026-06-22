import argparse

import matplotlib.pyplot as plt

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def image_for_matplotlib(image):
    """Convert a LeRobot image tensor to H,W,C for matplotlib."""
    if hasattr(image, "detach"):
        image = image.detach().cpu()
    if image.ndim == 3 and image.shape[0] in (1, 3):
        image = image.permute(1, 2, 0)
    return image


def scalar(value):
    if hasattr(value, "item"):
        return value.item()
    return value


def main():
    parser = argparse.ArgumentParser(description="Browse one LeRobot episode frame by frame.")
    parser.add_argument("--repo-id", default="lerobot/pusht")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--start-frame", type=int, default=0)
    args = parser.parse_args()

    dataset = LeRobotDataset(args.repo_id, episodes=[args.episode])
    if len(dataset) == 0:
        raise ValueError(f"No frames found for episode {args.episode} in {args.repo_id}")

    frame = max(0, min(args.start_frame, len(dataset) - 1))

    fig, ax = plt.subplots(figsize=(6, 6))
    fig.canvas.manager.set_window_title(f"{args.repo_id} episode {args.episode}")

    def render():
        sample = dataset[frame]
        image = image_for_matplotlib(sample["observation.image"])
        action = sample.get("action")
        state = sample.get("observation.state")
        timestamp = scalar(sample.get("timestamp", "?"))
        global_index = scalar(sample.get("index", "?"))
        frame_index = scalar(sample.get("frame_index", frame))

        ax.clear()
        ax.imshow(image)
        ax.axis("off")
        ax.set_title(
            "\n".join(
                [
                    f"{args.repo_id} | episode {args.episode}",
                    f"frame {frame + 1}/{len(dataset)} | dataset index {global_index} | episode frame_index {frame_index}",
                    f"timestamp={timestamp}",
                    f"state={state.tolist() if hasattr(state, 'tolist') else state}",
                    f"action={action.tolist() if hasattr(action, 'tolist') else action}",
                    "left/right: step | home/end: jump | q/esc: quit",
                ]
            ),
            fontsize=9,
        )
        fig.canvas.draw_idle()

    def on_key(event):
        nonlocal frame
        if event.key in ("right", "d"):
            frame = min(frame + 1, len(dataset) - 1)
        elif event.key in ("left", "a"):
            frame = max(frame - 1, 0)
        elif event.key in ("home",):
            frame = 0
        elif event.key in ("end",):
            frame = len(dataset) - 1
        elif event.key in ("q", "escape"):
            plt.close(fig)
            return
        else:
            return
        render()

    fig.canvas.mpl_connect("key_press_event", on_key)
    render()
    plt.show()


if __name__ == "__main__":
    main()
