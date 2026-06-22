from pathlib import Path

import matplotlib.pyplot as plt
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("lerobot/pusht")

actions = []
episode_indices = []

for i in range(len(dataset)):
    sample = dataset[i]
    actions.append(sample["action"])
    episode_indices.append(sample["episode_index"])

actions = torch.stack(actions).numpy()
episode_indices = torch.tensor(episode_indices).numpy()

out = Path("outputs/plots")
out.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(7, 7))
plt.scatter(actions[:, 0], actions[:, 1], s=2, alpha=0.25)
plt.xlabel("action[0]")
plt.ylabel("action[1]")
plt.title("PushT action distribution")
plt.axis("equal")
plt.tight_layout()
plt.savefig(out / "pusht_action_scatter.png", dpi=200)

plt.figure(figsize=(10, 4))
plt.plot(actions[:1000, 0], label="action[0]")
plt.plot(actions[:1000])
plt.show()