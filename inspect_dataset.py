from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("lerobot/pusht")

print(dataset)
print("\nFeatures:")
for k, v in dataset.features.items():
    print(k, ":", v)

sample = dataset[0]

print("\nSample keys:")
for k in sample.keys():
    print(k)

print("\nTensor-ish shapes:")
for k, v in sample.items():
    if hasattr(v, "shape"):
        print(k, v.shape, v.dtype)
    else:
        print(k, type(v), v)
