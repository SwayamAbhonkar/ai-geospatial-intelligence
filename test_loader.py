from src.dataset_loader import ChangeDetectionDataset

dataset = ChangeDetectionDataset("data/raw/train")

print("Total images:", len(dataset))

A, B, label = dataset[0]

print("Before image shape:", A.shape)
print("After image shape:", B.shape)
print("Label shape:", label.shape)