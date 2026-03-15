import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset_loader import ChangeDetectionDataset
from src.unet_model import UNet

# load dataset
dataset = ChangeDetectionDataset("data/raw/train")

# dataloader
loader = DataLoader(dataset, batch_size=4, shuffle=True)

# create model
model = UNet()

# loss function
criterion = nn.BCELoss()

# optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

# number of epochs
epochs = 20

print("Starting training...\n")

for epoch in range(epochs):

    total_loss = 0

    for A, B, label in loader:

        pred = model(A, B)

        loss = criterion(pred, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs}  Loss: {total_loss}")

# save trained model
torch.save(model.state_dict(), "change_model.pth")

print("\nTraining finished")
print("Model saved as change_model.pth")