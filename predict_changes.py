import cv2
import torch
import matplotlib.pyplot as plt

from src.unet_model import UNet

# load model
model = UNet()
model.eval()

# load images
before = cv2.imread("data/raw/train/A/train_1.png")
after = cv2.imread("data/raw/train/B/train_1.png")

# resize
before = cv2.resize(before,(256,256))
after = cv2.resize(after,(256,256))

# convert to tensor
before = torch.tensor(before).permute(2,0,1).float()/255
after = torch.tensor(after).permute(2,0,1).float()/255

before = before.unsqueeze(0)
after = after.unsqueeze(0)

# prediction
with torch.no_grad():
    output = model(before, after)

change_map = output.squeeze().numpy()

# show results
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.title("Before")
plt.imshow(before.squeeze().permute(1,2,0))
plt.axis("off")

plt.subplot(1,3,2)
plt.title("After")
plt.imshow(after.squeeze().permute(1,2,0))
plt.axis("off")

plt.subplot(1,3,3)
plt.title("Predicted Change Map")
plt.imshow(change_map, cmap="gray")
plt.axis("off")

plt.show()