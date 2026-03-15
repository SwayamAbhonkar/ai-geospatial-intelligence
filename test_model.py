import torch
from src.unet_model import UNet

model = UNet()

A = torch.randn(1,3,1024,1024)
B = torch.randn(1,3,1024,1024)

output = model(A,B)

print("Output shape:", output.shape)