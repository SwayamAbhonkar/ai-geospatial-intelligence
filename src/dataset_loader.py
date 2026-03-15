import os
import cv2
import torch
from torch.utils.data import Dataset


class ChangeDetectionDataset(Dataset):

    def __init__(self, root_dir):
        self.A_dir = os.path.join(root_dir, "A")
        self.B_dir = os.path.join(root_dir, "B")
        self.label_dir = os.path.join(root_dir, "label")

        self.images = sorted(os.listdir(self.A_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        img_name = self.images[idx]

        A_path = os.path.join(self.A_dir, img_name)
        B_path = os.path.join(self.B_dir, img_name)
        label_path = os.path.join(self.label_dir, img_name)

        # read images
        A = cv2.imread(A_path)
        B = cv2.imread(B_path)
        label = cv2.imread(label_path, 0)

        # resize for faster training
        A = cv2.resize(A, (256, 256))
        B = cv2.resize(B, (256, 256))
        label = cv2.resize(label, (256, 256))

        # convert to tensors
        A = torch.tensor(A).permute(2, 0, 1).float() / 255
        B = torch.tensor(B).permute(2, 0, 1).float() / 255
        label = torch.tensor(label).unsqueeze(0).float() / 255

        return A, B, label