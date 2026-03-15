import streamlit as st
import cv2
import torch
import numpy as np
from src.unet_model import UNet

st.title("AI Geospatial Change Detection")

before_file = st.file_uploader("Upload Before Image")
after_file = st.file_uploader("Upload After Image")

if before_file and after_file:

    before = cv2.imdecode(np.frombuffer(before_file.read(), np.uint8), 1)
    after = cv2.imdecode(np.frombuffer(after_file.read(), np.uint8), 1)

    before = cv2.resize(before,(256,256))
    after = cv2.resize(after,(256,256))

    before_t = torch.tensor(before).permute(2,0,1).float()/255
    after_t = torch.tensor(after).permute(2,0,1).float()/255

    before_t = before_t.unsqueeze(0)
    after_t = after_t.unsqueeze(0)

    model = UNet()
    model.load_state_dict(torch.load("change_model.pth", map_location="cpu"))
    model.eval()

    with torch.no_grad():
        output = model(before_t, after_t)

    change_map = output.squeeze().numpy()

    # threshold prediction
    change_mask = (change_map > 0.6).astype(np.uint8)

    # create red overlay
    overlay = before.copy()
    overlay[change_mask == 1] = [255,0,0]

    st.subheader("Before Image")
    st.image(before)

    st.subheader("After Image")
    st.image(after)

    st.subheader("Detected Changes")
    st.image(overlay)