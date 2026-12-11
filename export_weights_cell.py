# Paste this as the LAST cell of the Food-101 GoogLeNet notebook and run it.
# It writes a plain state_dict that app.py loads without any conversion.

import os
import torch

model.eval()
OUT = "/kaggle/working/googlenet_food101_best.pth"
torch.save(model.state_dict(), OUT)

state = model.state_dict()
print(f"saved {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")
print(f"tensors: {len(state)}")
print(f"head: {model.fc}")
print(f"fc.weight shape: {tuple(state['fc.weight'].shape)}   (expect (101, 1024))")

back = torch.load(OUT, map_location="cpu", weights_only=True)
print(f"reloads: {tuple(back['fc.weight'].shape)}")
print("Download it from the notebook's Output tab and put it in models/ as-is.")
print("Do not zip it, and never unzip a .pth.")
