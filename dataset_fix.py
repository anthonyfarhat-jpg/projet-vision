import torch

checkpoint = torch.load("best_model.pth")
print(checkpoint["fc2.weight"].shape if isinstance(checkpoint, dict) else "not dict")