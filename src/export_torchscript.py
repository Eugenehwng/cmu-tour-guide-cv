
import torch
from model import BuildingRecognizer

model = BuildingRecognizer()
model.eval()
example = torch.randn(1, 3, 224, 224)
traced = torch.jit.trace(model, example)
traced.save("building_recognizer.pt")
print("✅ TorchScript model saved to building_recognizer.pt")
