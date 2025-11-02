"""
Utility functions for image preprocessing and processing.
"""
import torch
from torchvision import transforms
from PIL import Image
import os
import numpy as np

def preprocess_image(image_path: str, size: int = 224):
    """
    Basic image preprocessing for compatibility.
    Note: CLIP model handles preprocessing internally.
    
    Args:
        image_path: Path to image file
        size: Target size (not used, kept for compatibility)
        
    Returns:
        Preprocessed image tensor
    """
    img = Image.open(image_path).convert("RGB")
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),
    ])
    return tf(img).unsqueeze(0)

def mean_embedding(model, folder):
    """
    Compute mean embedding for all images in a folder.
    Legacy function for backward compatibility.
    """
    embs = []
    for f in os.listdir(folder):
        if f.endswith((".jpg", ".jpeg", ".png")):
            x = preprocess_image(os.path.join(folder, f))
            with torch.no_grad():
                emb = model(x).squeeze()
            embs.append(emb)
    
    if not embs:
        return None
    
    return torch.stack(embs).mean(0)
