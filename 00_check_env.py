import sys
import torch
import torchvision
import cv2
from facenet_pytorch import MTCNN

print("=== Deepfake Video Detector: System Check ===")
print(f"Python Version     : {sys.version.split()[0]}")
print(f"PyTorch Version    : {torch.__version__}")
print(f"Torchvision Version: {torchvision.__version__}")
print(f"OpenCV Version     : {cv2.__version__}")

# Check Apple Silicon GPU (Metal Performance Shaders - MPS)
mps_ready = torch.backends.mps.is_available()
print(f"MPS GPU Ready      : {mps_ready}")

if mps_ready:
    device = torch.device("mps")
    test_tensor = torch.ones((1, 3), device=device)
    print(f"GPU Test Tensor    : {test_tensor} (Running on Apple M5 GPU!)")
else:
    print("GPU Test Tensor    : Falling back to CPU.")

# Quick check that MTCNN face detector initializes cleanly
mtcnn = MTCNN(image_size=224, device="cpu")
print("MTCNN Face Detector: Initialized successfully!")
print("==============================================")