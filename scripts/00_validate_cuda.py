import torch

print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))

x = torch.rand(2048, 2048, device="cuda")
y = x @ x
torch.cuda.synchronize()

print("Execution device:", y.device)
print("Matrix shape:", y.shape)
