import torch
import sionna
import numpy as np

print("Project         : SixHaven")
print(f"PyTorch version : {torch.__version__}")
print(f"CUDA available  : {torch.cuda.is_available()} (expected False on CPU-only build)")
print(f"Device selected : {'cuda' if torch.cuda.is_available() else 'cpu'}")
print(f"Sionna version  : {sionna.__version__}")
print(f"NumPy version   : {np.__version__}")

# Quick sanity check: allocate a small tensor on CPU
x = torch.randn(4, 4)
print(f"Tensor check OK : shape={tuple(x.shape)}, device={x.device}")
