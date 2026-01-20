import torch
import math

x = torch.tensor(1.0, requires_grad=True)

f = torch.exp(-x**2 - 2*x - torch.sin(x))
f.backward()

print("df/dx (PyTorch):", x.grad.item())

# Analytical
analytical = f.item() * (-2*x.item() - 2 - math.cos(x.item()))
print("df/dx (Analytical):", analytical)
