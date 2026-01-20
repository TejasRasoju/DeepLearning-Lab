import torch

w = torch.tensor(2.0, requires_grad=True)
x = torch.tensor(3.0)
b = torch.tensor(-1.0)

u = w * x
v = u + b
a = torch.sigmoid(v)

a.backward()

print("da/dw (PyTorch):", w.grad.item())

# Analytical
sig = torch.sigmoid(v)
analytical = sig * (1 - sig) * x
print("da/dw (Analytical):", analytical.item())
