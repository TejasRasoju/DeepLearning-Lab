import torch

w = torch.tensor(2.0, requires_grad=True)
x = torch.tensor(3.0)
b = torch.tensor(-1.0)

u = w * x
v = u + b
a = torch.relu(v)

a.backward()

print("da/dw (PyTorch):", w.grad.item())

# Analytical
if v.item() > 0:
    print("da/dw (Analytical):", x.item())
else:
    print("da/dw (Analytical): 0")
