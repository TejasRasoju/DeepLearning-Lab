import torch
import numpy as np


# Q1: Reshaping, Viewing, Stacking, Squeezing, Unsqueezing of Tensors

print("Q1: Reshaping, Viewing, Stacking, Squeezing, Unsqueezing")
a = torch.arange(12)  # tensor from 0 to 11
print("Original tensor a:", a)

# Reshape
a_reshaped = a.view(3, 4)
print("Reshaped (3x4):\n", a_reshaped)

# Stack
b = torch.arange(12, 24).view(3,4)
stacked = torch.stack((a_reshaped, b), dim=0)
print("Stacked along new dim 0:\n", stacked)

# Squeeze and Unsqueeze
c = torch.zeros(1, 3, 1, 4)
print("Original tensor c shape:", c.shape)
c_squeezed = c.squeeze()
print("Squeezed shape:", c_squeezed.shape)
c_unsqueezed = c_squeezed.unsqueeze(0)
print("Unsqueezed shape:", c_unsqueezed.shape)
print("\n")


# Q2: Use of torch.permute()

print("Q2: torch.permute()")
x = torch.randn(2, 3, 4)
print("Original shape:", x.shape)
x_permuted = x.permute(2, 0, 1)  # reorder dimensions
print("Permuted shape:", x_permuted.shape)
print("\n")


# Q3: Indexing in Tensors

print("Q3: Tensor Indexing")
tensor = torch.arange(12).view(3,4)
print("Original tensor:\n", tensor)
print("First row:", tensor[0])
print("Last column:", tensor[:, -1])
print("Element at (2,3):", tensor[2,3])
print("\n")


# Q4: Numpy arrays <-> Tensors

print("Q4: Numpy arrays to Tensors and back")
np_array = np.array([[1,2,3],[4,5,6]])
tensor_from_np = torch.from_numpy(np_array)
print("Tensor from numpy:\n", tensor_from_np)
back_to_np = tensor_from_np.numpy()
print("Back to numpy:\n", back_to_np)
print("\n")


# Q5: Create a random tensor with shape (7,7)

print("Q5: Random tensor (7x7)")
rand_tensor = torch.rand(7,7)
print(rand_tensor)
print("\n")


# Q6: Matrix multiplication with another tensor (1,7)

print("Q6: Matrix multiplication")
tensor_a = torch.rand(7,7)
tensor_b = torch.rand(1,7)
# transpose tensor_b to (7,1) for multiplication
result = torch.matmul(tensor_a, tensor_b.T)
print("Result shape:", result.shape)
print(result)
print("\n")


# Q7: Send two tensors to GPU

print("Q7: Tensors to GPU")
if torch.cuda.is_available():
    tensor1 = torch.rand(2,3).cuda()
    tensor2 = torch.rand(2,3).cuda()
    print("Tensor1 device:", tensor1.device)
    print("Tensor2 device:", tensor2.device)
else:
    print("GPU not available, skipping Q7")
print("\n")


# Q8: Matrix multiplication on tensors from Q7

print("Q8: Matrix multiplication on GPU tensors")
if torch.cuda.is_available():
    # To multiply, tensor1 (2,3) and tensor2 (2,3) -> need tensor2.T (3,2)
    result_gpu = torch.matmul(tensor1, tensor2.T)
    print("Result shape:", result_gpu.shape)
    print(result_gpu)
else:
    print("GPU not available, skipping Q8")
print("\n")


# Q9: Maximum and minimum values of the output of Q8

print("Q9: Max and Min values")
if torch.cuda.is_available():
    print("Max value:", result_gpu.max().item())
    print("Min value:", result_gpu.min().item())
else:
    print("GPU not available, skipping Q9")
print("\n")


# Q10: Maximum and minimum index values

print("Q10: Max and Min indices")
if torch.cuda.is_available():
    print("Max index:", torch.argmax(result_gpu).item())
    print("Min index:", torch.argmin(result_gpu).item())
else:
    print("GPU not available, skipping Q10")
print("\n")


# Q11: Random tensor (1,1,1,10) -> squeeze

print("Q11: Squeeze tensor")
torch.manual_seed(7)
tensor_orig = torch.rand(1,1,1,10)
tensor_squeezed = tensor_orig.squeeze()
print("Original tensor:\n", tensor_orig)
print("Original shape:", tensor_orig.shape)
print("Squeezed tensor:\n", tensor_squeezed)
print("Squeezed shape:", tensor_squeezed.shape)
