import torch
'''
x = torch.tensor([[10, 20, 30],
                  [40, 50, 60]])
print("a single element ",x[1,0])
print("entire row (any)", x[0])
print("entire col (any)", x[:,0])
y = torch.arange(0,20).reshape(4,5)
print("y is ",y)




print(torch.__version__)
#this will show what version of torch we are working with
'''


'''
x = torch.tensor([1,2,3,4,5,6])
#print(x)
y = x.reshape(3,2)
#print(y)
y1 = y.t()
#print(y1)
y1 = y1.reshape(3,2) #Understand the difference between view and reshape
print(y1)
'''

#stacking
s1 = torch.tensor([21,22,23])
s2 = torch.tensor([44,45,46])
s3 = torch.stack(tensors=(s1,s2), dim=0)
print(s3)
s4= torch.stack(tensors=(s1,s2),dim=1)
print("s4 stacking along dimension one is", s4)

s11=torch.tensor([[1,2,3],[4,5,6]])
s12=torch.tensor([[11,12,13],[14,15,16]])
s13=torch.stack(tensors=(s11,s12),dim=0)
print(s13)
s14=torch.stack(tensors=(s11,s12),dim=1)
print(s14)

#squeeze and unsqueeze 
r1=torch.tensor([100,200,300])
print("r1:",r1)
print("r1 shape:",r1.shape)
r11 = r1.unsqueeze(0)
print("r11 is",r11.shape)
print(r11)


#the next thing

tensor1_cpu = torch.rand((2,3))
tensor2_cpu = torch.rand((2,3))
print(tensor1_cpu)
print(tensor2_cpu)
