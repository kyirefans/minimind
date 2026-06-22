import torch
import torch.nn as nn
# dropout_layer = nn.Dropout(p=0.5)
# t1 = torch.Tensor([1,2,3])
# t2 = dropout_layer(t1)
# print(t2)
# layer = nn.Linear(in_features=3,out_features=5,bias=True)
# t1 = torch.Tensor([1,2,3]) # shape(3,)
# t2 = torch.Tensor([[1,2,3]]) #shape(1,3)
# output2 = layer(t1) #shape(1.5)
# print(output2)
# t1 =torch.tensor([[1,2,3,4,5,6],[7,8,9,10,11,12]])
# k=t1.view(3,4)
# print(k)
# t1 = torch.Tensor([[1,2,3],[1,2,3]])
# t1=t1.transpose(0,1)
#交换第一和第二维度
# print(t1)
# x = torch.tensor([[1,2,3],[4,5,6],[7,8,9]])
# print(torch.triu(x))
# print(torch.triu(x,diagonal=2))
x=torch.arange(1,7,1)
y = torch.reshape(x,(2,-1))

