import torch
# x= torch.tensor([1,2,3,4,5])
# y = torch.tensor([10,20,30,40,50])
# condition = x>3
# result = torch.where(condition,x,y)
# print(result)
# t = torch.arange(0,10,2)
# print(t)
# t2 = torch.arange(5,0,-1)
# print(t2)
# v1=torch.tensor([1,4,2])
# v2 =torch.tensor([2,3])
# result=torch.outer(v1,v2)
# print(result)
t1=torch.tensor([[1,2,3],[4,5,6]])
t2=torch.tensor([[7,8,9],[10,11,12]])
result = torch.cat((t1,t2),dim = 0)
print(result)
result2= 