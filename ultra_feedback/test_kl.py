import torch
import torch.nn.functional as F

# 假设数据
# batch_size = 4
# feature_dim = 10
# input_tensor = torch.softmax(torch.randn(4, 10), dim=-1)
# target_tensor = torch.softmax(torch.randn(4, 10), dim=-1)

# # 计算KL散度
# kl_mean = F.kl_div(torch.log(input_tensor + 1e-8), target_tensor, reduction='mean')
# kl_batchmean = F.kl_div(torch.log(input_tensor + 1e-8), target_tensor, reduction='batchmean')
# softmax_loss = F.cross_entropy(input_tensor, target_tensor)

# print(kl_mean.size())
# print(kl_batchmean.size())
# print(softmax_loss.size())
# print(f"mean: 除以总元素数 {4*10} = {kl_mean}")
# print(f"batchmean: 除以batch size {4} = {kl_batchmean}")
# print(f"比值: {kl_batchmean / kl_mean} ≈ {feature_dim}")


input = torch.randn(3, 5, requires_grad=True)
target = torch.randn(3, 5).softmax(dim=1)
print(input.size())
print(target.size())
loss = F.cross_entropy(input, target)
print(loss)