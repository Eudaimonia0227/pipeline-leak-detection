import torch
import torch.nn.functional as F


def cont_loss(feature1, feature2, temperature, pooling_type):
    batch_size, channels, seq_len = feature1.shape
    device = feature1.device

    if pooling_type == "mean":
        # 平均池化：对序列长度取平均 → (32, 160, 384) → (32, 160)
        feat1 = torch.mean(feature1, dim=2)  # 时序平均，适合捕捉整体趋势
        feat2 = torch.mean(feature2, dim=2)
    elif pooling_type == "max":
        # 最大池化：取序列中的最大值 → 适合捕捉关键峰值（如管道压力的突变点）
        feat1 = torch.max(feature1, dim=2)[0]
        feat2 = torch.max(feature2, dim=2)[0]

    feat1 = F.normalize(feat1, dim=1)  # (32, 160) → 沿通道维度归一化
    feat2 = F.normalize(feat2, dim=1)  # (32, 160)
    all_feats = torch.cat([feat1, feat2], dim=0)

    pos_mask = torch.zeros((2*batch_size, 2*batch_size), device=device, dtype=torch.bool)
    for i in range(batch_size):
        pos_mask[i, i + batch_size] = True  # feat1[i] → feat2[i]
        pos_mask[i + batch_size, i] = True  # feat2[i] → feat1[i]

    sim_matrix = torch.matmul(all_feats, all_feats.T) / temperature
    pos_sim = sim_matrix[pos_mask].view(2*batch_size, 1)  # (64, 1)
    
    self_mask = torch.eye(2*batch_size, device=device, dtype=torch.bool)
    sim_matrix = sim_matrix.masked_fill(self_mask, -float('inf'))  # 自身相似度设为负无穷
    denom = torch.logsumexp(sim_matrix, dim=1, keepdim=True)  # (64, 1)

    loss = - (pos_sim - denom).mean()
    return loss