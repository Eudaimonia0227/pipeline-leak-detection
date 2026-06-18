import torch
import torch.nn.functional as F
import random


def generate_block_mask(batch_size, channels, seq_len, num_blocks=3, min_block_len=10, max_block_len=30, device=None):
    mask = torch.zeros(batch_size, channels, seq_len, dtype=torch.float32, device=device)
    
    for b in range(batch_size):
        remaining_length = seq_len
        current_pos = 0
        
        for _ in range(num_blocks):
            if remaining_length <= 0:
                break
                
            # 随机决定当前块的长度
            block_len = random.randint(min_block_len, max_block_len)
            block_len = min(block_len, remaining_length) # 确保不超过剩余长度
            
            # 随机决定当前块的起始位置（在剩余空间内）
            start_idx = current_pos + random.randint(0, remaining_length - block_len)
            
            # 在掩码上标记出这个块
            mask[b, :, start_idx:start_idx + block_len] = 1.0
            
            # 更新剩余长度和当前位置
            remaining_length -= block_len
            current_pos = start_idx + block_len

    return mask

def rebuild_loss(rebuild, target, mask):
    loss = F.mse_loss(rebuild * mask, target * mask, reduction='sum')
    
    # 计算掩码中非零元素的数量
    num_masked_elements = torch.sum(mask)
    
    # 避免除以零
    if num_masked_elements > 0:
        loss = loss / num_masked_elements
    
    return loss