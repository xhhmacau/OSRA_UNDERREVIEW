import torch
import copy
from collections import OrderedDict

class ParameterBuffer:
    """
    参数Buffer类，用于存储模型参数快照和对应的稳定时间步长
    
    功能：
    1. 存储参数快照（参数具体值）
    2. 存储对应的稳定时间步长（没有因为loss超过阈值原因更新的时间步长）
    3. 当buffer满时，移除稳定时间步长最短的条目
    """
    
    def __init__(self, max_size=5, device='cuda'):
        """
        初始化参数buffer
        
        Args:
            max_size (int): buffer的最大容量，默认为5
            device (str): 设备类型，默认为'cuda'
        """
        self.max_size = max_size
        self.device = device
        self.buffer = []  # 存储(参数快照, 稳定时间步长)的列表
        
    def add_snapshot(self, model, stable_steps):
        """
        添加参数快照到buffer
        
        Args:
            model: 当前模型
            stable_steps (int): 稳定时间步长（没有因为loss超过阈值原因更新的时间步长）
        """
        # 深拷贝当前模型参数
        param_snapshot = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                param_snapshot[name] = param.data.clone().detach()
        
        # 如果buffer已满，移除稳定时间步长最短的条目
        if len(self.buffer) >= self.max_size:
            # 找到稳定时间步长最短的条目
            min_stable_steps = float('inf')
            min_index = 0
            for i, (_, steps) in enumerate(self.buffer):
                if steps < min_stable_steps:
                    min_stable_steps = steps
                    min_index = i
                elif steps == min_stable_steps:
                    # 如果时间步相同，保留最新的（索引更大的）
                    min_index = i
            
            # 移除该条目
            self.buffer.pop(min_index)
        
        # 添加新的参数快照
        self.buffer.append((param_snapshot, stable_steps))
        
    def get_snapshots(self):
        """
        获取所有参数快照
        
        Returns:
            list: 包含(参数快照, 稳定时间步长)的列表
        """
        return self.buffer
    
    def is_empty(self):
        """
        检查buffer是否为空
        
        Returns:
            bool: True如果buffer为空，否则False
        """
        return len(self.buffer) == 0
    
    def size(self):
        """
        获取buffer当前大小
        
        Returns:
            int: buffer当前的大小
        """
        return len(self.buffer)
    
    def clear(self):
        """
        清空buffer
        """
        self.buffer.clear()
