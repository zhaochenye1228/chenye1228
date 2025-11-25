"""
Author: CP058 2435906209@qq.com
Date: 2025-10-27 14:44:01
LastEditors: CP058 2435906209@qq.com
LastEditTime: 2025-10-27 14:44:14
FilePath: data/samplers.py
Description: 这是默认设置,可以在设置》工具》File Description中进行配置
"""
# data/samplers.py
import torch
from torch.utils.data.sampler import Sampler
import torch.distributed as dist
import math


class DistributedSampler(Sampler):
    """分布式训练时的采样器，确保每个进程处理不同的数据分片"""

    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("分布式训练需要 torch.distributed 支持")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("分布式训练需要 torch.distributed 支持")
            rank = dist.get_rank()
        self.dataset = dataset
        self.num_replicas = num_replicas  # 总进程数
        self.rank = rank  # 当前进程编号
        self.epoch = 0  # 用于打乱数据的 epoch 标记
        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))  # 每个进程处理的样本数
        self.total_size = self.num_samples * self.num_replicas  # 总样本数（补齐后）
        self.shuffle = shuffle  # 是否打乱数据

    def __iter__(self):
        if self.shuffle:
            # 打乱索引（不同 epoch 打乱方式不同）
            g = torch.Generator()
            g.manual_seed(self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))

        # 补齐数据到 total_size（确保能被均匀分配）
        indices += indices[:(self.total_size - len(indices))]
        assert len(indices) == self.total_size

        # 每个进程取自己的分片（如 rank=0 取 0,3,6...；rank=1 取 1,4,7...）
        indices = indices[self.rank:self.total_size:self.num_replicas]
        assert len(indices) == self.num_samples

        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        """更新 epoch 用于打乱数据"""
        self.epoch = epoch


def create_sampler(datasets, shuffles, num_tasks, global_rank):
    """创建采样器列表（支持单进程/多进程）"""
    samplers = []
    for dataset, shuffle in zip(datasets, shuffles):
        if num_tasks > 1:  # 分布式训练（多进程）
            sampler = DistributedSampler(
                dataset,
                num_replicas=num_tasks,
                rank=global_rank,
                shuffle=shuffle
            )
        else:  # 单进程训练
            sampler = None  # 单进程用默认采样器
        samplers.append(sampler)
    return samplers
