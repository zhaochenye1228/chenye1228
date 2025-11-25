"""
Author: CP058 2435906209@qq.com
Date: 2025-10-27 14:44:51
LastEditors: CP058 2435906209@qq.com
LastEditTime: 2025-10-27 14:44:59
FilePath: data/loader.py
Description: 这是默认设置,可以在设置》工具》File Description中进行配置
"""
# data/loader.py
import torch
from torch.utils.data import DataLoader


def create_loader(datasets, samplers, batch_size, num_workers, is_trains, collate_fns):
    """
    创建数据加载器列表，支持训练/验证/测试集的不同配置

    参数:
        datasets: 数据集列表（如 [train_dataset, val_dataset, test_dataset]）
        samplers: 采样器列表（与数据集对应）
        batch_size: 批次大小列表（与数据集对应）
        num_workers: 工作进程数列表（与数据集对应）
        is_trains: 是否为训练集的标志列表（布尔值）
        collate_fns: 数据拼接函数列表（与数据集对应）
    返回:
        数据加载器列表
    """
    loaders = []
    for dataset, sampler, bs, nw, is_train, collate_fn in zip(
            datasets, samplers, batch_size, num_workers, is_trains, collate_fns
    ):
        if is_train:
            # 训练集配置：打乱数据，丢弃最后一个不完整批次
            shuffle = (sampler is None)  # 分布式训练时由 sampler 负责打乱，单进程时手动打乱
            drop_last = True
        else:
            # 验证/测试集配置：不打乱，保留所有数据
            shuffle = False
            drop_last = False

        # 创建 DataLoader
        loader = DataLoader(
            dataset=dataset,
            batch_size=bs,
            sampler=sampler,
            num_workers=nw,
            pin_memory=True,  # 加速数据从 CPU 到 GPU 的传输
            shuffle=shuffle,
            drop_last=drop_last,
            collate_fn=collate_fn
        )
        loaders.append(loader)
    return loaders
