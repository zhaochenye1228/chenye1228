def create_dataset(config):
    """
    创建训练/验证/测试数据集（仅使用CaptionDataset）
    Args:
        config: 配置字典（包含数据路径、图片尺寸等参数）
    Returns:
        train_dataset, val_dataset, test_dataset: 三个数据集实例
    """
    # 创建训练集
    train_dataset = CaptionDataset(config, split='train')
    # 创建验证集
    val_dataset = CaptionDataset(config, split='val')
    # 创建测试集
    test_dataset = CaptionDataset(config, split='test')

    return train_dataset, val_dataset, test_dataset


def create_sampler(datasets, shuffles, num_tasks, global_rank):
    """
    创建分布式采样器（单卡时返回None）
    Args:
        datasets: 数据集列表
        shuffles: 每个数据集是否打乱的布尔列表
        num_tasks: 总进程数（分布式）
        global_rank: 当前进程的rank
    Returns:
        samplers: 采样器列表
    """
    samplers = []
    for dataset, shuffle in zip(datasets, shuffles):
        if num_tasks > 1:  # 分布式环境
            sampler = DistributedSampler(
                dataset,
                num_replicas=num_tasks,
                rank=global_rank,
                shuffle=shuffle
            )
        else:  # 单卡环境
            sampler = None
        samplers.append(sampler)
    return samplers


def create_loader(datasets, samplers, batch_size, num_workers, is_trains, collate_fns=None):
    """
    创建数据加载器（封装数据集与采样器）
    Args:
        datasets: 数据集列表
        samplers: 采样器列表（与数据集一一对应）
        batch_size: 批次大小列表
        num_workers: 每个加载器的线程数
        is_trains: 是否为训练集的布尔列表（影响是否打乱）
        collate_fns: 数据拼接函数（默认为None）
    Returns:
        loaders: 数据加载器列表
    """
    # 确保collate_fns有默认值
    if collate_fns is None:
        collate_fns = [None] * len(datasets)

    loaders = []
    for dataset, sampler, bs, n_worker, is_train, collate_fn in zip(
            datasets, samplers, batch_size, num_workers, is_trains, collate_fns
    ):
        loader = DataLoader(
            dataset,
            batch_size=bs,
            sampler=sampler,
            num_workers=n_worker,
            pin_memory=True,
            collate_fn=collate_fn,
            shuffle=(sampler is None and is_train),  # 单卡且训练时打乱
            drop_last=is_train  # 训练集丢弃最后不完整批次，验证/测试集保留
        )
        loaders.append(loader)
    return loaders