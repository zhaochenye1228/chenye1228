import os
import json
from PIL import Image
import torch
from torch.utils.data import Dataset
from data.utils import image_transform, text_transform  # 保持导入不变


class CustomTrainDataset(Dataset):
    def __init__(self, config, split='train'):
        self.config = config  # 保存config到实例变量
        self.image_root = config[f'{split}_image_root']
        self.ann_root = config[f'{split}_ann_root']

        # 加载标注文件
        with open(self.ann_root, 'r', encoding='utf-8') as f:
            self.anns = json.load(f)

        # 预处理标注（仅保留image_path和caption）
        self.data = []
        for ann in self.anns:
            image_path = os.path.join(self.image_root, ann['image_path'])
            caption = ann['caption']
            self.data.append((image_path, caption))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path, caption = self.data[idx]

        # 加载图片（容错处理）
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"警告：加载图片失败 {image_path}，使用空白图替代")
            image = Image.new('RGB', (self.config['image_size'], self.config['image_size']), 'white')

        # 图片预处理（不变）
        image = image_transform(image, self.config['image_size'])

        # 文本预处理（关键：从self.config读取max_length，传递给text_transform）
        caption = text_transform(
            caption,
            max_length=self.config.get('max_length', 30)  # 从配置获取最大长度
        )

        return image, caption


# CustomValDataset和CustomTestDataset逻辑不变（无需调用text_transform）
class CustomValDataset(Dataset):
    def __init__(self, config, split='val'):
        self.config = config
        self.image_root = config[f'{split}_image_root']
        self.ann_root = config[f'{split}_ann_root']

        with open(self.ann_root, 'r', encoding='utf-8') as f:
            self.anns = json.load(f)

        self.data = [os.path.join(self.image_root, ann['image_path']) for ann in self.anns]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path = self.data[idx]
        try:
            image = Image.open(image_path).convert('RGB')
        except:
            image = Image.new('RGB', (self.config['image_size'], self.config['image_size']), 'white')
        image = image_transform(image, self.config['image_size'])
        return image


class CustomTestDataset(CustomValDataset):
    def __init__(self, config, split='test'):
        super().__init__(config, split)