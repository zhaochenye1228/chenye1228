import os
import json
import torch
import re
from PIL import Image
from torch.utils.data import Dataset


class CaptionDataset(Dataset):
    def __init__(self, image_root, ann_root, transform, is_train=True, max_caption_length=15):
        self.image_root = image_root
        self.transform = transform
        self.is_train = is_train
        self.max_caption_length = max_caption_length  # 限制文本最大单词数

        # 验证标注文件存在
        if not os.path.exists(ann_root):
            raise FileNotFoundError(f"标注文件不存在: {ann_root}")

        # 加载标注
        with open(ann_root, 'r', encoding='utf-8') as f:
            self.anns = json.load(f)

        # 验证标注格式
        if not isinstance(self.anns, list):
            raise ValueError("标注文件必须是列表格式")
        for ann in self.anns:
            if not isinstance(ann, dict) or 'image' not in ann or 'caption' not in ann:
                raise ValueError("标注项必须包含'image'和'caption'字段")

        # 过滤无效样本
        self.anns = [ann for ann in self.anns if self._is_valid(ann)]
        if len(self.anns) == 0:
            raise RuntimeError("无有效样本，请检查图像路径和标注")
        print(f"加载有效样本数: {len(self.anns)}")

    def _is_valid(self, ann):
        img_path = os.path.join(self.image_root, ann['image'])
        if not os.path.exists(img_path):
            print(f"跳过不存在的图像: {img_path}")
            return False
        if not self._clean_caption(ann['caption']):
            print(f"跳过空标注: {ann['image']}")
            return False
        return True

    def _clean_caption(self, caption):
        """清洗文本，确保编码正常"""
        # 移除中文和特殊符号
        caption = re.sub(r'[\u4e00-\u9fa5]', '', caption)  # 移除所有中文
        caption = re.sub(r'[^\w\s,.!?]', '', caption)  # 保留基本符号
        caption = caption.strip()

        # 限制单词数量
        words = caption.split()
        if len(words) > self.max_caption_length:
            caption = ' '.join(words[:self.max_caption_length])

        # 兜底文本（确保不为空）
        return caption if caption else "a photo of an object"

    def __len__(self):
        return len(self.anns)

    def __getitem__(self, index):
        ann = self.anns[index]
        img_path = os.path.join(self.image_root, ann['image'])

        # 加载图像
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            raise RuntimeError(f"无法加载图像 {img_path}: {e}")

        # 图像预处理
        image = self.transform(image)
        if torch.isnan(image).any():
            raise ValueError(f"图像预处理后含NaN: {img_path}")

        if self.is_train:
            caption = self._clean_caption(ann['caption'])
            # 强制验证文本格式
            assert isinstance(caption, str), f"标注必须是字符串，实际是 {type(caption)}"
            assert len(caption) > 0, "清洗后文本为空"
            return image, caption
        return image