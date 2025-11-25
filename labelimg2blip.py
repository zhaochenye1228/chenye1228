import json
import os
from typing import List, Dict


def process_single_labelimg(labelimg_json_path: str, image_root_dir: str) -> List[Dict]:
    """处理单文件（支持列表/字典格式），适配 'image' 字段存储图片名"""
    with open(labelimg_json_path, 'r', encoding='utf-8') as f:
        labelimg_data = json.load(f)

    # 兼容列表格式（多条标注）和字典格式（单条标注）
    if isinstance(labelimg_data, list):
        img_datas = labelimg_data  # 列表格式：每个元素对应一张图
    else:
        img_datas = [labelimg_data]  # 字典格式：包装为列表统一处理

    blip_items = []
    for data in img_datas:
        # 从 'image' 字段提取图片文件名
        image_filename = data.get("image")
        if not image_filename:
            print(f"警告：文件 {labelimg_json_path} 中某条数据缺少 'image' 字段，已跳过")
            continue

        # 拼接图片完整路径（图片在 image_root_dir 根目录下）
        image_full_path = os.path.abspath(os.path.join(image_root_dir, image_filename))

        if not os.path.exists(image_full_path):
            print(f"警告：图片 {image_full_path} 不存在，已跳过")
            continue

        # 从 'annotations' 中的 'label' 字段提取物体标签
        objects = [anno["label"] for anno in data.get("annotations", [])]

        # 生成包含状态的描述文本（使用更新后的 status_map）
        if not objects:
            caption = "图片中未检测到物体"
        else:
            object_descriptions = []
            # 使用你提供的最新 status_map 字典
            status_map = {
                "on": "打开的",
                "fresh": "新鲜的",
                "rooling": "滚动的",
                "eating": "正在吃的",
                "on the wall": "在墙上的",
                "using": "正在使用的",
                "on the table": "在桌子上的",
                "resting": "正在休息的",
                "on the chair": "在椅子上的",
                "on the ground": "在地面上的"
            }
            for obj in objects:
                if "_" in obj:
                    category, status = obj.split("_", 1)
                    status_cn = status_map.get(status, status)  # 无匹配时保留原状态
                    object_descriptions.append(f"{category}（{status_cn}）")
                else:
                    object_descriptions.append(f"{obj}（无状态描述）")
            caption = f"图片中有：{('、').join(object_descriptions)}"

        blip_items.append({
            "image": image_full_path,
            "caption": caption
        })

    return blip_items


def batch_labelimg_to_blip(labelimg_json_root: str,
                           image_root_dir: str,
                           output_blip_dir: str) -> None:
    """批量处理根目录下的所有 JSON，生成 Blip 训练格式"""
    os.makedirs(output_blip_dir, exist_ok=True)
    blip_data: List[Dict] = []

    # 只处理根目录下的 JSON 文件
    for filename in os.listdir(labelimg_json_root):
        if filename.endswith(".json"):
            json_path = os.path.join(labelimg_json_root, filename)
            print(f"正在处理：{json_path}")

            file_items = process_single_labelimg(json_path, image_root_dir)
            blip_data.extend(file_items)

    # 保存结果
    output_json_path = os.path.join(output_blip_dir, "blip_train_all.json")
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(blip_data, f, ensure_ascii=False, indent=2)

    print(f"批量转换完成！共处理 {len(blip_data)} 条数据，结果保存至：{output_json_path}")


# 示例调用（匹配你的文件结构）
if __name__ == "__main__":
    LABELIMG_JSON_ROOT = r"E:\BLIP-main\json_files"  # JSON 直接存放在此目录
    IMAGE_ROOT = r"E:\BLIP-main\coco_images"         # 图片直接存放在此目录
    OUTPUT_BLIP_DIR = r"E:\BLIP-main\Blip_json"      # 输出文件夹

    batch_labelimg_to_blip(LABELIMG_JSON_ROOT, IMAGE_ROOT, OUTPUT_BLIP_DIR)