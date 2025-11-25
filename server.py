import os
import random
from flask import Flask, request, jsonify, render_template
from PIL import Image
import io

app = Flask(__name__)

# 假设的5个模型名称（实际使用时替换为真实模型路径或标识）
MODELS = [
    r"E:\BLIP-main\output\custom\blip_epoch_0.pth",
    r"E:\BLIP-main\output\custom\blip_epoch_1.pth",
    r"E:\BLIP-main\output\custom\blip_epoch_2.pth",
    r"E:\BLIP-main\output\custom\blip_epoch_3.pth",
    r"E:\BLIP-main\output\custom\blip_epoch_4.pth"
]

# 随机选择一个模型
selected_model = random.choice(MODELS)
print(f"已随机选择模型：{selected_model}")


class ModelPredictor:
    """模型预测器（模拟真实模型推理）"""
    def __init__(self, model_name):
        self.model_name = model_name
        # 实际场景中这里会加载真实模型权重

    def predict(self, image):
        """模拟模型预测过程"""
        # 不同模型返回不同风格的结果（模拟）
        if "detection" in self.model_name:
            result = "检测到2个目标：[猫(置信度0.92), 沙发(置信度0.88)]"
        elif "segmentation" in self.model_name:
            result = "分割结果：前景(猫)占比35%，背景占比65%"
        elif "classification" in self.model_name:
            result = "分类结果：宠物图片(置信度0.95)"
        elif "captioning" in self.model_name:
            result = "图片描述：一只灰色的猫坐在棕色沙发上"
        else:  # ocr模型
            result = "OCR识别：图片中的文字为'可爱的猫咪'"

        return {
            "model_used": self.model_name,
            "prediction": result,
            "confidence": round(random.uniform(0.85, 0.99), 2)
        }


# 初始化预测器
predictor = ModelPredictor(selected_model)


@app.route('/')
def index():
    """返回客户端页面"""
    return render_template('client.html', model_name=selected_model)


@app.route('/predict', methods=['POST'])
def predict():
    """处理图片上传并返回预测结果"""
    if 'image' not in request.files:
        return jsonify({"error": "未检测到图片文件"})

    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "请选择图片后上传"})

    try:
        # 读取并处理图片
        image = Image.open(io.BytesIO(file.read())).convert('RGB')
        # 模型预测
        result = predictor.predict(image)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"处理失败：{str(e)}"})


if __name__ == '__main__':
    # 确保templates目录存在（用于存放客户端html）
    if not os.path.exists('templates'):
        os.makedirs('templates')
    app.run(debug=True)