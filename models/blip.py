import torch
import torch.nn as nn
import os
# 关键：从utils导入本地BERT加载函数，而非直接用transformers
from utils import load_local_tokenizer, get_local_bert_model
from models.vit import VisionTransformer  # 保持原ViT导入


class blip_decoder(nn.Module):
    def __init__(self, pretrained="", image_size=384, vit="base",
                 vit_grad_ckpt=True, vit_ckpt_layer=12, prompt="a picture of ",
                 max_length=30, vocab_size=30522):
        super().__init__()
        print(f"✅ 加载自定义blip_decoder类（含_manual_text_process）")

        # 1. 初始化本地分词器（修复：使用utils的load_local_tokenizer，不在线下载）
        self.tokenizer = load_local_tokenizer()  # 关键替换：本地分词器
        # 确保PAD token已存在（utils中已配置，此处二次确认）
        if self.tokenizer.pad_token is None:
            self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        # 缓存特殊token ID（从本地分词器获取）
        self.cls_id = self.tokenizer.cls_token_id
        self.sep_id = self.tokenizer.sep_token_id
        self.pad_id = self.tokenizer.pad_token_id

        # 2. 核心参数
        self.max_seq_len = max_length
        self.prompt = prompt.strip()
        self.vocab = self.tokenizer.get_vocab()  # 本地词表

        # 3. 视觉编码器（ViT，保持不变）
        self.visual_encoder = VisionTransformer(
            image_size=image_size,
            patch_size=16,
            embed_dim=768 if vit == "base" else 1024,
            depth=12 if vit == "base" else 24,
            num_heads=12 if vit == "base" else 16,
            mlp_ratio=4,
            qkv_bias=True,
            drop_rate=0.1,
            grad_ckpt=vit_grad_ckpt,
            ckpt_layer=vit_ckpt_layer
        )

        # 4. 文本解码器（修复：使用utils的本地BERT模型，不在线下载）
        self.text_decoder = get_local_bert_model()  # 关键替换：本地BERT模型
        # 适配新增token（若有）
        self.text_decoder.resize_token_embeddings(len(self.tokenizer))
        # 视觉特征→文本特征投影层（保持不变）
        self.vis_proj = nn.Linear(
            self.visual_encoder.embed_dim,
            self.text_decoder.config.hidden_size
        )
        # 语言建模头（使用本地分词器长度，避免不匹配）
        self.lm_head = nn.Linear(
            self.text_decoder.config.hidden_size,
            len(self.tokenizer)
        )

        # 5. 加载预训练权重（保持不变，若有）
        if pretrained and os.path.exists(pretrained):
            state_dict = torch.load(pretrained, map_location='cpu')
            self.load_state_dict(state_dict, strict=False)
            print(f"✅ 加载预训练权重: {pretrained}")

    # 在 forward 方法中，将文本解码器的输出处理修改为：
    # 示例：正确的损失计算逻辑
    def forward(self, image, caption):
        # 文本编码
        text_ids, text_atts = self.tokenizer(caption, return_tensors='pt', padding=True, truncation=True)
        text_ids = text_ids.to(image.device)
        text_atts = text_atts.to(image.device)

        # 模型前向
        outputs = self.text_decoder(input_ids=text_ids, attention_mask=text_atts, encoder_hidden_states=image_feats)
        logits = self.lm_head(outputs.hidden_states[-1])

        # 损失计算（忽略pad_id）
        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=self.pad_id)
        loss = loss_fct(logits.reshape(-1, logits.shape[-1]), text_ids[:, 1:].reshape(-1))
        return loss

    def _manual_text_process(self, texts, device):
        """手动文本处理（保持不变，使用本地分词器）"""
        input_ids_list = []
        attn_mask_list = []

        for text in texts:
            # 步骤1：文本清洗
            if not isinstance(text, str):
                text = str(text) if text is not None else "a picture"
            text = text.strip()
            if len(text) == 0:
                text = "a picture of an object"

            # 步骤2：分词 + 特殊token（使用本地分词器的tokenize功能）
            tokens = self.tokenizer.tokenize(text)
            tokens = [self.tokenizer.cls_token] + tokens + [self.tokenizer.sep_token]

            # 步骤3：转ID（处理未知token，使用本地词表）
            token_ids = [self.vocab[token] if token in self.vocab else self.pad_id for token in tokens]

            # 步骤4：截断
            if len(token_ids) > self.max_seq_len:
                token_ids = token_ids[:self.max_seq_len - 1] + [self.sep_id]

            # 步骤5：填充
            pad_length = self.max_seq_len - len(token_ids)
            if pad_length > 0:
                token_ids += [self.pad_id] * pad_length
                attn_mask = [1] * (self.max_seq_len - pad_length) + [0] * pad_length
            else:
                attn_mask = [1] * self.max_seq_len

            # 步骤6：类型检查
            clean_ids = [id_val if isinstance(id_val, int) and id_val >= 0 else self.pad_id for id_val in token_ids]
            clean_mask = [1 if m == 1 else 0 for m in attn_mask]

            input_ids_list.append(clean_ids)
            attn_mask_list.append(clean_mask)

        # 转换为Tensor
        input_ids = torch.tensor(input_ids_list, dtype=torch.long, device=device)
        attn_mask = torch.tensor(attn_mask_list, dtype=torch.long, device=device)
        return {'input_ids': input_ids, 'attention_mask': attn_mask}

    @torch.no_grad()
    def generate(self, image, num_beams=3, max_length=30, min_length=5, sample=False):
        """评估时生成图像描述（修复参数笔误+隐藏状态获取）"""
        # 提取图像特征
        image_feats = self.visual_encoder(image)
        image_feats = self.vis_proj(image_feats)

        # 初始化输入（带prompt）
        prompt_tokens = self.tokenizer.tokenize(self.prompt)
        prompt_ids = [self.cls_id] + [self.vocab[t] for t in prompt_tokens if t in self.vocab]
        prompt_ids = torch.tensor(prompt_ids, dtype=torch.long, device=image.device).unsqueeze(0)
        input_ids = torch.repeat_interleave(prompt_ids, image.shape[0], dim=0)  # 复制到批量大小

        # 生成循环（最多生成max_length个token）
        for _ in range(max_length - len(prompt_ids[0])):
            attn_mask = torch.ones_like(input_ids, device=image.device)
            # 解码器前向计算（修复参数笔误：output_hiddenen_states → output_hidden_states）
            outputs = self.text_decoder(
                input_ids=input_ids,
                attention_mask=attn_mask,
                encoder_hidden_states=image_feats,
                output_hidden_states=True  # 正确参数名，强制返回隐藏状态
            )

            # 确保隐藏状态非空（双重保险）
            if outputs.hidden_states is None:
                raise ValueError("文本解码器未返回隐藏状态，请检查utils.py中模型配置")

            # 取最后一层隐藏状态的最后一个token
            last_hidden_state = outputs.hidden_states[-1]  # 最后一层隐藏状态
            next_token_logits = self.lm_head(last_hidden_state[:, -1, :])  # 预测下一个token

            # 贪心解码（取概率最大的token）
            next_token_ids = torch.argmax(next_token_logits, dim=-1).unsqueeze(1)
            input_ids = torch.cat([input_ids, next_token_ids], dim=1)

            # 遇到SEP token停止生成
            if (next_token_ids == self.sep_id).all():
                break

        # 解码为文本（去除特殊token和prompt前缀）
        captions = self.tokenizer.batch_decode(input_ids, skip_special_tokens=True)
        return [cap.replace(self.prompt, "").strip() for cap in captions]


# 单样本测试（验证本地加载是否正常）
if __name__ == "__main__":
    # 初始化模型（不加载预训练权重，仅测试本地组件）
    model = blip_decoder(pretrained="", max_length=30)
    print("模型类名:", model.__class__.__name__)
    print("是否存在_manual_text_process:", hasattr(model, "_manual_text_process"))  # 必须输出True
    print("分词器类型:", type(model.tokenizer))  # 应输出 <class 'transformers.models.bert.tokenization_bert.BertTokenizer'>
    print("文本解码器类型:", type(model.text_decoder))  # 应输出 <class 'transformers.models.bert_generation.modeling_bert_generation.BertGenerationDecoder'>

    # 测试文本处理
    test_texts = ["a cat on sofa", "", None, "!!!special char!!!"]
    text_dict = model._manual_text_process(test_texts, device="cpu")
    print("测试成功！input_ids形状:", text_dict['input_ids'].shape)  # 输出 (4, 30)