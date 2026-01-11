"""训练拼音→汉字的 Seq2Seq 模型（本地单卡版）

模型：Langboat/mengzi-t5-base（作为基础模型进行微调）
数据：data/lexicon/raw/sources/phrase_pinyin.txt（格式：汉字: 拼音1 拼音2 ...）

快速使用：
    python -m pinhan.ime_next.train_p2c --epochs 1 --max-samples 10000
"""

import argparse
import os
import random
from typing import List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    AdamW,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm


class PinyinDataset(Dataset):
    """拼音-汉字数据集（将拼音编码为输入，将汉字编码为标签）。"""
    
    def __init__(self, data: List[Tuple[str, str]], tokenizer: T5Tokenizer, max_len: int = 64):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        pinyin, chinese = self.data[idx]
        
        # Encode input (pinyin)
        source = self.tokenizer(
            pinyin,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Encode target (chinese)
        target = self.tokenizer(
            chinese,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # 将 pad token 设为 -100，让模型忽略
        labels = target['input_ids'].squeeze().clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            'input_ids': source['input_ids'].squeeze(),
            'attention_mask': source['attention_mask'].squeeze(),
            'labels': labels,
        }


def load_phrase_pinyin(path: str) -> List[Tuple[str, str]]:
    """加载 phrase_pinyin.txt 数据（去掉声调）。
    格式示例："你好: nǐ hǎo"
    返回：(去调拼音, 汉字) 列表。
    """
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            # 分割 "汉字: 拼音"
            if ':' not in line:
                continue
            parts = line.split(':', 1)
            if len(parts) != 2:
                continue
            
            chinese = parts[0].strip()
            pinyin = parts[1].strip()
            
            # 去除声调
            pinyin = remove_tone(pinyin)
            
            # 过滤太长的和包含非中文字符的
            if 1 <= len(chinese) <= 20 and len(pinyin) <= 60 and all('\u4e00' <= c <= '\u9fff' for c in chinese):
                data.append((pinyin, chinese))
    return data


def remove_tone(pinyin_str: str) -> str:
    """去除拼音声调（ü→v）。"""
    tone_map = {
        'ā': 'a', 'á': 'a', 'ǎ': 'a', 'à': 'a',
        'ē': 'e', 'é': 'e', 'ě': 'e', 'è': 'e',
        'ī': 'i', 'í': 'i', 'ǐ': 'i', 'ì': 'i',
        'ō': 'o', 'ó': 'o', 'ǒ': 'o', 'ò': 'o',
        'ū': 'u', 'ú': 'u', 'ǔ': 'u', 'ù': 'u',
        'ǖ': 'v', 'ǘ': 'v', 'ǚ': 'v', 'ǜ': 'v', 'ü': 'v',
        'ń': 'n', 'ň': 'n', 'ǹ': 'n',
    }
    result = []
    for ch in pinyin_str:
        result.append(tone_map.get(ch, ch))
    return ''.join(result)


def _resolve_data_path(explicit: str | None) -> str:
    """解析数据路径：优先使用显式提供的路径，否则在项目内按优先级查找。
    优先 data/phrase_pinyin.txt，兼容旧路径 data/lexicon/raw/sources/phrase_pinyin.txt。
    """
    if explicit and os.path.exists(explicit):
        return explicit
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    candidates = [
        os.path.join(base_dir, "data", "phrase_pinyin.txt"),
        os.path.join(base_dir, "data", "lexicon", "raw", "sources", "phrase_pinyin.txt"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("未找到训练数据：请放置到 data/phrase_pinyin.txt 或通过 --data-path 指定")


def train(
    model_name: str = "Langboat/mengzi-t5-base",
    data_path: str = None,
    output_dir: str = None,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 5e-5,
    max_samples: int = None,
    save_steps: int = 1000,  # 每1000步保存一次
):
    """训练模型"""
    
    # 默认路径
    data_path = _resolve_data_path(data_path)
    
    if output_dir is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        output_dir = os.path.join(base_dir, "models", "p2c-t5")
    
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 加载数据
    print(f"加载数据: {data_path}")
    all_data = load_phrase_pinyin(data_path)
    print(f"总数据量: {len(all_data)}")
    
    if max_samples and len(all_data) > max_samples:
        random.shuffle(all_data)
        all_data = all_data[:max_samples]
        print(f"采样后: {len(all_data)}")
    
    # 划分训练/验证集
    random.shuffle(all_data)
    split = int(len(all_data) * 0.95)
    train_data = all_data[:split]
    val_data = all_data[split:]
    print(f"训练集: {len(train_data)}, 验证集: {len(val_data)}")
    
    # 加载模型和 tokenizer
    print(f"加载模型: {model_name}")
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    model.to(device)
    
    # 创建数据集
    train_dataset = PinyinDataset(train_data, tokenizer)
    val_dataset = PinyinDataset(val_data, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # 优化器
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps
    )
    
    # 训练
    print(f"\n开始训练 ({epochs} epochs)...")
    best_val_loss = float('inf')
    global_step = 0
    
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for batch_idx, batch in enumerate(pbar):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            train_loss += loss.item()
            
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            
            global_step += 1
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            # 定期保存
            if global_step % save_steps == 0:
                model.save_pretrained(output_dir)
                tokenizer.save_pretrained(output_dir)
                print(f"  ✓ Step {global_step}: 保存检查点")
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validate
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                val_loss += outputs.loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch+1}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}")
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            print(f"  ✓ 保存最佳模型到 {output_dir}")
    
    print(f"\n训练完成！模型保存在: {output_dir}")
    
    # 测试
    print("\n=== 测试 ===")
    test_inputs = ["ni hao", "wo ai ni", "jin tian tian qi hen hao", "zhong guo ren"]
    model.eval()
    for pinyin in test_inputs:
        inputs = tokenizer(pinyin, return_tensors="pt").to(device)
        outputs = model.generate(**inputs, max_length=32)
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"  {pinyin} -> {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练 P2C 模型")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-samples", type=int, default=None, help="限制样本数（调试用）")
    args = parser.parse_args()
    
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_samples=args.max_samples,
    )
