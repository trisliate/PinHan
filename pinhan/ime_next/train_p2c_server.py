"""服务器版训练脚本（A100/V100 等，支持多卡分布式）

功能：
- 分布式训练（torchrun，DDP）
- 自动混合精度（AMP，GradScaler）
- 定期保存 checkpoint，避免中断损失

本地快速测试：
    python pinhan/ime_next/train_p2c_server.py --epochs 1 --batch-size 16 --max-samples 5000

服务器 8×A100 训练：
    torchrun --nproc_per_node=8 pinhan/ime_next/train_p2c_server.py --epochs 3 --batch-size 256
"""

import argparse
import os
import random
from pathlib import Path
from typing import List, Tuple

import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    AdamW,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm


class PinyinDataset(Dataset):
    """拼音-汉字数据集（与本地版一致）。"""
    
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
        
        # 将 pad token 设为 -100
        labels = target['input_ids'].squeeze().clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            'input_ids': source['input_ids'].squeeze(),
            'attention_mask': source['attention_mask'].squeeze(),
            'labels': labels,
        }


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


def load_phrase_pinyin(path: str) -> List[Tuple[str, str]]:
    """加载 phrase_pinyin.txt 数据"""
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            if ':' not in line:
                continue
            parts = line.split(':', 1)
            if len(parts) != 2:
                continue
            
            chinese = parts[0].strip()
            pinyin = parts[1].strip()
            pinyin = remove_tone(pinyin)
            
            if 1 <= len(chinese) <= 20 and len(pinyin) <= 60 and all('\u4e00' <= c <= '\u9fff' for c in chinese):
                data.append((pinyin, chinese))
    return data


def is_main_process():
    """是否主进程（仅主进程打印与保存）。"""
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def _resolve_data_path(explicit: str | None) -> str:
    """解析数据路径：优先 data/phrase_pinyin.txt，兼容旧路径 data/lexicon/raw/sources/phrase_pinyin.txt。"""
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
    batch_size: int = 32,
    learning_rate: float = 5e-5,
    max_samples: int = None,
    save_steps: int = 500,
    warmup_steps: int = 500,
):
    """训练模型"""
    
    # 初始化分布式训练
    if torch.cuda.is_available() and torch.distributed.is_available():
        try:
            dist.init_process_group("nccl")
        except:
            pass
    
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    
    # 默认路径
    data_path = _resolve_data_path(data_path)
    
    if output_dir is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        output_dir = os.path.join(base_dir, "models", "p2c-t5")
    
    if is_main_process():
        os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if is_main_process():
        print(f"GPU: {torch.cuda.get_device_name(device)}")
        print(f"分布式: rank={rank}, world_size={world_size}")
        print(f"使用设备: {device}")
    
    # 加载数据
    if is_main_process():
        print(f"加载数据: {data_path}")
    all_data = load_phrase_pinyin(data_path)
    if is_main_process():
        print(f"总数据量: {len(all_data)}")
    
    if max_samples and len(all_data) > max_samples:
        random.shuffle(all_data)
        all_data = all_data[:max_samples]
        if is_main_process():
            print(f"采样后: {len(all_data)}")
    
    # 划分训练/验证集
    random.shuffle(all_data)
    split = int(len(all_data) * 0.95)
    train_data = all_data[:split]
    val_data = all_data[split:]
    
    if is_main_process():
        print(f"训练集: {len(train_data)}, 验证集: {len(val_data)}")
    
    # 加载模型和 tokenizer
    if is_main_process():
        print(f"加载模型: {model_name}")
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    model.to(device)
    
    # 分布式包装
    if world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[rank],
            output_device=rank,
            find_unused_parameters=False
        )
    
    # 创建数据集
    train_dataset = PinyinDataset(train_data, tokenizer)
    val_dataset = PinyinDataset(val_data, tokenizer)
    
    # DistributedSampler
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True
    ) if world_size > 1 else None
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None)
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # 优化器
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    # 混合精度
    scaler = torch.cuda.amp.GradScaler()
    
    # 训练
    if is_main_process():
        print(f"\n开始训练 ({epochs} epochs)...")
    
    best_val_loss = float('inf')
    global_step = 0
    
    for epoch in range(epochs):
        if train_sampler:
            train_sampler.set_epoch(epoch)
        
        # Train
        model.train()
        train_loss = 0
        
        if is_main_process():
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        else:
            pbar = train_loader
        
        for batch in pbar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # 混合精度
            with torch.cuda.amp.autocast():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss
            
            train_loss += loss.item()
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            
            global_step += 1
            
            if is_main_process():
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            # 定期保存 checkpoint
            if global_step % save_steps == 0 and is_main_process():
                ckpt_dir = os.path.join(output_dir, f"checkpoint-{global_step}")
                os.makedirs(ckpt_dir, exist_ok=True)
                model.module.save_pretrained(ckpt_dir) if hasattr(model, 'module') else model.save_pretrained(ckpt_dir)
                tokenizer.save_pretrained(ckpt_dir)
                print(f"✓ 保存 checkpoint: {ckpt_dir}")
        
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
        
        if is_main_process():
            print(f"Epoch {epoch+1}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}")
            
            # 保存最佳模型
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                model.module.save_pretrained(output_dir) if hasattr(model, 'module') else model.save_pretrained(output_dir)
                tokenizer.save_pretrained(output_dir)
                print(f"  ✓ 保存最佳模型到 {output_dir}")
    
    if is_main_process():
        print(f"\n训练完成！模型保存在: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练 P2C 模型（支持分布式）")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--save-steps", type=int, default=500)
    args = parser.parse_args()
    
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_samples=args.max_samples,
        save_steps=args.save_steps,
    )
