"""拼音→汉字 推理引擎（T5 Seq2Seq）

用法（Python）：
    from pinhan.ime_next.infer_p2c import P2CEngine
    e = P2CEngine(model_dir='models/p2c-t5')
    print(e.convert('wo ai ni'))  # 我爱你

命令行：
    python -m pinhan.ime_next.infer_p2c --text "wo ai ni"
    python -m pinhan.ime_next.infer_p2c --file samples.txt

输入为不带声调的拼音，可空格分词或不分词。
"""
from __future__ import annotations

import argparse
import os
import re
from typing import List, Optional

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer


def normalize_pinyin(s: str) -> str:
    """规范化拼音字符串：
    - 全部小写
    - 非字母字符替换为空格
    - 合并多余空格
    """
    s = s.strip().lower()
    s = re.sub(r"[^a-z ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


class P2CEngine:
    def __init__(self, model_dir: Optional[str] = None, device: Optional[str] = None):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        if model_dir is None:
            model_dir = os.path.join(base_dir, 'models', 'p2c-t5')
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        self.model_dir = model_dir

        self.tokenizer = T5Tokenizer.from_pretrained(model_dir)
        self.model = T5ForConditionalGeneration.from_pretrained(model_dir)
        self.model.to(device)
        self.model.eval()

    @torch.inference_mode()
    def convert(self, pinyin: str, max_length: int = 48, num_beams: int = 4) -> str:
        """将一段拼音转换为汉字。
        - 使用 beam search（num_beams）提高稳定性
        - 默认最大长度 48（可按需要调整）
        """
        pinyin = normalize_pinyin(pinyin)
        if not pinyin:
            return ''
        inputs = self.tokenizer(pinyin, return_tensors='pt').to(self.device)
        output_ids = self.model.generate(
            **inputs,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True,
        )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

    @torch.inference_mode()
    def convert_text(self, text: str, max_length: int = 64, num_beams: int = 4) -> str:
        """带标点的原始文本转换：
        - 识别连续字母序列为拼音片段，调用 convert()
        - 其它字符（标点、空格、数字）原样保留
        - 自动对超长拼音片段做分块，避免长度过长
        """
        if not text:
            return ''

        def _yield_segments(s: str):
            # 按 [a-zA-Z 和空格] 与 其它（标点/空白）分段
            for m in re.finditer(r"[A-Za-z ]+|[^A-Za-z ]+", s):
                seg = m.group(0)
                if re.fullmatch(r"[A-Za-z ]+", seg):
                    yield True, seg
                else:
                    yield False, seg

        out_parts: List[str] = []
        for is_py, seg in _yield_segments(text):
            if not is_py:
                out_parts.append(seg)
                continue
            # 对长拼音片段分块（按词，最多40词一块）
            tokens = normalize_pinyin(seg).split()
            if not tokens:
                continue
            chunk: List[str] = []
            for tk in tokens:
                chunk.append(tk)
                if len(chunk) >= 40:
                    out_parts.append(self.convert(' '.join(chunk), max_length=max_length, num_beams=num_beams))
                    chunk = []
            if chunk:
                out_parts.append(self.convert(' '.join(chunk), max_length=max_length, num_beams=num_beams))

        return ''.join(out_parts)

    @torch.inference_mode()
    def batch_convert(self, items: List[str], max_length: int = 48, num_beams: int = 4) -> List[str]:
        """批量转换：用于加速多句转换。"""
        if not items:
            return []
        cleaned = [normalize_pinyin(x) for x in items]
        enc = self.tokenizer(cleaned, return_tensors='pt', padding=True).to(self.device)
        out = self.model.generate(
            **enc,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True,
        )
        return [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in out]


def _main():
    ap = argparse.ArgumentParser(description='拼音→汉字 推理（T5）')
    ap.add_argument('--model', dest='model_dir', default=None, help='模型目录（默认：models/p2c-t5）')
    ap.add_argument('--text', dest='text', default=None, help='单条拼音文本')
    ap.add_argument('--file', dest='file', default=None, help='每行一条拼音的文件路径')
    args = ap.parse_args()

    eng = P2CEngine(model_dir=args.model_dir)

    if args.text:
        print(eng.convert_text(args.text))
        return
    if args.file:
        with open(args.file, 'r', encoding='utf-8') as f:
            batch = [line.rstrip('\n') for line in f if line.strip()]
        for src, tgt in zip(batch, eng.batch_convert(batch)):
            print(f'{src} -> {tgt}')
        return

    print('用法示例：python -m pinhan.ime_next.infer_p2c --text "wo ai ni"')


if __name__ == '__main__':
    _main()
