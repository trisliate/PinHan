"""复杂长文本测试（拼音→汉字）

运行：
    python -m pinhan.ime_next.test_story
    # 或指定文件：每行一段拼音
    python -m pinhan.ime_next.test_story --file story_pinyin.txt
"""
from __future__ import annotations

import argparse
import os
from typing import List

from .infer_p2c import P2CEngine, normalize_pinyin


# 示例：较长的拼音故事（无标点亦可）。
DEFAULT_STORY = (
    "cong qian you yi ge xiao hai ta sheng zai yi ge ping fan de jia ting dan ta you yi ge fei chang te bie de meng xiang "
    "ta xi wang you yi tian ke yi chuang zao yi zhong ji qi neng gou bang zhu mang ren geng hao di li jie shi jie de mei hao "
    "ta mei tian du zai xiang ni ru guo jing guo yi tai zhuan yi she bei ke yi jie shou la zi dian bian cheng pin yin zai bei ruan jian zhuan yong cheng han zi "
    "na me ta men de sheng huo hui bu hui bian de geng jian dan ye geng zi you ne "
    "zai hen jiu yi qian de yi ge zao shang ta zai ke tang shang di yi ci ting dao liao ren gong zhi neng zhe ge ci yu ta jue de hen qi miao "
    "ran hou ta kai shi yong xin xue xi ge zhong mo xing he suan fa ta yong zi ji de dian nao ye yong wang shang de kai fang shu ju xi tou zhi zuo le yi ge jian dan de bian yi xi tong "
    "sui ran yi kai shi bing bu zhun que dan ta bing mei you fang qi zi ji de meng xiang ta jue ding ji xu qian jin "
)


def segment_sentences(text: str) -> List[str]:
    """按中英文常见标点切句，保留标点。"""
    import re
    parts: List[str] = []
    last = 0
    pattern = re.compile(r"([。！？!?；;，,])")
    for m in pattern.finditer(text):
        end = m.end()
        parts.append(text[last:end])
        last = end
    if last < len(text):
        parts.append(text[last:])
    return [p for p in parts if p]


def split_to_chunks(pinyin_sentence: str, max_tokens: int = 40) -> List[str]:
    """对单个句子的拼音按词切块（带标点的句子也可输入）。"""
    pinyin = normalize_pinyin(pinyin_sentence)
    toks = pinyin.split()
    chunks: List[str] = []
    cur: List[str] = []
    for t in toks:
        cur.append(t)
        if len(cur) >= max_tokens:
            chunks.append(" ".join(cur))
            cur = []
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def main():
    ap = argparse.ArgumentParser(description="复杂长文本测试（拼音→汉字）")
    ap.add_argument('--file', default=None, help='文件路径（每行一段拼音）')
    args = ap.parse_args()

    engine = P2CEngine()

    if args.file and os.path.exists(args.file):
        with open(args.file, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]
        for i, line in enumerate(lines, 1):
            sentences = segment_sentences(line)
            converted: List[str] = []
            for sent in sentences:
                parts = split_to_chunks(sent, max_tokens=40)
                if parts:
                    outs = engine.batch_convert(parts, num_beams=4)
                    converted.append(''.join(outs))
                else:
                    converted.append(sent)
            print(f'样例 {i}:')
            print('原文拼音:', line)
            print('输出汉字:', ''.join(converted))
            print()
        return

    # 使用内置示例
    converted: List[str] = []
    for sent in segment_sentences(DEFAULT_STORY):
        parts = split_to_chunks(sent, max_tokens=40)
        if parts:
            outs = engine.batch_convert(parts, num_beams=4)
            converted.append(''.join(outs))
        else:
            converted.append(sent)
    print('原文拼音:', DEFAULT_STORY)
    print('输出汉字:', ''.join(converted))


if __name__ == '__main__':
    main()
