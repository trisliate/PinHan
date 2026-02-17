#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
词库构建脚本

合并多个开源词库 + 自定义扩展词库，生成统一格式的词典文件。

数据源（内置）：
1. jieba 内置词典（35万词，有词频）
2. mapull/chinese-dictionary（32万词语，有拼音）
3. phrase-pinyin-data（41万词语拼音）
4. CC-CEDICT（12万词，有拼音）

扩展词库（可选，放在 data/custom/ 目录）：
- 格式1: TXT，每行 "词语" 或 "词语 拼音" 或 "词语 拼音 词频"
- 格式2: JSON，[{"word": "词语", "pinyin": "pin yin", "freq": 1000}, ...]

输出：
- pinyin2word.json: 拼音 -> 词列表（按词频排序）
- pinyin2char.json: 拼音 -> 单字列表（按词频排序）
- freq.json: 词/字 -> 词频
"""

import os
import re
import glob
import orjson
from collections import defaultdict
from typing import Dict, List, Set, Tuple, Optional

# 配置
DATA_DIR = "data"
CUSTOM_DIR = os.path.join(DATA_DIR, "custom")  # 自定义词库目录
OUTPUT_DIR = "build/dict"

# 自定义词库默认词频（比普通词高，确保排在前面）
CUSTOM_DEFAULT_FREQ = 50000

# 拼音声调转换
TONE_MAP = {
    'ā': 'a', 'á': 'a', 'ǎ': 'a', 'à': 'a',
    'ē': 'e', 'é': 'e', 'ě': 'e', 'è': 'e',
    'ī': 'i', 'í': 'i', 'ǐ': 'i', 'ì': 'i',
    'ō': 'o', 'ó': 'o', 'ǒ': 'o', 'ò': 'o',
    'ū': 'u', 'ú': 'u', 'ǔ': 'u', 'ù': 'u',
    'ǖ': 'v', 'ǘ': 'v', 'ǚ': 'v', 'ǜ': 'v', 'ü': 'v',
    'ń': 'n', 'ň': 'n', 'ǹ': 'n',
}


def strip_tone(pinyin: str) -> str:
    """去除拼音声调"""
    result = []
    for char in pinyin.lower():
        result.append(TONE_MAP.get(char, char))
    # 去除数字声调
    return re.sub(r'[0-5]', '', ''.join(result))


def normalize_pinyin(pinyin: str) -> str:
    """标准化拼音：去声调、小写、空格分隔"""
    pinyin = strip_tone(pinyin)
    # 处理连写的拼音
    pinyin = pinyin.replace("'", " ").replace("-", " ")
    # 清理多余空格
    return ' '.join(pinyin.split())


def is_chinese(text: str) -> bool:
    """判断是否全是中文"""
    return all('\u4e00' <= c <= '\u9fff' for c in text)


def load_jieba_dict() -> Tuple[Dict[str, int], Dict[str, List[str]]]:
    """加载 jieba 词典（词 + 词频）"""
    import jieba
    dict_path = os.path.join(os.path.dirname(jieba.__file__), 'dict.txt')
    
    freq: Dict[str, int] = {}
    words: Dict[str, List[str]] = defaultdict(list)  # pinyin -> [word, ...]
    
    print(f"加载 jieba 词典: {dict_path}")
    
    from pypinyin import lazy_pinyin
    
    with open(dict_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            word = parts[0]
            word_freq = int(parts[1])
            
            # 只要中文
            if not is_chinese(word):
                continue
            
            # 获取拼音
            py = ' '.join(lazy_pinyin(word))
            
            freq[word] = max(freq.get(word, 0), word_freq)
            if word not in words[py]:
                words[py].append(word)
    
    print(f"  jieba: {len(freq)} 词")
    return freq, dict(words)


def load_mapull_dict() -> Dict[str, str]:
    """加载 mapull 词库（词 -> 拼音）"""
    path = os.path.join(DATA_DIR, "mapull_word.json")
    if not os.path.exists(path):
        print(f"  mapull: 文件不存在，跳过")
        return {}
    
    print(f"加载 mapull 词库: {path}")
    
    with open(path, 'rb') as f:
        data = orjson.loads(f.read())
    
    result: Dict[str, str] = {}
    for item in data:
        word = item.get('word', '')
        pinyin = item.get('pinyin', '')
        
        if not word or not pinyin:
            continue
        if not is_chinese(word):
            continue
        
        # 标准化拼音
        py = normalize_pinyin(pinyin)
        if py:
            result[word] = py
    
    print(f"  mapull: {len(result)} 词")
    return result


def load_phrase_pinyin() -> Dict[str, str]:
    """加载 phrase-pinyin-data（词 -> 拼音）"""
    path = os.path.join(DATA_DIR, "phrase_pinyin.txt")
    if not os.path.exists(path):
        print(f"  phrase_pinyin: 文件不存在，跳过")
        return {}
    
    print(f"加载 phrase_pinyin: {path}")
    
    result: Dict[str, str] = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            # 去除行尾注释
            if '#' in line:
                line = line.split('#')[0].strip()
            
            if ':' not in line:
                continue
            
            word, pinyin = line.split(':', 1)
            word = word.strip()
            pinyin = pinyin.strip()
            
            if not word or not pinyin:
                continue
            if not is_chinese(word):
                continue
            
            py = normalize_pinyin(pinyin)
            if py:
                result[word] = py
    
    print(f"  phrase_pinyin: {len(result)} 词")
    return result


def load_cedict() -> Dict[str, str]:
    """加载 CC-CEDICT（词 -> 拼音）"""
    path = os.path.join(DATA_DIR, "cedict_ts.u8")
    if not os.path.exists(path):
        print(f"  cedict: 文件不存在，跳过")
        return {}
    
    print(f"加载 CC-CEDICT: {path}")
    
    result: Dict[str, str] = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            # 格式：繁体 简体 [拼音] /释义/
            match = re.match(r'^(\S+)\s+(\S+)\s+\[([^\]]+)\]', line)
            if not match:
                continue
            
            trad, simp, pinyin = match.groups()
            
            # 用简体
            if not is_chinese(simp):
                continue
            
            # 标准化拼音（CEDICT 用数字声调）
            py = normalize_pinyin(pinyin)
            if py:
                result[simp] = py
    
    print(f"  cedict: {len(result)} 词")
    return result


def load_custom_dicts() -> Tuple[Dict[str, str], Dict[str, int]]:
    """
    加载自定义词库
    
    返回:
        (word2pinyin, word2freq) - 词语->拼音, 词语->词频
    """
    from pypinyin import lazy_pinyin
    
    def get_pinyin(word: str) -> str:
        return ' '.join(lazy_pinyin(word))
    
    if not os.path.exists(CUSTOM_DIR):
        os.makedirs(CUSTOM_DIR, exist_ok=True)
        print(f"  自定义词库目录已创建: {CUSTOM_DIR}")
        return {}, {}
    
    word2pinyin: Dict[str, str] = {}
    word2freq: Dict[str, int] = {}
    
    # 遍历所有 .txt 和 .json 文件
    for file in sorted(glob.glob(os.path.join(CUSTOM_DIR, "*"))):
        filename = os.path.basename(file)
        
        if file.endswith(".txt"):
            # 文本格式: 每行一个词，支持多种格式
            with open(file, "r", encoding="utf-8") as f:
                count = 0
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    
                    parts = line.split()
                    word = parts[0]
                    
                    if len(parts) >= 3:
                        # 格式: 词语 拼音 词频
                        pinyin = parts[1]
                        freq = int(parts[2])
                    elif len(parts) == 2:
                        # 格式: 词语 拼音
                        pinyin = parts[1]
                        freq = CUSTOM_DEFAULT_FREQ
                    else:
                        # 格式: 仅词语，自动生成拼音
                        pinyin = get_pinyin(word)
                        freq = CUSTOM_DEFAULT_FREQ
                    
                    word2pinyin[word] = pinyin
                    word2freq[word] = freq
                    count += 1
            
            print(f"  自定义词库 {filename}: {count} 词")
        
        elif file.endswith(".json"):
            # JSON 格式: 数组或对象
            with open(file, "rb") as f:
                data = orjson.loads(f.read())
            
            count = 0
            if isinstance(data, list):
                # 数组格式: ["词1", "词2"] 或 [{"word": "词", "pinyin": "ci", "freq": 100}]
                for item in data:
                    if isinstance(item, str):
                        word2pinyin[item] = get_pinyin(item)
                        word2freq[item] = CUSTOM_DEFAULT_FREQ
                    elif isinstance(item, dict):
                        word = item.get("word") or item.get("词")
                        if word:
                            word2pinyin[word] = item.get("pinyin") or item.get("拼音") or get_pinyin(word)
                            word2freq[word] = item.get("freq") or item.get("词频") or CUSTOM_DEFAULT_FREQ
                    count += 1
            elif isinstance(data, dict):
                # 对象格式: {"词": "pinyin"} 或 {"词": {"pinyin": "x", "freq": 100}}
                for word, val in data.items():
                    if isinstance(val, str):
                        word2pinyin[word] = val
                        word2freq[word] = CUSTOM_DEFAULT_FREQ
                    elif isinstance(val, dict):
                        word2pinyin[word] = val.get("pinyin") or get_pinyin(word)
                        word2freq[word] = val.get("freq") or CUSTOM_DEFAULT_FREQ
                    count += 1
            
            print(f"  自定义词库 {filename}: {count} 词")
    
    return word2pinyin, word2freq


def merge_dicts(
    jieba_freq: Dict[str, int],
    jieba_words: Dict[str, List[str]],
    mapull: Dict[str, str],
    phrase_py: Dict[str, str],
    cedict: Dict[str, str],
    custom_words: Dict[str, str],
    custom_freq: Dict[str, int],
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], Dict[str, int]]:
    """合并所有词库"""
    print("\n合并词库...")
    
    # 最终数据
    pinyin2word: Dict[str, Set[str]] = defaultdict(set)
    pinyin2char: Dict[str, Set[str]] = defaultdict(set)
    freq: Dict[str, int] = dict(jieba_freq)  # 词频以 jieba 为主
    
    # 1. 先加入 jieba（有拼音映射）
    for py, words in jieba_words.items():
        for w in words:
            if len(w) == 1:
                pinyin2char[py].add(w)
            else:
                pinyin2word[py].add(w)
    
    # 2. 补充其他词库的词（词频设为 1）
    all_word_pinyin = {**cedict, **phrase_py, **mapull}  # 后面的覆盖前面
    
    for word, py in all_word_pinyin.items():
        if word not in freq:
            freq[word] = 1  # 无词频的设为 1
        
        if len(word) == 1:
            pinyin2char[py].add(word)
        else:
            pinyin2word[py].add(word)
    
    # 3. 加入自定义词库（高优先级）
    for word, py in custom_words.items():
        if word in custom_freq:
            freq[word] = custom_freq[word]  # 自定义词频覆盖
        elif word not in freq:
            freq[word] = CUSTOM_DEFAULT_FREQ
        
        if len(word) == 1:
            pinyin2char[py].add(word)
        else:
            pinyin2word[py].add(word)
    
    # 4. 转换为列表并按词频排序
    def sort_by_freq(words: Set[str]) -> List[str]:
        return sorted(words, key=lambda w: freq.get(w, 0), reverse=True)
    
    pinyin2word_sorted = {py: sort_by_freq(ws) for py, ws in pinyin2word.items()}
    pinyin2char_sorted = {py: sort_by_freq(cs) for py, cs in pinyin2char.items()}
    
    print(f"  拼音->词: {len(pinyin2word_sorted)} 条")
    print(f"  拼音->字: {len(pinyin2char_sorted)} 条")
    print(f"  总词频条目: {len(freq)} 条")
    
    return pinyin2word_sorted, pinyin2char_sorted, freq


def save_dict(data: dict, filename: str):
    """保存词典"""
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, 'wb') as f:
        f.write(orjson.dumps(data))
    size = os.path.getsize(path) / 1024 / 1024
    print(f"  保存: {filename} ({size:.2f} MB)")


def main():
    print("=" * 60)
    print("词库构建")
    print("=" * 60)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. 加载各数据源
    jieba_freq, jieba_words = load_jieba_dict()
    mapull = load_mapull_dict()
    phrase_py = load_phrase_pinyin()
    cedict = load_cedict()
    
    # 2. 加载自定义词库
    print("\n加载自定义词库...")
    custom_words, custom_freq = load_custom_dicts()
    if custom_words:
        print(f"  自定义词库共 {len(custom_words)} 词")
    else:
        print("  无自定义词库")
    
    # 3. 合并
    pinyin2word, pinyin2char, freq = merge_dicts(
        jieba_freq, jieba_words, mapull, phrase_py, cedict,
        custom_words, custom_freq
    )
    
    # 4. 保存
    print("\n保存词典...")
    save_dict(pinyin2word, "pinyin2word.json")
    save_dict(pinyin2char, "pinyin2char.json")
    save_dict(freq, "freq.json")
    
    print("\n" + "=" * 60)
    print("构建完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
