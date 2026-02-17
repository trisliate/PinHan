# -*- coding: utf-8 -*-
"""
候选生成器

从词典检索候选词，支持多种匹配模式
"""

import math
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field


@dataclass
class Candidate:
    """输入法候选项"""
    text: str                          # 汉字文本
    pinyin: str                        # 对应拼音
    score: float = 0.0                 # 综合得分
    freq: float = 0.0                  # 词频
    source: str = "dict"               # 来源
    metadata: Dict[str, Any] = field(default_factory=lambda: {})
    
    def __repr__(self) -> str:
        return f"Candidate({self.text}, {self.pinyin}, score={self.score:.3f})"
    
    def __lt__(self, other: 'Candidate') -> bool:
        return self.score < other.score


class CandidateGenerator:
    """
    候选生成器
    
    职责：
    1. 从词典检索匹配的候选
    2. 计算候选得分
    3. 合并多来源候选
    
    适配 DictionaryServiceV2 接口：
    - get_chars(pinyin) -> List[str]
    - get_words(pinyin_key) -> List[str]
    - get_char_freq(char) -> float
    - get_word_freq(word) -> float
    """
    
    def __init__(self, dict_service: Any):
        """
        初始化
        
        Args:
            dict_service: 词典服务实例 (DictionaryServiceV2)
        """
        self.dict_service = dict_service
    
    def generate(
        self,
        pinyin_segments: List[str],
        top_k: int = 20,
        context: Optional[List[str]] = None
    ) -> List[Candidate]:
        """
        生成候选
        
        Args:
            pinyin_segments: 拼音切分列表，如 ['ni', 'hao']
            top_k: 返回前k个候选
            context: 上下文（前面已输入的汉字）
            
        Returns:
            候选列表，按得分降序
        """
        candidates: List[Candidate] = []
        
        # 1. 使用贪心最长匹配作为主策略（能识别"天气"、"晴朗"等词）
        greedy_result = self._greedy_longest_match(pinyin_segments)
        if greedy_result:
            candidates.append(greedy_result)
        
        # 2. 短句额外做词匹配（多音节）
        if len(pinyin_segments) > 1 and len(pinyin_segments) <= 8:
            word_matches = self._match_words(pinyin_segments)
            candidates.extend(word_matches)
        
        # 3. 逐字组合（当词匹配不足时，仅短句）
        if len(candidates) < top_k and len(pinyin_segments) <= 6:
            char_matches = self._match_chars(pinyin_segments)
            candidates.extend(char_matches)
        
        # 4. 去重并排序
        candidates = self._deduplicate(candidates)
        candidates.sort(key=lambda c: c.score, reverse=True)
        
        return candidates[:top_k]

    def _greedy_longest_match(self, segments: List[str]) -> Optional[Candidate]:
        """贪心最长匹配，优先匹配长词"""
        parts: List[str] = []
        i = 0
        n = len(segments)
        total_freq = 0.0
        
        while i < n:
            best_word = None
            best_freq = 0.0
            best_len = 0
            
            # 限制最大匹配长度为8（避免匹配太长的无意义组合）
            max_look = min(8, n - i)
            
            # 尝试从最长到最短
            for length in range(max_look, 0, -1):
                key = ' '.join(segments[i:i + length])
                words = self.dict_service.get_words(key)
                if words:
                    # 取词频最高的词
                    word = words[0]
                    freq = self.dict_service.get_word_freq(word)
                    best_word = word
                    best_freq = freq
                    best_len = length
                    break  # 找到最长匹配就用
            
            if best_word:
                parts.append(best_word)
                total_freq += best_freq
                i += best_len
            else:
                # 没有词，退化为单字（取词频最高的字）
                chars = self.dict_service.get_chars(segments[i], limit=5)
                if chars:
                    # 选词频最高的字
                    best_char = chars[0]
                    best_char_freq = self.dict_service.get_char_freq(best_char)
                    for c in chars[1:]:
                        cf = self.dict_service.get_char_freq(c)
                        if cf > best_char_freq:
                            best_char = c
                            best_char_freq = cf
                    parts.append(best_char)
                    total_freq += best_char_freq
                else:
                    parts.append('?')
                i += 1
        
        text = ''.join(parts)
        avg_freq = total_freq / len(parts) if parts else 0
        score = self._calc_score(text, avg_freq, match_type='word')
        return Candidate(text=text, pinyin=' '.join(segments), score=score, freq=avg_freq, source='greedy')
    
    def _match_words(self, segments: List[str]) -> List[Candidate]:
        """
        词匹配 - 使用动态规划找最优分词
        
        优先匹配长词，然后递归匹配剩余部分
        """
        candidates: List[Candidate] = []
        n = len(segments)
        
        # 1. 先尝试完整匹配
        pinyin_key = ' '.join(segments)
        words = self.dict_service.get_words(pinyin_key)
        
        for word in words:
            freq = self.dict_service.get_word_freq(word)
            # 完整匹配给更高分
            score = self._calc_score(word, freq, match_type='word') + 0.2
            candidates.append(Candidate(
                text=word,
                pinyin=pinyin_key,
                score=score,
                freq=freq,
                source='word',
            ))
        
        # 2. 如果没有完整匹配，尝试分段匹配
        if not candidates and n >= 2:
            # 从长到短尝试前缀匹配
            for i in range(n - 1, 0, -1):
                prefix_key = ' '.join(segments[:i])
                prefix_words = self.dict_service.get_words(prefix_key)
                
                if prefix_words:
                    # 找到前缀词，递归匹配剩余
                    suffix_segments = segments[i:]
                    suffix_candidates = self._match_words(suffix_segments) if len(suffix_segments) > 1 else []
                    
                    # 如果剩余部分没有词匹配，用单字
                    if not suffix_candidates and suffix_segments:
                        suffix_chars = []
                        for seg in suffix_segments:
                            chars = self.dict_service.get_chars(seg, limit=1)
                            if chars:
                                suffix_chars.append(chars[0])
                            else:
                                suffix_chars.append('?')
                        suffix_text = ''.join(suffix_chars)
                    else:
                        suffix_text = suffix_candidates[0].text if suffix_candidates else ''
                    
                    for word in prefix_words[:3]:  # 只取前3个前缀词
                        freq = self.dict_service.get_word_freq(word)
                        full_text = word + suffix_text
                        score = self._calc_score(word, freq, match_type='word')
                        candidates.append(Candidate(
                            text=full_text,
                            pinyin=pinyin_key,
                            score=score,
                            freq=freq,
                            source='word_combo',
                        ))
                    
                    if candidates:
                        break  # 找到就停止
        
        return candidates
    
    def _match_chars(self, segments: List[str]) -> List[Candidate]:
        """逐字匹配并组合"""
        candidates: List[Candidate] = []
        
        # 获取每个拼音对应的字
        char_options: List[List[Tuple[str, float]]] = []
        for seg in segments:
            chars = self.dict_service.get_chars(seg, limit=10)
            if chars:
                # 附带频率
                chars_with_freq: List[Tuple[str, float]] = [
                    (c, self.dict_service.get_char_freq(c))
                    for c in chars
                ]
                char_options.append(chars_with_freq)
            else:
                return []  # 有一个拼音无法匹配则放弃
        
        # 组合候选（笛卡尔积，但限制数量）
        from itertools import islice, product
        
        combinations: List[Tuple[Tuple[str, float], ...]] = list(islice(product(*char_options), 20))
        
        for combo in combinations:
            text = ''.join(c[0] for c in combo)
            avg_freq = sum(c[1] for c in combo) / len(combo)
            pinyin = "'".join(segments)
            
            score = self._calc_score(text, avg_freq, match_type='char')
            candidates.append(Candidate(
                text=text,
                pinyin=pinyin,
                score=score,
                freq=avg_freq,
                source='compose',
            ))
        
        return candidates
    
    def _calc_score(
        self,
        text: str,
        freq: float,
        match_type: str = 'word'
    ) -> float:
        """
        计算候选得分
        
        综合考虑：词频、长度、匹配类型
        """
        # 词频分数（对数归一化）
        freq_score = math.log10(freq + 1) / 10.0  # 归一化到 0-1
        
        # 长度分数（适中长度加分）
        len_score = min(len(text) / 4, 1.0)
        
        # 匹配类型权重
        type_weights = {
            'word': 1.0,      # 词匹配最优
            'char': 0.7,      # 逐字组合次之
        }
        type_weight = type_weights.get(match_type, 0.5)
        
        # 综合得分
        score = (freq_score * 0.6 + len_score * 0.2 + type_weight * 0.2)
        
        return score
    
    def _deduplicate(self, candidates: List[Candidate]) -> List[Candidate]:
        """去重"""
        seen: Dict[str, Candidate] = {}
        
        for c in candidates:
            if c.text not in seen or c.score > seen[c.text].score:
                seen[c.text] = c
        
        return list(seen.values())
