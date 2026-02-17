# -*- coding: utf-8 -*-
"""
拼音切分器

将连续拼音字符串切分为独立音节
支持多种切分方案，使用动态规划找最优解
"""

from typing import List, Optional, Tuple, Set
from dataclasses import dataclass

from .utils import VALID_PINYINS, PINYIN_PREFIX_MAP, MAX_PINYIN_LEN


@dataclass
class SegmentResult:
    """切分结果"""
    segments: List[str]    # 切分后的拼音列表
    score: float           # 切分得分（越高越好）
    ambiguous: bool = False  # 是否存在歧义
    
    def __str__(self) -> str:
        return " ".join(self.segments)
    
    def __repr__(self) -> str:
        return f"SegmentResult({self.segments}, score={self.score:.3f})"


class PinyinSegmenter:
    """
    拼音切分器
    
    使用动态规划进行最优切分
    优先选择：长拼音 > 常用拼音 > 短拼音
    """
    
    # 常用拼音（权重加成）
    COMMON_PINYINS = {
        'de', 'shi', 'bu', 'le', 'wo', 'ni', 'ta', 'zhe', 'na',
        'you', 'zai', 'he', 'yi', 'ge', 'men', 'wei', 'dao', 'shuo',
        'lai', 'qu', 'jiu', 'ye', 'yao', 'dui', 'neng', 'ke', 'hui',
        'zhong', 'guo', 'ren', 'da', 'xiao', 'hao', 'shi', 'zi', 'dian',
    }
    
    def __init__(self, custom_pinyins: Optional[Set[str]] = None):
        """
        初始化切分器
        
        Args:
            custom_pinyins: 自定义有效拼音集合（可选）
        """
        self.valid_pinyins: Set[str] = custom_pinyins or VALID_PINYINS
        self.prefix_map = PINYIN_PREFIX_MAP
        self.max_len = MAX_PINYIN_LEN
    
    def segment(self, text: str, top_k: int = 5) -> List[SegmentResult]:
        """
        切分拼音字符串
        
        采用带剪枝的动态规划（beam search）防止状态爆炸。
        """
        text = text.lower().strip()
        if not text:
            return []
        
        n = len(text)
        MAX_STATES_PER_POS = 20  # 每个位置保留的最大状态数，防止组合爆炸
        
        # dp[i] = [(segments, score), ...] 表示 text[0:i] 的所有切分方案
        dp: List[List[Tuple[List[str], float]]] = [[] for _ in range(n + 1)]
        dp[0] = [([], 0.0)]
        
        for i in range(n):
            if not dp[i]:
                continue
            
            for length in range(1, min(self.max_len, n - i) + 1):
                substr = text[i:i + length]
                if substr not in self.valid_pinyins:
                    continue
                py_score = self._score_pinyin(substr)
                target_idx = i + length
                bucket = dp[target_idx]
                for prev_segments, prev_score in dp[i]:
                    new_segments = prev_segments + [substr]
                    new_score = prev_score + py_score
                    bucket.append((new_segments, new_score))
                # 立即对该位置剪枝，避免列表无限增长
                if len(bucket) > MAX_STATES_PER_POS:
                    bucket.sort(key=lambda x: x[1], reverse=True)
                    del bucket[MAX_STATES_PER_POS:]
        
        if not dp[n]:
            return self._fallback_segment(text)
        
        results = sorted(dp[n], key=lambda x: x[1], reverse=True)[:top_k]
        
        # 判断是否有歧义
        ambiguous = len(results) > 1 and abs(results[0][1] - results[1][1]) < 0.5
        
        return [
            SegmentResult(
                segments=segs,
                score=score,
                ambiguous=ambiguous
            )
            for segs, score in results
        ]
    
    def segment_best(self, text: str) -> Optional[SegmentResult]:
        """返回最优切分结果"""
        results = self.segment(text, top_k=1)
        return results[0] if results else None
    
    def _score_pinyin(self, py: str) -> float:
        """
        计算单个拼音的得分
        
        长度奖励 + 常用词奖励
        """
        score = len(py) * 1.0  # 长度基础分
        
        # 常用拼音加分
        if py in self.COMMON_PINYINS:
            score += 0.5
        
        # 整体认读音节加分（避免错误切分）
        if py in ('zhi', 'chi', 'shi', 'ri', 'zi', 'ci', 'si',
                  'yi', 'wu', 'yu', 'ye', 'yue', 'yuan', 'yin', 
                  'yun', 'ying'):
            score += 0.3
        
        return score
    
    def _fallback_segment(self, text: str) -> List[SegmentResult]:
        """
        容错切分：当标准切分失败时的降级策略
        
        贪心切分 + 标记无法识别的部分
        """
        segments: List[str] = []
        i = 0
        score = 0.0
        
        while i < len(text):
            matched = False
            
            # 从最长开始尝试匹配
            for length in range(min(self.max_len, len(text) - i), 0, -1):
                substr = text[i:i + length]
                if substr in self.valid_pinyins:
                    segments.append(substr)
                    score += self._score_pinyin(substr)
                    i += length
                    matched = True
                    break
            
            if not matched:
                # 无法匹配，跳过一个字符（标记为未知）
                segments.append(f"?{text[i]}")
                score -= 1.0  # 惩罚
                i += 1
        
        return [SegmentResult(segments=segments, score=score, ambiguous=True)]
    
    def get_candidates_at(self, text: str, position: int) -> List[str]:
        """
        获取指定位置的所有可能拼音候选
        
        用于交互式输入时的提示
        """
        text = text.lower()
        candidates: List[str] = []
        
        for length in range(1, min(self.max_len, len(text) - position) + 1):
            substr = text[position:position + length]
            if substr in self.valid_pinyins:
                candidates.append(substr)
        
        return candidates
