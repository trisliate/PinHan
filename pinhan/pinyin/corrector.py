# -*- coding: utf-8 -*-
"""
拼音纠错器

支持：
1. 编辑距离纠错（拼写错误）
2. 键盘距离纠错（相邻键误触）
3. 音近纠错（模糊音）
"""

from typing import List, Set, Dict, Optional, Tuple
from dataclasses import dataclass

from .utils import VALID_PINYINS


@dataclass
class CorrectionCandidate:
    """纠错候选"""
    pinyin: str
    score: float    # 0-1，越高越可能是正确的
    reason: str     # 纠错原因
    
    def __repr__(self) -> str:
        return f"Correction({self.pinyin}, {self.score:.2f}, {self.reason})"


# ============================================================
# 键盘布局（用于键盘距离纠错）
# ============================================================

KEYBOARD_LAYOUT = [
    'qwertyuiop',
    'asdfghjkl',
    'zxcvbnm'
]

# 键位坐标映射
KEY_POSITIONS: Dict[str, Tuple[int, int]] = {}
for row_idx, row in enumerate(KEYBOARD_LAYOUT):
    for col_idx, key in enumerate(row):
        KEY_POSITIONS[key] = (row_idx, col_idx)


# ============================================================
# 模糊音规则
# ============================================================

# (原音, 替换音, 相似度权重)
FUZZY_RULES: List[Tuple[str, str, float]] = [
    # 声母模糊
    ('zh', 'z', 0.9),
    ('ch', 'c', 0.9),
    ('sh', 's', 0.9),
    ('z', 'zh', 0.9),
    ('c', 'ch', 0.9),
    ('s', 'sh', 0.9),
    ('n', 'l', 0.8),
    ('l', 'n', 0.8),
    ('f', 'h', 0.7),
    ('h', 'f', 0.7),
    ('r', 'l', 0.6),
    ('l', 'r', 0.6),
    
    # 韵母模糊（前后鼻音）
    ('an', 'ang', 0.9),
    ('ang', 'an', 0.9),
    ('en', 'eng', 0.9),
    ('eng', 'en', 0.9),
    ('in', 'ing', 0.9),
    ('ing', 'in', 0.9),
    ('ian', 'iang', 0.85),
    ('iang', 'ian', 0.85),
    ('uan', 'uang', 0.85),
    ('uang', 'uan', 0.85),
]


class PinyinCorrector:
    """拼音纠错器"""
    
    def __init__(
        self,
        valid_pinyins: Optional[Set[str]] = None,
        max_edit_distance: int = 2
    ):
        """
        初始化纠错器
        
        Args:
            valid_pinyins: 有效拼音集合
            max_edit_distance: 最大编辑距离
        """
        self.valid_pinyins = valid_pinyins or VALID_PINYINS
        self.max_edit_distance = max_edit_distance
        
        # 预计算模糊音映射
        self._fuzzy_map: Dict[str, List[Tuple[str, float]]] = {}
        self._build_fuzzy_map()
    
    def _build_fuzzy_map(self) -> None:
        """构建模糊音快速查找表"""
        for pinyin in self.valid_pinyins:
            variants = self._generate_fuzzy_variants(pinyin)
            for variant, score in variants:
                if variant not in self._fuzzy_map:
                    self._fuzzy_map[variant] = []
                self._fuzzy_map[variant].append((pinyin, score))
    
    def _generate_fuzzy_variants(self, pinyin: str) -> List[Tuple[str, float]]:
        """生成拼音的模糊变体"""
        variants: List[Tuple[str, float]] = []
        
        for pattern, replacement, weight in FUZZY_RULES:
            if pattern in pinyin:
                variant = pinyin.replace(pattern, replacement, 1)
                if variant != pinyin:  # 避免无效替换
                    variants.append((variant, weight))
        
        return variants
    
    def correct(
        self,
        pinyin: str,
        top_k: int = 5,
        context: Optional[List[str]] = None
    ) -> List[CorrectionCandidate]:
        """
        纠正拼音
        
        Args:
            pinyin: 待纠正的拼音
            top_k: 返回前k个候选
            context: 上下文拼音（用于上下文感知纠错）
            
        Returns:
            纠错候选列表
        """
        pinyin = pinyin.lower().strip()
        candidates: List[CorrectionCandidate] = []
        seen: Set[str] = set()
        
        # 1. 如果已经是有效拼音，直接返回
        if pinyin in self.valid_pinyins:
            candidates.append(CorrectionCandidate(
                pinyin=pinyin,
                score=1.0,
                reason="原始输入"
            ))
            seen.add(pinyin)
        
        # 2. 模糊音纠错
        fuzzy_candidates = self._correct_fuzzy(pinyin)
        for py, score in fuzzy_candidates:
            if py not in seen:
                candidates.append(CorrectionCandidate(
                    pinyin=py,
                    score=score * 0.95,  # 略低于原始
                    reason="模糊音"
                ))
                seen.add(py)
        
        # 3. 键盘距离纠错
        keyboard_candidates = self._correct_keyboard(pinyin)
        for py, score in keyboard_candidates:
            if py not in seen:
                candidates.append(CorrectionCandidate(
                    pinyin=py,
                    score=score * 0.85,
                    reason="键盘误触"
                ))
                seen.add(py)
        
        # 4. 编辑距离纠错
        edit_candidates = self._correct_edit_distance(pinyin)
        for py, score in edit_candidates:
            if py not in seen:
                candidates.append(CorrectionCandidate(
                    pinyin=py,
                    score=score * 0.75,
                    reason="拼写错误"
                ))
                seen.add(py)
        
        # 排序并返回 top_k
        candidates.sort(key=lambda x: x.score, reverse=True)
        return candidates[:top_k]
    
    def _correct_fuzzy(self, pinyin: str) -> List[Tuple[str, float]]:
        """模糊音纠错"""
        if pinyin in self._fuzzy_map:
            return self._fuzzy_map[pinyin]
        return []
    
    def _correct_keyboard(self, pinyin: str) -> List[Tuple[str, float]]:
        """键盘距离纠错"""
        candidates: List[Tuple[str, float]] = []
        
        # 对每个字符，尝试替换为相邻键
        for i, char in enumerate(pinyin):
            if char not in KEY_POSITIONS:
                continue
            
            neighbors = self._get_keyboard_neighbors(char)
            for neighbor in neighbors:
                new_pinyin = pinyin[:i] + neighbor + pinyin[i+1:]
                if new_pinyin in self.valid_pinyins:
                    distance = self._keyboard_distance(char, neighbor)
                    # 距离越近，得分越高
                    score = 1.0 / (1.0 + distance)
                    candidates.append((new_pinyin, score))
        
        return candidates
    
    def _get_keyboard_neighbors(self, key: str) -> List[str]:
        """获取键盘上的相邻键"""
        if key not in KEY_POSITIONS:
            return []
        
        row, col = KEY_POSITIONS[key]
        neighbors: List[str] = []
        
        for r in range(max(0, row - 1), min(3, row + 2)):
            row_str = KEYBOARD_LAYOUT[r]
            for c in range(max(0, col - 1), min(len(row_str), col + 2)):
                neighbor = row_str[c]
                if neighbor != key:
                    neighbors.append(neighbor)
        
        return neighbors
    
    def _keyboard_distance(self, key1: str, key2: str) -> float:
        """计算两个键的键盘距离"""
        if key1 not in KEY_POSITIONS or key2 not in KEY_POSITIONS:
            return float('inf')
        
        r1, c1 = KEY_POSITIONS[key1]
        r2, c2 = KEY_POSITIONS[key2]
        
        return ((r1 - r2) ** 2 + (c1 - c2) ** 2) ** 0.5
    
    def _correct_edit_distance(self, pinyin: str) -> List[Tuple[str, float]]:
        """编辑距离纠错"""
        candidates: List[Tuple[str, float]] = []
        
        for valid_py in self.valid_pinyins:
            # 长度差距过大的跳过
            if abs(len(valid_py) - len(pinyin)) > self.max_edit_distance:
                continue
            
            distance = self._edit_distance(pinyin, valid_py)
            if 0 < distance <= self.max_edit_distance:
                # 编辑距离越小，得分越高
                score = 1.0 - (distance / (self.max_edit_distance + 1))
                candidates.append((valid_py, score))
        
        return candidates
    
    @staticmethod
    def _edit_distance(s1: str, s2: str) -> int:
        """计算编辑距离（Levenshtein）"""
        m, n = len(s1), len(s2)
        
        # 使用两行滚动数组优化空间
        prev = list(range(n + 1))
        curr = [0] * (n + 1)
        
        for i in range(1, m + 1):
            curr[0] = i
            for j in range(1, n + 1):
                if s1[i-1] == s2[j-1]:
                    curr[j] = prev[j-1]
                else:
                    curr[j] = 1 + min(prev[j], curr[j-1], prev[j-1])
            prev, curr = curr, prev
        
        return prev[n]
