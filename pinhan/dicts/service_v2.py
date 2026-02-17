"""
字典服务 v2

支持：
1. Base + User Overlay 两层词库
2. 可配置排序策略
3. 热重载
"""

import os
import re
from typing import Dict, List, Optional, Tuple, Set, Any

import orjson


def load_json(path: str) -> Dict[str, Any]:
    """Load JSON file using orjson"""
    with open(path, 'rb') as f:
        return orjson.loads(f.read())


# 声调字符映射表
TONE_MARKS = {
    'ā': ('a', 1), 'á': ('a', 2), 'ǎ': ('a', 3), 'à': ('a', 4),
    'ē': ('e', 1), 'é': ('e', 2), 'ě': ('e', 3), 'è': ('e', 4),
    'ī': ('i', 1), 'í': ('i', 2), 'ǐ': ('i', 3), 'ì': ('i', 4),
    'ō': ('o', 1), 'ó': ('o', 2), 'ǒ': ('o', 3), 'ò': ('o', 4),
    'ū': ('u', 1), 'ú': ('u', 2), 'ǔ': ('u', 3), 'ù': ('u', 4),
    'ǖ': ('v', 1), 'ǘ': ('v', 2), 'ǚ': ('v', 3), 'ǜ': ('v', 4),
    'ü': ('v', 0), 'ń': ('n', 2), 'ň': ('n', 3), 'ǹ': ('n', 4),
}

# 默认目录
DEFAULT_DICT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'dicts')


class PinyinUtils:
    """拼音工具类"""
    
    @staticmethod
    def normalize_pinyin(pinyin: str) -> str:
        """
        归一化拼音：小写、移除声调、ü→v
        """
        pinyin = pinyin.lower().strip()
        
        # 处理字符音标
        result: List[str] = []
        for char in pinyin:
            if char in TONE_MARKS:
                result.append(TONE_MARKS[char][0])
            else:
                result.append(char)
        pinyin = ''.join(result)
        
        # 移除数字声调
        pinyin = re.sub(r'[1-5]', '', pinyin)
        
        # ü → v
        pinyin = pinyin.replace('ü', 'v').replace('u:', 'v')
        
        return pinyin
    
    @staticmethod
    def extract_tone(pinyin: str) -> Tuple[str, int]:
        """提取声调，返回 (无调拼音, 声调数字)"""
        pinyin = pinyin.lower().strip()
        tone = 0
        
        for char in pinyin:
            if char in TONE_MARKS:
                _, tone = TONE_MARKS[char]
                break
        
        if tone == 0:
            match = re.search(r'([1-5])$', pinyin)
            if match:
                tone = int(match.group(1))
        
        base = PinyinUtils.normalize_pinyin(pinyin)
        return base, tone


class DictionaryServiceV2:
    """
    字典服务主类 v2
    
    使用统一词典格式（build/dict/）：
    - pinyin2char.json: 拼音 -> 单字列表（已按词频排序）
    - pinyin2word.json: 拼音 -> 词语列表（已按词频排序）
    - freq.json: 词/字 -> 词频
    
    支持 Base + User Overlay 两层词库
    """
    
    def __init__(
        self,
        base_dir: Optional[str] = None,
        user_dir: Optional[str] = None,
        user_boost: float = 2.0,
    ):
        """
        Args:
            base_dir: 基础词库目录（默认 build/dict）
            user_dir: 用户词库目录（可选）
            user_boost: 用户词库权重加成
        """
        self.base_dir = base_dir or "build/dict"
        self.user_dir = user_dir
        self.user_boost = user_boost
        
        # 数据存储（新格式）
        self._pinyin_set: Set[str] = set()
        self._char_dict: Dict[str, List[str]] = {}  # pinyin -> [char]
        self._word_dict: Dict[str, List[str]] = {}  # pinyin -> [word]
        self._freq: Dict[str, float] = {}           # word/char -> freq
        
        # 用户层
        self._user_char_dict: Dict[str, List[str]] = {}
        self._user_word_dict: Dict[str, List[str]] = {}
        self._user_freq: Dict[str, float] = {}
        
        self._load_all()
    
    def _get_path(self, directory: str, filename: str) -> str:
        return os.path.join(directory, filename)
    
    def _load_json_safe(self, directory: str, filename: str) -> Dict[str, Any]:
        path = self._get_path(directory, filename)
        if os.path.exists(path):
            return load_json(path)
        return {}
    
    def _load_all(self):
        """加载所有词库（新格式）"""
        # 加载基础层
        self._char_dict = self._load_json_safe(self.base_dir, 'pinyin2char.json')
        self._word_dict = self._load_json_safe(self.base_dir, 'pinyin2word.json')
        self._freq = self._load_json_safe(self.base_dir, 'freq.json')
        
        # 构建拼音集合
        self._pinyin_set = set(self._char_dict.keys()) | set(self._word_dict.keys())
        
        # 加载用户层（如有）
        if self.user_dir and os.path.isdir(self.user_dir):
            self._user_char_dict = self._load_json_safe(self.user_dir, 'pinyin2char.json')
            self._user_word_dict = self._load_json_safe(self.user_dir, 'pinyin2word.json')
            self._user_freq = self._load_json_safe(self.user_dir, 'freq.json')
            
            # 用户拼音也加入
            if self._user_char_dict:
                self._pinyin_set.update(self._user_char_dict.keys())
            if self._user_word_dict:
                self._pinyin_set.update(self._user_word_dict.keys())
    
    def reload(self):
        """热重载词库"""
        self._load_all()
    
    def is_valid_pinyin(self, pinyin: str) -> bool:
        """判断是否为合法拼音音节"""
        normalized = PinyinUtils.normalize_pinyin(pinyin)
        return normalized in self._pinyin_set
    
    def get_all_pinyin(self) -> List[str]:
        """获取所有合法拼音"""
        return sorted(self._pinyin_set)
    
    def _get_merged_freq(self, text: str) -> float:
        """获取合并后的频次（用户层优先）"""
        user_freq = self._user_freq.get(text, 0.0)
        base_freq = self._freq.get(text, 0.0)
        
        if user_freq > 0:
            return user_freq * self.user_boost
        return base_freq
    
    def get_chars(self, pinyin: str, limit: int = 50) -> List[str]:
        """
        拼音 → 单字列表（已按频率排序）
        
        注意：新词典格式已经预先排序，这里直接合并即可
        """
        base, _ = PinyinUtils.extract_tone(pinyin)
        
        # 用户层优先
        user_chars = self._user_char_dict.get(base, [])
        base_chars = self._char_dict.get(base, [])
        
        # 简单合并（用户词优先）
        result = list(user_chars)
        for char in base_chars:
            if char not in user_chars:
                result.append(char)
        
        return result[:limit]
    
    def get_words(self, pinyin_key: str, limit: int = 50) -> List[str]:
        """
        拼音序列 → 词列表（已按频率排序）
        
        pinyin_key: 空格分隔的拼音序列，如 "ni hao"
        注意：新词典格式已经预先排序
        """
        # 归一化
        syllables = pinyin_key.lower().split()
        normalized_key = ' '.join(PinyinUtils.normalize_pinyin(s) for s in syllables)
        
        # 用户层优先
        user_words = self._user_word_dict.get(normalized_key, [])
        base_words = self._word_dict.get(normalized_key, [])
        
        # 简单合并（用户词优先）
        result = list(user_words)
        for word in base_words:
            if word not in user_words:
                result.append(word)
        
        return result[:limit]
    
    def get_char_freq(self, char: str) -> float:
        """获取字频"""
        return self._get_merged_freq(char)
    
    def get_word_freq(self, word: str) -> float:
        """获取词频"""
        return self._get_merged_freq(word)
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'pinyin_count': len(self._pinyin_set),
            'base_char_count': sum(len(v) for v in self._char_dict.values()),
            'base_word_count': sum(len(v) for v in self._word_dict.values()),
            'user_char_count': sum(len(v) for v in self._user_char_dict.values()),
            'user_word_count': sum(len(v) for v in self._user_word_dict.values()),
            'has_user_layer': bool(self._user_char_dict or self._user_word_dict),
        }


# 兼容别名
DictionaryService = DictionaryServiceV2


# 单例
_dict_service: Optional[DictionaryServiceV2] = None


def get_dict_service(
    base_dir: Optional[str] = None,
    user_dir: Optional[str] = None,
) -> DictionaryServiceV2:
    """获取字典服务单例"""
    global _dict_service
    if _dict_service is None:
        _dict_service = DictionaryServiceV2(base_dir=base_dir, user_dir=user_dir)
    return _dict_service


def reset_dict_service():
    """重置字典服务单例"""
    global _dict_service
    _dict_service = None
