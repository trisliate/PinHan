# -*- coding: utf-8 -*-
"""
上下文管理器

管理输入会话的上下文状态，支持：
1. 历史输入记录
2. 上下文感知候选排序
3. 用户偏好学习
"""

from typing import List, Optional, Deque, Dict
from dataclasses import dataclass, field
from collections import deque
import time


@dataclass
class InputEvent:
    """输入事件"""
    pinyin: str                    # 输入的拼音
    selected: str                  # 用户选择的候选
    timestamp: float               # 时间戳
    position: int = 0              # 候选位置（用于学习）
    
    
@dataclass
class SessionContext:
    """会话上下文"""
    committed_text: str = ""       # 已提交的文本
    pending_pinyin: str = ""       # 待转换的拼音
    history: Deque[InputEvent] = field(default_factory=lambda: deque(maxlen=50))


class ContextManager:
    """
    上下文管理器
    
    维护输入会话状态，提供上下文信息用于候选排序
    """
    
    def __init__(self, window_size: int = 10):
        """
        初始化
        
        Args:
            window_size: 上下文窗口大小（考虑最近多少个输入）
        """
        self.window_size = window_size
        self.session = SessionContext()
        
        # 用户偏好统计（pinyin -> {text: count}）
        self._user_prefs: Dict[str, Dict[str, int]] = {}
    
    def get_context_text(self, max_chars: int = 20) -> str:
        """
        获取上下文文本
        
        Args:
            max_chars: 最大字符数
            
        Returns:
            最近已提交的文本（用于语言模型评分）
        """
        return self.session.committed_text[-max_chars:]
    
    def get_recent_words(self, n: int = 5) -> List[str]:
        """获取最近选择的词"""
        events = list(self.session.history)[-n:]
        return [e.selected for e in events]
    
    def record_selection(
        self,
        pinyin: str,
        selected: str,
        position: int = 0
    ) -> None:
        """
        记录用户选择
        
        Args:
            pinyin: 输入的拼音
            selected: 用户选择的候选
            position: 候选在列表中的位置
        """
        event = InputEvent(
            pinyin=pinyin,
            selected=selected,
            timestamp=time.time(),
            position=position
        )
        self.session.history.append(event)
        
        # 更新用户偏好
        if pinyin not in self._user_prefs:
            self._user_prefs[pinyin] = {}
        prefs = self._user_prefs[pinyin]
        prefs[selected] = prefs.get(selected, 0) + 1
    
    def commit(self, text: str) -> None:
        """
        提交文本到上下文
        
        Args:
            text: 已确认的文本
        """
        self.session.committed_text += text
        
        # 限制上下文长度
        if len(self.session.committed_text) > 500:
            self.session.committed_text = self.session.committed_text[-200:]
    
    def get_user_preference(self, pinyin: str) -> Optional[str]:
        """
        获取用户对该拼音的偏好选择
        
        Args:
            pinyin: 拼音
            
        Returns:
            最常选择的候选，如果没有记录返回 None
        """
        if pinyin not in self._user_prefs:
            return None
        
        prefs = self._user_prefs[pinyin]
        if not prefs:
            return None
        
        return max(prefs.items(), key=lambda x: x[1])[0]
    
    def get_preference_score(self, pinyin: str, text: str) -> float:
        """
        获取用户偏好得分
        
        Args:
            pinyin: 拼音
            text: 候选文本
            
        Returns:
            偏好得分 0-1
        """
        if pinyin not in self._user_prefs:
            return 0.0
        
        prefs = self._user_prefs[pinyin]
        if text not in prefs:
            return 0.0
        
        total = sum(prefs.values())
        if total == 0:
            return 0.0
        
        return prefs[text] / total
    
    def clear_session(self) -> None:
        """清空当前会话"""
        self.session = SessionContext()
    
    def clear_all(self) -> None:
        """清空所有数据（包括用户偏好）"""
        self.session = SessionContext()
        self._user_prefs.clear()
