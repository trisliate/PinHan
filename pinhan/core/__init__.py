# -*- coding: utf-8 -*-
"""
核心模块

包含：
- IME引擎 (Engine)
- 候选生成器 (Candidate)
- 上下文管理 (Context)
"""

from .engine import IMEEngine, EngineConfig
from .candidate import CandidateGenerator, Candidate
from .context import ContextManager

__all__ = [
    'IMEEngine',
    'EngineConfig',
    'CandidateGenerator',
    'Candidate',
    'ContextManager',
]
