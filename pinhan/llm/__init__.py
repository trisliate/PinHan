# -*- coding: utf-8 -*-
"""
LLM 模块

以大语言模型为核心的拼音转换引擎
支持 Qwen3-8B-AWQ 等模型
"""

from .service import LLMService, LLMConfig
from .prompts import PromptBuilder

__all__ = [
    'LLMService',
    'LLMConfig',
    'PromptBuilder',
]
