# -*- coding: utf-8 -*-
"""
Prompt 模板

为拼音输入法场景定制的提示词模板。
针对 Qwen3 优化。
"""

from typing import List, Optional, Dict


# ============================================================
# 系统提示词
# ============================================================

SYSTEM_PINYIN_CONVERTER = """你是一个高精度拼音输入法引擎。你的任务是将拼音序列转换为最合适的中文文本。

规则：
1. 只输出转换后的中文文本，不要输出任何解释、标点说明或额外内容
2. 根据上下文选择最合理的汉字/词语
3. 优先选择常用词和通顺的表达
4. 如果拼音可以组成成语、专有名词或常见短语，优先使用
5. 保持语义连贯性"""

SYSTEM_PINYIN_CONVERTER_WITH_CANDIDATES = """你是一个高精度拼音输入法引擎。你的任务是将拼音序列转换为中文文本，并提供多个候选。

规则：
1. 提供最多 {top_k} 个候选结果，每行一个
2. 按可能性从高到低排列
3. 只输出中文候选，不要编号、不要解释
4. 每个候选独占一行
5. 优先选择常用词和通顺的表达"""

SYSTEM_CHAT = """你是 PinHan 智能拼音输入法的 AI 助手。你可以：
1. 将拼音转换为中文
2. 回答关于中文输入、汉字、词语的问题
3. 提供写作建议和文本润色

请用简洁、准确的中文回答。"""

SYSTEM_RERANKER = """你是一个中文候选排序专家。给定拼音和一组候选汉字/词语，根据上下文和常见用法重新排序。

输出格式：每行一个候选，按最佳到最差排列。只输出候选文本，不要编号或解释。"""


# ============================================================
# Prompt 构建器
# ============================================================

class PromptBuilder:
    """提示词构建器"""

    @staticmethod
    def build_convert_prompt(
        pinyin_segments: List[str],
        context: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """
        构建拼音转换 prompt

        Args:
            pinyin_segments: 拼音切分列表，如 ['ni', 'hao']
            context: 前文上下文

        Returns:
            消息列表
        """
        messages = [
            {"role": "system", "content": SYSTEM_PINYIN_CONVERTER}
        ]

        pinyin_str = " ".join(pinyin_segments)

        if context:
            user_content = f"上下文：{context}\n拼音：{pinyin_str}"
        else:
            user_content = f"拼音：{pinyin_str}"

        messages.append({"role": "user", "content": user_content})
        return messages

    @staticmethod
    def build_convert_candidates_prompt(
        pinyin_segments: List[str],
        top_k: int = 5,
        context: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """
        构建多候选转换 prompt

        Args:
            pinyin_segments: 拼音切分列表
            top_k: 候选数量
            context: 上下文

        Returns:
            消息列表
        """
        system = SYSTEM_PINYIN_CONVERTER_WITH_CANDIDATES.format(top_k=top_k)
        messages = [{"role": "system", "content": system}]

        pinyin_str = " ".join(pinyin_segments)

        if context:
            user_content = f"上下文：{context}\n拼音：{pinyin_str}"
        else:
            user_content = f"拼音：{pinyin_str}"

        messages.append({"role": "user", "content": user_content})
        return messages

    @staticmethod
    def build_raw_convert_prompt(
        raw_pinyin: str,
        context: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """
        构建原始拼音转换 prompt（不依赖切分）

        直接将连写拼音交给 LLM 处理，利用 LLM 的语言能力
        自动完成切分 + 转换。

        Args:
            raw_pinyin: 原始拼音输入（可能是连写）
            context: 上下文

        Returns:
            消息列表
        """
        messages = [
            {"role": "system", "content": SYSTEM_PINYIN_CONVERTER}
        ]

        if context:
            user_content = f"上下文：{context}\n拼音：{raw_pinyin}"
        else:
            user_content = f"拼音：{raw_pinyin}"

        messages.append({"role": "user", "content": user_content})
        return messages

    @staticmethod
    def build_rerank_prompt(
        pinyin_str: str,
        candidates: List[str],
        context: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """
        构建候选重排序 prompt

        Args:
            pinyin_str: 拼音字符串
            candidates: 当前候选列表
            context: 上下文

        Returns:
            消息列表
        """
        messages = [
            {"role": "system", "content": SYSTEM_RERANKER}
        ]

        candidates_text = "\n".join(candidates)

        if context:
            user_content = (
                f"上下文：{context}\n"
                f"拼音：{pinyin_str}\n"
                f"候选：\n{candidates_text}"
            )
        else:
            user_content = (
                f"拼音：{pinyin_str}\n"
                f"候选：\n{candidates_text}"
            )

        messages.append({"role": "user", "content": user_content})
        return messages

    @staticmethod
    def build_chat_prompt(
        user_message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        """
        构建聊天 prompt

        Args:
            user_message: 用户消息
            history: 对话历史

        Returns:
            消息列表
        """
        messages = [
            {"role": "system", "content": SYSTEM_CHAT}
        ]

        if history:
            messages.extend(history)

        messages.append({"role": "user", "content": user_message})
        return messages
