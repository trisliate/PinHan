# -*- coding: utf-8 -*-
"""
IME 引擎

输入法核心引擎，整合所有模块。
支持两种模式：
1. 词典模式（dict）：传统词典查找，速度快
2. LLM 模式（llm）：以大语言模型为核心，效果优
"""

import re
import logging
from typing import List, Optional, Dict, Any, cast
from dataclasses import dataclass, field

from pinhan.core.candidate import Candidate

logger = logging.getLogger(__name__)


@dataclass
class EngineConfig:
    """引擎配置"""
    top_k: int = 10
    cache_size: int = 2000

    use_correction: bool = True
    use_context: bool = True
    use_lm: bool = True

    lm_model_name: str = "Qwen/Qwen3-8B-AWQ"
    lm_use_modelscope: bool = True
    lm_temperature: float = 0.7
    lm_top_p: float = 0.8
    lm_top_k: int = 20
    lm_max_tokens: int = 512
    lm_enable_thinking: bool = False
    lm_candidates_mode: bool = True

    min_score: float = 0.1
    correction_threshold: float = 0.7


@dataclass
class EngineOutput:
    """引擎输出"""
    raw_input: str = ""
    pinyin_segments: List[str] = field(default_factory=lambda: cast(List[str], []))
    candidates: List[Candidate] = field(default_factory=lambda: cast(List[Candidate], []))
    corrected: bool = False
    metadata: Dict[str, Any] = field(default_factory=lambda: cast(Dict[str, Any], {}))


class LRUCache:
    """简单的 LRU 缓存"""

    def __init__(self, capacity: int = 1000):
        self.capacity = capacity
        self.cache: Dict[str, EngineOutput] = {}
        self.order: List[str] = []
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[EngineOutput]:
        if key in self.cache:
            self.hits += 1
            self.order.remove(key)
            self.order.append(key)
            return self.cache[key]
        self.misses += 1
        return None

    def put(self, key: str, value: EngineOutput) -> None:
        if key in self.cache:
            self.order.remove(key)
        elif len(self.cache) >= self.capacity:
            oldest = self.order.pop(0)
            del self.cache[oldest]
        self.cache[key] = value
        self.order.append(key)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def clear(self) -> None:
        self.cache.clear()
        self.order.clear()
        self.hits = 0
        self.misses = 0


class _DummyDictService:
    """空词典服务（用于测试）"""

    def get_chars(self, pinyin: str, limit: int = 50) -> List[str]:
        return []

    def get_words(self, pinyin_key: str, limit: int = 50) -> List[str]:
        return []

    def get_char_freq(self, char: str) -> float:
        return 0.0

    def get_word_freq(self, word: str) -> float:
        return 0.0


class IMEEngine:
    """输入法引擎"""

    def __init__(
        self,
        config: Optional[EngineConfig] = None,
        dict_dir: Optional[str] = None,
    ):
        self.config = config or EngineConfig()
        self.dict_dir = dict_dir

        self._segmenter: Any = None
        self._corrector: Any = None
        self._candidate_gen: Any = None
        self._context: Any = None
        self._dict_service: Any = None
        self._llm_service: Any = None

        self._cache = LRUCache(self.config.cache_size)

        self.stats: Dict[str, int] = {
            'total_queries': 0,
            'cache_hits': 0,
            'corrections': 0,
            'llm_queries': 0,
            'dict_queries': 0,
        }

        self._initialized = False

    def initialize(self) -> None:
        if self._initialized:
            return

        logger.info("正在初始化 IME 引擎...")

        from pinhan.pinyin import PinyinSegmenter, PinyinCorrector
        self._segmenter = PinyinSegmenter()
        if self.config.use_correction:
            self._corrector = PinyinCorrector()

        if self.dict_dir:
            from pinhan.dicts.service_v2 import DictionaryServiceV2
            self._dict_service = DictionaryServiceV2(self.dict_dir)
        else:
            logger.warning("未指定词典目录，使用空词典")
            self._dict_service = _DummyDictService()

        from pinhan.core.candidate import CandidateGenerator
        self._candidate_gen = CandidateGenerator(self._dict_service)

        if self.config.use_context:
            from pinhan.core.context import ContextManager
            self._context = ContextManager()

        if self.config.use_lm:
            self._init_llm()

        self._initialized = True
        mode = "LLM" if self._llm_service and self._llm_service.is_loaded else "词典"
        logger.info(f"IME 引擎初始化完成 | 模式: {mode}")

    def _init_llm(self) -> None:
        try:
            from pinhan.llm import LLMService, LLMConfig

            llm_config = LLMConfig(
                model_name_or_path=self.config.lm_model_name,
                use_modelscope=self.config.lm_use_modelscope,
                temperature=self.config.lm_temperature,
                top_p=self.config.lm_top_p,
                top_k=self.config.lm_top_k,
                max_new_tokens=self.config.lm_max_tokens,
                enable_thinking=self.config.lm_enable_thinking,
            )

            self._llm_service = LLMService(llm_config)
            self._llm_service.load()
            logger.info(f"LLM 服务初始化成功: {self.config.lm_model_name}")
        except Exception as e:
            logger.error(f"LLM 服务初始化失败，将使用词典模式: {e}")
            self._llm_service = None

    def process(self, pinyin_input: str) -> EngineOutput:
        if not self._initialized:
            self.initialize()

        self.stats['total_queries'] += 1

        pinyin_input = pinyin_input.lower().strip()
        pinyin_input = re.sub(r'[^a-z]', '', pinyin_input)
        if not pinyin_input:
            return EngineOutput()

        cached = self._cache.get(pinyin_input)
        if cached is not None:
            self.stats['cache_hits'] += 1
            return cached

        segment_result = self._segmenter.segment_best(pinyin_input)
        if not segment_result:
            return self._handle_segment_failure(pinyin_input)

        segments: List[str] = segment_result.segments
        corrected = False

        if self.config.use_correction and segment_result.ambiguous:
            corrected_segments = self._try_correction(segments)
            if corrected_segments:
                segments = corrected_segments
                corrected = True
                self.stats['corrections'] += 1

        llm_candidates: List[Candidate] = []
        if self._llm_service and self._llm_service.is_loaded:
            llm_candidates = self._generate_llm_candidates(segments)
            self.stats['llm_queries'] += 1

        context_words: Optional[List[str]] = None
        if self.config.use_context and self._context:
            context_words = self._context.get_recent_words()

        dict_candidates: List[Candidate] = self._candidate_gen.generate(
            segments,
            top_k=self.config.top_k,
            context=context_words,
        )
        self.stats['dict_queries'] += 1

        candidates = self._merge_candidates(llm_candidates, dict_candidates)

        if self.config.use_context and self._context and candidates:
            candidates = self._rerank_by_context(pinyin_input, candidates)

        candidates = [c for c in candidates if c.score >= self.config.min_score]

        output = EngineOutput(
            raw_input=pinyin_input,
            pinyin_segments=segments,
            candidates=candidates,
            corrected=corrected,
            metadata={
                'segment_score': segment_result.score,
                'ambiguous': segment_result.ambiguous,
                'llm_used': bool(llm_candidates),
            },
        )

        self._cache.put(pinyin_input, output)
        return output

    def _generate_llm_candidates(self, segments: List[str]) -> List[Candidate]:
        from pinhan.llm.prompts import PromptBuilder

        try:
            context_text: Optional[str] = None
            if self._context:
                context_text = self._context.get_context_text(max_chars=50)

            if self.config.lm_candidates_mode:
                messages = PromptBuilder.build_convert_candidates_prompt(
                    pinyin_segments=segments,
                    top_k=self.config.top_k,
                    context=context_text,
                )
            else:
                messages = PromptBuilder.build_convert_prompt(
                    pinyin_segments=segments,
                    context=context_text,
                )

            response = self._llm_service.generate(
                messages,
                max_new_tokens=self.config.lm_max_tokens,
            )

            if not response.text.strip():
                return []

            candidates: List[Candidate] = []
            pinyin_str = " ".join(segments)

            if self.config.lm_candidates_mode:
                lines = [
                    line.strip()
                    for line in response.text.strip().split("\n")
                    if line.strip()
                ]
                for i, line in enumerate(lines):
                    clean = re.sub(r'^[\d]+[.、)\]]\s*', '', line).strip()
                    if clean:
                        candidates.append(Candidate(
                            text=clean,
                            pinyin=pinyin_str,
                            score=1.0 - i * 0.05,
                            freq=0.0,
                            source='llm',
                        ))
            else:
                candidates.append(Candidate(
                    text=response.text.strip(),
                    pinyin=pinyin_str,
                    score=1.0,
                    freq=0.0,
                    source='llm',
                ))

            return candidates

        except Exception as e:
            logger.warning(f"LLM 生成候选失败: {e}")
            return []

    def _merge_candidates(
        self,
        llm_candidates: List[Candidate],
        dict_candidates: List[Candidate],
    ) -> List[Candidate]:
        seen_texts: set[str] = set()
        merged: List[Candidate] = []

        for candidate in llm_candidates:
            if candidate.text not in seen_texts:
                seen_texts.add(candidate.text)
                merged.append(candidate)

        for candidate in dict_candidates:
            if candidate.text not in seen_texts:
                candidate.score = candidate.score * 0.8
                seen_texts.add(candidate.text)
                merged.append(candidate)

        return merged

    def process_with_llm_direct(self, raw_pinyin: str) -> EngineOutput:
        if not self._initialized:
            self.initialize()

        if not self._llm_service or not self._llm_service.is_loaded:
            return self.process(raw_pinyin)

        from pinhan.llm.prompts import PromptBuilder

        self.stats['total_queries'] += 1
        self.stats['llm_queries'] += 1

        context_text: Optional[str] = None
        if self._context:
            context_text = self._context.get_context_text(max_chars=50)

        messages = PromptBuilder.build_raw_convert_prompt(
            raw_pinyin=raw_pinyin,
            context=context_text,
        )

        try:
            response = self._llm_service.generate(messages)
            candidates: List[Candidate] = []
            lines = [line.strip() for line in response.text.strip().split("\n") if line.strip()]
            for i, line in enumerate(lines):
                clean = re.sub(r'^[\d]+[.、)\]]\s*', '', line).strip()
                if clean:
                    candidates.append(Candidate(
                        text=clean,
                        pinyin=raw_pinyin,
                        score=1.0 - i * 0.05,
                        freq=0.0,
                        source='llm_direct',
                    ))

            return EngineOutput(
                raw_input=raw_pinyin,
                pinyin_segments=[raw_pinyin],
                candidates=candidates,
                corrected=False,
                metadata={
                    'llm_used': True,
                    'llm_latency_ms': response.latency_ms,
                    'llm_tokens': response.tokens_generated,
                },
            )
        except Exception as e:
            logger.error(f"LLM 直接处理失败: {e}")
            return self.process(raw_pinyin)

    def chat(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        if not self._initialized:
            self.initialize()

        if not self._llm_service or not self._llm_service.is_loaded:
            return "LLM 未加载，无法使用对话功能。"

        from pinhan.llm.prompts import PromptBuilder
        messages = PromptBuilder.build_chat_prompt(message, history)
        response = self._llm_service.generate(messages, max_new_tokens=2048)
        return response.text

    def is_llm_loaded(self) -> bool:
        """是否已加载 LLM（公开方法，供 API 层调用）"""
        return bool(self._llm_service and self._llm_service.is_loaded)

    def chat_stream(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ):
        """流式对话（公开方法，供 API 层调用）"""
        if not self._initialized:
            self.initialize()
        if not self.is_llm_loaded():
            return None

        from pinhan.llm.prompts import PromptBuilder
        messages = PromptBuilder.build_chat_prompt(message, history)
        return self._llm_service.generate_stream(messages)

    def shutdown(self) -> None:
        """释放引擎资源（公开方法，供 API 生命周期调用）"""
        if self._llm_service and self._llm_service.is_loaded:
            self._llm_service.unload()

    def _handle_segment_failure(self, pinyin_input: str) -> EngineOutput:
        if not self.config.use_correction or not self._corrector:
            return EngineOutput(raw_input=pinyin_input)

        corrections = self._corrector.correct(pinyin_input, top_k=3)

        for correction in corrections:
            segment_result = self._segmenter.segment_best(correction.pinyin)
            if segment_result:
                candidates: List[Candidate] = self._candidate_gen.generate(
                    segment_result.segments,
                    top_k=self.config.top_k,
                )
                if candidates:
                    return EngineOutput(
                        raw_input=pinyin_input,
                        pinyin_segments=segment_result.segments,
                        candidates=candidates,
                        corrected=True,
                        metadata={'correction': correction.pinyin},
                    )

        return EngineOutput(raw_input=pinyin_input)

    def _try_correction(self, segments: List[str]) -> Optional[List[str]]:
        if not self._corrector:
            return None

        corrected_segments: List[str] = []
        any_correction = False

        for seg in segments:
            corrections = self._corrector.correct(seg, top_k=1)
            if corrections and corrections[0].score > self.config.correction_threshold:
                if corrections[0].pinyin != seg:
                    corrected_segments.append(corrections[0].pinyin)
                    any_correction = True
                else:
                    corrected_segments.append(seg)
            else:
                corrected_segments.append(seg)

        return corrected_segments if any_correction else None

    def _rerank_by_context(
        self,
        pinyin: str,
        candidates: List[Candidate],
    ) -> List[Candidate]:
        if not self._context:
            return candidates

        for candidate in candidates:
            pref_score = self._context.get_preference_score(pinyin, candidate.text)
            candidate.score = candidate.score * 0.7 + pref_score * 0.3

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates

    def select(self, pinyin: str, selected_text: str, position: int = 0) -> None:
        if self._context:
            self._context.record_selection(pinyin, selected_text, position)
            self._context.commit(selected_text)

    def reset_context(self) -> None:
        if self._context:
            self._context.clear_session()

    def get_stats(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            **self.stats,
            'cache_hit_rate': self._cache.hit_rate,
            'cache_size': len(self._cache.cache),
            'mode': 'llm' if (self._llm_service and self._llm_service.is_loaded) else 'dict',
        }
        if self._llm_service and self._llm_service.is_loaded:
            result['llm'] = self._llm_service.get_stats()
        return result
