# -*- coding: utf-8 -*-
"""
LLM 服务

加载并管理大语言模型，提供推理接口。
支持 Qwen3 系列模型（AWQ 量化）。

使用方式：
    service = LLMService(LLMConfig(model_name_or_path="Qwen/Qwen3-8B-AWQ"))
    service.load()
    result = service.generate("你是拼音输入法，请将拼音转为中文：ni hao")
"""

import logging
import time
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Generator

import torch

logger = logging.getLogger(__name__)


@dataclass
class LLMConfig:
    """LLM 配置"""
    # 模型路径（ModelScope 模型 ID 或本地路径）
    model_name_or_path: str = "Qwen/Qwen3-8B-AWQ"

    # 推理参数（遵循 Qwen3 最佳实践）
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    max_new_tokens: int = 512          # 拼音转换不需要太长
    repetition_penalty: float = 1.05

    # 设备
    device_map: str = "auto"
    torch_dtype: str = "auto"          # 自动选择精度

    # 是否使用 ModelScope 加载
    use_modelscope: bool = True

    # 思考模式 (Qwen3 支持 enable_thinking)
    enable_thinking: bool = False      # 输入法场景关闭思考以加速


@dataclass
class LLMResponse:
    """LLM 响应"""
    text: str = ""                     # 生成的文本
    thinking: str = ""                 # 思考过程（如果启用）
    tokens_generated: int = 0          # 生成的 token 数
    latency_ms: float = 0.0           # 推理耗时
    metadata: Dict[str, Any] = field(default_factory=dict)


class LLMService:
    """
    LLM 服务

    职责：
    1. 加载 / 卸载模型
    2. 文本生成（单次 & 流式）
    3. 拼音转换专用接口
    """

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self.model = None
        self.tokenizer = None
        self._loaded = False

        # 统计
        self.stats = {
            'total_requests': 0,
            'total_tokens': 0,
            'avg_latency_ms': 0.0,
        }

    # ----------------------------------------------------------
    # 模型生命周期
    # ----------------------------------------------------------

    def load(self) -> None:
        """加载模型和 tokenizer"""
        if self._loaded:
            logger.info("模型已加载，跳过重复加载")
            return

        model_to_load = self.config.model_name_or_path
        logger.info(f"正在加载模型: {model_to_load}")

        try:
            self._load_model(model_to_load)
            return
        except Exception as e:
            error_text = str(e)
            logger.error(f"模型加载失败: {e}", exc_info=True)

            # AWQ 常见缺失依赖：gptqmodel
            is_awq = "awq" in model_to_load.lower()
            need_gptq = "gptqmodel" in error_text.lower()
            if not (is_awq and need_gptq):
                raise

            fallback_models = self._get_awq_fallback_models()
            if not fallback_models:
                raise

            logger.warning(
                "检测到 AWQ 依赖缺失（gptqmodel），将自动回退到非 AWQ 模型尝试加载。"
            )

            for fallback in fallback_models:
                try:
                    logger.info(f"尝试回退模型: {fallback}")
                    self._load_model(fallback)
                    self.config.model_name_or_path = fallback
                    logger.warning(f"已回退至模型: {fallback}")
                    return
                except Exception as fallback_error:
                    logger.error(
                        f"回退模型加载失败: {fallback} | {fallback_error}",
                        exc_info=True,
                    )

            raise

    def _load_model(self, model_name_or_path: str) -> None:
        """实际加载模型的内部方法"""
        start = time.perf_counter()

        if self.config.use_modelscope:
            from modelscope import AutoModelForCausalLM, AutoTokenizer
            logger.info("使用 ModelScope 加载模型")
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            logger.info("使用 HuggingFace Transformers 加载模型")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=self.config.torch_dtype,
            device_map=self.config.device_map,
            trust_remote_code=True,
        )

        self.model.eval()
        self._loaded = True

        elapsed = (time.perf_counter() - start) * 1000
        logger.info(
            f"模型加载完成 | 耗时: {elapsed:.0f}ms | "
            f"设备: {next(self.model.parameters()).device}"
        )

    def _get_awq_fallback_models(self) -> List[str]:
        """AWQ 模型依赖缺失时的回退候选列表"""
        candidates: List[str] = []

        env_fallback = os.environ.get("PINHAN_LLM_FALLBACK_MODEL")
        if env_fallback:
            candidates.append(env_fallback)

        local_4b = Path.home() / ".cache" / "modelscope" / "hub" / "models" / "Qwen" / "Qwen3-4B-Instruct-2507"
        if local_4b.exists():
            candidates.append(str(local_4b))

        local_1_7b = Path.home() / ".cache" / "modelscope" / "hub" / "models" / "Qwen" / "Qwen3-1___7B"
        if local_1_7b.exists():
            candidates.append(str(local_1_7b))

        candidates.extend([
            "Qwen/Qwen3-4B-Instruct-2507",
            "Qwen/Qwen3-1.7B",
        ])

        # 去重并排除当前模型
        unique: List[str] = []
        current = self.config.model_name_or_path
        for name in candidates:
            if name and name != current and name not in unique:
                unique.append(name)
        return unique

    def unload(self) -> None:
        """卸载模型，释放显存"""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        self._loaded = False

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("模型已卸载，显存已释放")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ----------------------------------------------------------
    # 文本生成
    # ----------------------------------------------------------

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> LLMResponse:
        """
        基于消息列表生成文本

        Args:
            messages: OpenAI 格式消息列表
                [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
            max_new_tokens: 最大生成长度（覆盖默认值）
            temperature: 温度（覆盖默认值）
            top_p: top_p（覆盖默认值）
            top_k: top_k（覆盖默认值）

        Returns:
            LLMResponse
        """
        if not self._loaded:
            raise RuntimeError("模型未加载，请先调用 load()")

        start = time.perf_counter()

        # 构建模型输入
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.config.enable_thinking,
        )
        model_inputs = self.tokenizer(
            [text], return_tensors="pt"
        ).to(self.model.device)

        # 生成参数
        gen_kwargs = {
            "max_new_tokens": max_new_tokens or self.config.max_new_tokens,
            "temperature": temperature or self.config.temperature,
            "top_p": top_p or self.config.top_p,
            "top_k": top_k or self.config.top_k,
            "do_sample": True,
        }

        # 推理
        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                **gen_kwargs,
            )

        # 解码 —— 只取新生成的部分
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

        # 处理思考模式
        thinking_text = ""
        content_text = ""

        if self.config.enable_thinking:
            # Qwen3 思考模式：<think>...</think> 之后是正文
            full_output = self.tokenizer.decode(output_ids, skip_special_tokens=False)
            if "<think>" in full_output and "</think>" in full_output:
                think_start = full_output.index("<think>") + len("<think>")
                think_end = full_output.index("</think>")
                thinking_text = full_output[think_start:think_end].strip()
                content_text = full_output[think_end + len("</think>"):].strip()
                # 移除残留的特殊 token
                for tok in ["<|im_end|>", "<|endoftext|>"]:
                    content_text = content_text.replace(tok, "")
                content_text = content_text.strip()
            else:
                content_text = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        else:
            content_text = self.tokenizer.decode(output_ids, skip_special_tokens=True)

        latency = (time.perf_counter() - start) * 1000
        tokens_generated = len(output_ids)

        # 更新统计
        self.stats['total_requests'] += 1
        self.stats['total_tokens'] += tokens_generated
        n = self.stats['total_requests']
        self.stats['avg_latency_ms'] = (
            self.stats['avg_latency_ms'] * (n - 1) + latency
        ) / n

        return LLMResponse(
            text=content_text,
            thinking=thinking_text,
            tokens_generated=tokens_generated,
            latency_ms=latency,
        )

    def generate_stream(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: Optional[int] = None,
    ) -> Generator[str, None, None]:
        """
        流式生成文本（逐 token 输出）

        Args:
            messages: 消息列表
            max_new_tokens: 最大生成长度

        Yields:
            每次生成的文本片段
        """
        if not self._loaded:
            raise RuntimeError("模型未加载，请先调用 load()")

        from transformers import TextIteratorStreamer
        from threading import Thread

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.config.enable_thinking,
        )
        model_inputs = self.tokenizer(
            [text], return_tensors="pt"
        ).to(self.model.device)

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        gen_kwargs = {
            **model_inputs,
            "max_new_tokens": max_new_tokens or self.config.max_new_tokens,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "top_k": self.config.top_k,
            "do_sample": True,
            "streamer": streamer,
        }

        thread = Thread(target=self.model.generate, kwargs=gen_kwargs)
        thread.start()

        for text_chunk in streamer:
            yield text_chunk

        thread.join()

    # ----------------------------------------------------------
    # 便捷方法
    # ----------------------------------------------------------

    def quick_generate(self, prompt: str, system: str = "") -> str:
        """
        快捷生成（单轮对话）

        Args:
            prompt: 用户输入
            system: 系统提示（可选）

        Returns:
            生成的文本
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = self.generate(messages, max_new_tokens=256)
        return response.text

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self.stats,
            'model': self.config.model_name_or_path,
            'loaded': self._loaded,
            'device': str(next(self.model.parameters()).device) if self._loaded else 'N/A',
        }
