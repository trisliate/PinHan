# -*- coding: utf-8 -*-
# pyright: reportUnusedFunction=false
"""
FastAPI 服务器

提供输入法 API 接口，以 LLM 为核心
"""

import os
import time
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ============================================================
# 请求/响应模型
# ============================================================

class ConvertRequest(BaseModel):
    """转换请求"""
    pinyin: str = Field(..., description="拼音输入", min_length=1, max_length=400)
    top_k: int = Field(10, description="返回候选数量", ge=1, le=20)
    context: Optional[str] = Field(None, description="上下文文本")
    mode: str = Field("auto", description="转换模式: auto/llm/dict")


class CandidateItem(BaseModel):
    """候选项"""
    text: str
    pinyin: str
    score: float
    source: str = "dict"


class ConvertResponse(BaseModel):
    """转换响应"""
    success: bool
    pinyin_segments: List[str]
    candidates: List[CandidateItem]
    corrected: bool = False
    latency_ms: float
    mode: str = "dict"


class ChatRequest(BaseModel):
    """聊天请求"""
    message: str = Field(..., description="用户消息", min_length=1, max_length=2000)
    history: Optional[List[Dict[str, str]]] = Field(None, description="对话历史")
    stream: bool = Field(False, description="是否流式输出")


class ChatResponse(BaseModel):
    """聊天响应"""
    reply: str
    latency_ms: float


class SelectRequest(BaseModel):
    """选择请求"""
    pinyin: str
    selected: str
    position: int = 0


class StatusResponse(BaseModel):
    """状态响应"""
    status: str
    version: str
    mode: str
    stats: Dict[str, Any]


# ============================================================
# 全局引擎实例
# ============================================================

_engine = None


def _resolve_model_name() -> str:
    """解析模型路径：环境变量优先，其次自动探测本地 ModelScope 缓存。"""
    env_model = os.environ.get("PINHAN_LLM_MODEL")
    if env_model:
        return env_model

    default_local = Path.home() / ".cache" / "modelscope" / "hub" / "models" / "Qwen" / "Qwen3-8B-AWQ"
    if default_local.exists():
        return str(default_local)

    return "Qwen/Qwen3-8B-AWQ"


def get_engine():
    """获取引擎实例"""
    global _engine
    if _engine is None:
        raise HTTPException(status_code=503, detail="引擎未初始化")
    return _engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global _engine
    
    # 启动时初始化
    logger.info("正在初始化 IME 引擎（LLM 核心模式）...")
    
    from pinhan.core import IMEEngine, EngineConfig
    
    # 从环境变量或本地默认缓存读取 LLM 配置
    model_name = _resolve_model_name()
    use_lm = os.environ.get("PINHAN_USE_LLM", "true").lower() in ("true", "1", "yes")
    use_modelscope = os.environ.get("PINHAN_USE_MODELSCOPE", "true").lower() in ("true", "1", "yes")
    
    config = EngineConfig(
        top_k=20,
        use_correction=True,
        use_context=True,
        use_lm=use_lm,
        lm_model_name=model_name,
        lm_use_modelscope=use_modelscope,
        lm_temperature=0.7,
        lm_top_p=0.8,
        lm_top_k=20,
        lm_max_tokens=512,
        lm_enable_thinking=False,
        lm_candidates_mode=True,
    )
    _engine = IMEEngine(config=config, dict_dir="build/dict")
    _engine.initialize()
    
    mode = "LLM" if _engine.is_llm_loaded() else "词典"
    logger.info(f"IME 引擎初始化完成 | 模式: {mode}")
    
    yield
    
    # 关闭时清理
    logger.info("正在关闭 IME 引擎...")
    if _engine is not None:
        _engine.shutdown()
    _engine = None


# ============================================================
# FastAPI 应用
# ============================================================

def create_app() -> FastAPI:
    """创建 FastAPI 应用"""
    
    app = FastAPI(
        title="PinHan 拼音输入法",
        description="以 LLM 为核心的拼音输入法 Web API",
        version="3.0.0",
        lifespan=lifespan,
    )
    
    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # --------------------------------------------------------
    # 路由
    # --------------------------------------------------------
    
    @app.get("/")
    async def index():
        """服务入口"""
        return {"message": "PinHan API", "docs": "/docs"}
    
    @app.get("/api")
    async def root():
        """服务状态"""
        logger.info("📊 获取服务状态")
        engine = get_engine()
        stats = engine.get_stats()
        mode = stats.get('mode', 'dict')
        logger.info(f"✅ 状态正常 | 模式: {mode} | 统计: {stats}")
        return StatusResponse(
            status="running",
            version="3.0.0",
            mode=mode,
            stats=stats
        )
    
    @app.get("/health")
    async def health():
        """健康检查"""
        logger.debug("❤️  健康检查")
        return {"status": "ok"}
    
    @app.post("/convert", response_model=ConvertResponse)
    async def convert(request: ConvertRequest):
        """
        拼音转汉字
        
        主要 API 接口，支持三种模式：
        - auto: 自动选择（有 LLM 用 LLM，否则用词典）
        - llm: 强制使用 LLM（直接连写拼音交给 LLM）
        - dict: 强制使用词典
        """
        engine = get_engine()
        import re

        raw_pinyin = request.pinyin.strip()
        mode = request.mode or "auto"
        
        # ---- LLM 直接模式 -----
        if mode == "llm":
            start = time.perf_counter()
            output = engine.process_with_llm_direct(raw_pinyin)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            
            candidates = [
                CandidateItem(
                    text=c.text, pinyin=c.pinyin, score=c.score, source=c.source
                )
                for c in output.candidates[:request.top_k]
            ]
            
            logger.info(
                f"✅ LLM 直接转换 | 输入: '{raw_pinyin[:40]}' | "
                f"候选: {[c.text for c in candidates[:3]]} | 耗时: {latency_ms}ms"
            )
            
            return ConvertResponse(
                success=True,
                pinyin_segments=output.pinyin_segments,
                candidates=candidates,
                corrected=output.corrected,
                latency_ms=latency_ms,
                mode="llm",
            )
        
        # ---- 标准模式（auto / dict）----
        # 按标点符号分句，保留标点
        tokens = re.findall(r'[a-zA-Z]+|[^a-zA-Z]+', raw_pinyin)
        
        # 分离拼音片段和标点
        pinyin_parts: list[str] = []
        punctuation_after: list[str] = []  # 每个拼音片段后的标点
        
        current_punct = ""
        for token in tokens:
            if re.match(r'^[a-zA-Z]+$', token):
                # 拼音片段
                pinyin_parts.append(token)
                punctuation_after.append(current_punct)
                current_punct = ""
            else:
                # 标点/空格
                current_punct += token
        # 最后一个标点
        trailing_punct = current_punct
        
        if not pinyin_parts:
            raise HTTPException(status_code=400, detail="无有效拼音内容")

        # 按长度分块处理
        chunks: list[tuple[list[str], list[str]]] = []  # [(pinyin_list, punct_list), ...]
        buf_pinyin: list[str] = []
        buf_punct: list[str] = []
        buf_len = 0
        MAX_CHUNK = 60
        
        for i, p in enumerate(pinyin_parts):
            if buf_len + len(p) <= MAX_CHUNK:
                buf_pinyin.append(p)
                buf_punct.append(punctuation_after[i])
                buf_len += len(p)
            else:
                if buf_pinyin:
                    chunks.append((buf_pinyin, buf_punct))
                buf_pinyin = [p]
                buf_punct = [punctuation_after[i]]
                buf_len = len(p)
        if buf_pinyin:
            chunks.append((buf_pinyin, buf_punct))

        if len(raw_pinyin) > 120:
            logger.warning(f"⚠️  长文本输入: {len(raw_pinyin)} 字符，分成 {len(chunks)} 段处理")

        logger.info(f"🔤 转换请求: pinyin='{raw_pinyin[:40]}{'...' if len(raw_pinyin)>40 else ''}' top_k={request.top_k} chunks={len(chunks)}")

        total_latency_ms = 0.0
        combined_segments: list[str] = []
        combined_text_parts: list[str] = []
        combined_candidates: list[CandidateItem] = []

        try:
            for chunk_pinyin, chunk_punct in chunks:
                # 合并拼音处理
                chunk_str = ''.join(chunk_pinyin)
                start = time.perf_counter()
                output = engine.process(chunk_str)
                latency = (time.perf_counter() - start) * 1000
                total_latency_ms += latency
                combined_segments.extend(output.pinyin_segments)

                if output.candidates:
                    best = output.candidates[0]
                    # 在文本后添加标点（如果有）
                    text_with_punct = best.text
                    # 尝试在适当位置插入标点（简化：直接在末尾加上所有标点）
                    trailing = ''.join(chunk_punct).strip()
                    if trailing:
                        # 转换英文标点为中文标点
                        punct_map = {',': '，', '.': '。', '?': '？', '!': '！', ';': '；', ':': '：'}
                        for en, cn in punct_map.items():
                            trailing = trailing.replace(en, cn)
                        text_with_punct += trailing
                    
                    combined_text_parts.append(text_with_punct)
                    combined_candidates.append(CandidateItem(
                        text=text_with_punct,
                        pinyin=best.pinyin,
                        score=best.score,
                        source=best.source,
                    ))

            # 添加尾部标点
            if trailing_punct.strip():
                punct_map = {',': '，', '.': '。', '?': '？', '!': '！', ';': '；', ':': '：'}
                tp = trailing_punct
                for en, cn in punct_map.items():
                    tp = tp.replace(en, cn)
                if combined_text_parts:
                    combined_text_parts[-1] += tp.strip()

            # 如果有分段候选，组合成一个整体候选放在最前
            merged_text = ''.join(combined_text_parts) if combined_text_parts else ''
            if merged_text:
                combined_candidates.insert(0, CandidateItem(
                    text=merged_text,
                    pinyin=' '.join(combined_segments),
                    score=1.0,
                    source='merged',
                ))

            latency_ms = round(total_latency_ms, 2)
            logger.info(
                f"✅ 转换成功 | 输入: '{raw_pinyin[:40]}{'...' if len(raw_pinyin)>40 else ''}' | "
                f"段数: {len(chunks)} | 候选: {[c.text for c in combined_candidates[:3]]} | 耗时: {latency_ms}ms"
            )

            return ConvertResponse(
                success=True,
                pinyin_segments=combined_segments,
                candidates=combined_candidates[:request.top_k],
                corrected=False,
                latency_ms=latency_ms,
                mode=mode if mode != "auto" else engine.get_stats().get('mode', 'dict'),
            )

        except Exception as e:
            logger.error(f"❌ 转换失败: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/select")
    async def select(request: SelectRequest):
        """
        记录用户选择
        
        用于学习用户偏好
        """
        engine = get_engine()
        
        logger.info(f"👆 用户选择: pinyin='{request.pinyin}' selected='{request.selected}' position={request.position}")
        
        try:
            engine.select(request.pinyin, request.selected, request.position)
            logger.debug(f"✅ 选择已记录")
            return {"success": True}
        except Exception as e:
            logger.error(f"❌ 记录选择失败: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/reset")
    async def reset():
        """
        重置上下文
        
        开始新的输入会话时调用
        """
        engine = get_engine()
        logger.info("🔄 重置上下文")
        engine.reset_context()
        logger.debug("✅ 上下文已重置")
        return {"success": True}
    
    @app.post("/chat", response_model=ChatResponse)
    async def chat(request: ChatRequest):
        """
        LLM 对话接口
        
        与大语言模型直接对话，可用于：
        - 中文写作辅助
        - 汉字/词语查询
        - 通用问答
        """
        engine = get_engine()
        
        logger.info(f"💬 对话请求: '{request.message[:50]}...'")
        
        if request.stream:
            # 流式输出
            async def event_generator():
                try:
                    if not engine.is_llm_loaded():
                        yield f"data: LLM 未加载，无法使用对话功能\n\n"
                        yield "data: [DONE]\n\n"
                        return

                    stream_iter = engine.chat_stream(request.message, request.history)
                    if stream_iter is None:
                        yield f"data: LLM 未加载，无法使用对话功能\n\n"
                        yield "data: [DONE]\n\n"
                        return

                    for chunk in stream_iter:
                        yield f"data: {chunk}\n\n"
                    yield "data: [DONE]\n\n"
                except Exception as e:
                    logger.error(f"流式对话失败: {e}")
                    yield f"data: 错误: {str(e)}\n\n"
                    yield "data: [DONE]\n\n"
            
            return StreamingResponse(
                event_generator(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )
        
        try:
            start = time.perf_counter()
            reply = engine.chat(request.message, request.history)
            latency = round((time.perf_counter() - start) * 1000, 2)
            
            logger.info(f"✅ 对话完成 | 回复长度: {len(reply)} | 耗时: {latency}ms")
            
            return ChatResponse(reply=reply, latency_ms=latency)
        except Exception as e:
            logger.error(f"❌ 对话失败: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/stats")
    async def stats():
        """获取统计信息"""
        engine = get_engine()
        stats_data = engine.get_stats()
        logger.info(f"📈 获取统计数据: {stats_data}")
        return stats_data
    
    return app


def run_server(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    """运行服务器"""
    import uvicorn
    
    app = create_app()
    uvicorn.run(app, host=host, port=port, reload=reload)


# ============================================================
# 主入口
# ============================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    logger.info("🚀 启动 PinHan API 服务器")
    run_server()
