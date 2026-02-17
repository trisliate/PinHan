#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PinHan Web App - 直接运行即可

使用方法：
    python app.py              # 启动服务，监听 0.0.0.0:8000
    python app.py --port 9000  # 指定端口
    python app.py --host 127.0.0.1  # 指定主机
"""

import sys
import logging
import argparse
from pathlib import Path

# 添加当前目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent))

from pinhan.api.server import run_server


def main():
    parser = argparse.ArgumentParser(description="PinHan 拼音输入法 Web API")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址 (默认: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="监听端口 (默认: 8000)")
    parser.add_argument("--reload", action="store_true", help="开发模式（热重载）")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="日志级别")
    
    args = parser.parse_args()
    
    # 配置日志（控制台 + 文件）
    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / "pinhan.log"
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8")
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("🚀 启动 PinHan Web API")
    logger.info(f"📍 地址: http://{args.host}:{args.port}")
    logger.info(f"📖 文档: http://{args.host}:{args.port}/docs")
    logger.info(f"📊 日志级别: {args.log_level}")
    logger.info("=" * 60)
    
    print(f"\n启动 PinHan Web API")
    print(f"地址: http://{args.host}:{args.port}")
    print(f"文档: http://{args.host}:{args.port}/docs")
    print(f"按 Ctrl+C 停止服务\n")
    
    run_server(host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
