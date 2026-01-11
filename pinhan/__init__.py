"""PinHan - 拼音→汉字（P2C）

当前版本提供基于 T5 的端到端推理与训练脚本。

快速使用：
    from pinhan import P2CEngine
    e = P2CEngine(model_dir='models/p2c-t5')
    print(e.convert('ni hao'))  # 你好

命令行：
    python -m pinhan.ime_next.infer_p2c --text "ni hao, shi jie!"
    python -m pinhan.ime_next.test_story --file data/story_pinyin.txt
"""

__version__ = "2.0.0"

from pinhan.ime_next import P2CEngine

__all__ = [
    "__version__",
    "P2CEngine",
]
