"""PinHan 拼音输入引擎 - T5 Seq2Seq 版

核心：T5 微调（`models/p2c-t5`）做拼音→汉字转换。

组件：
- 训练（本地单卡，快速验证）：`pinhan.ime_next.train_p2c`
- 训练（服务器/多卡/DDP+AMP+checkpoint）：`pinhan.ime_next.train_p2c_server`
- 推理（加载已训模型）：`pinhan.ime_next.infer_p2c.P2CEngine`

示例（推理）：
    from pinhan.ime_next.infer_p2c import P2CEngine
    e = P2CEngine(model_dir='models/p2c-t5')
    print(e.convert('wo ai ni'))  # 我爱你
"""

__version__ = "2.0.0"

from .infer_p2c import P2CEngine
