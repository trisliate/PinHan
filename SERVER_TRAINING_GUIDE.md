# 服务器训练指南

## 速度对比

| 硬件 | Batch Size | 训练时间 (3 epoch) |
|-----|-----------|----------------|
| **RTX 3060** (你的电脑) | 16 | ~70 小时 |
| **V100** (云服务器) | 128 | ~6-8 小时 |
| **A100 40G** (推荐) | 256 | **2-3 小时** |
| **8×A100** (分布式) | 256×8 | **20-30 分钟** |

---

## 步骤 1：选择云服务提供商

### 推荐选项

**国内：**
- **AutoDL** (autoDL.com) - ¥0.5-2/小时，支持 A100/V100/H100
- **阿里云** PAI-ECS - ¥1-3/小时
- **腾讯云** CVM - ¥1-2/小时

**国外（如果要国际数据）：**
- AWS EC2 (p3.8xlarge with V100) - ~$12/小时
- GCP Compute Engine - ~$8-12/小时

### 推荐配置
```
最小：1×V100 16GB + 50GB 存储 (~¥1/小时)
推荐：1×A100 40GB + 100GB 存储 (~¥2.5/小时)
最优：2×A100 80GB + 200GB 存储 (~¥5/小时)
```

---

## 步骤 2：环境配置

### 在服务器上运行

```bash
# 1. SSH 登录服务器（假设使用 AutoDL）
ssh root@your-server-ip

# 2. 克隆项目
cd /tmp
git clone https://github.com/your-username/PinHan.git
cd PinHan

# 3. 创建虚拟环境
python3 -m venv venv
source venv/bin/activate

# 4. 安装依赖
pip install -q torch transformers tqdm

# 5. 上传数据（如果不在服务器上）
# 使用 scp 或直接从 git 克隆包含的数据

# 6. 验证数据
ls -lh data/phrase_pinyin.txt
```

---

## 步骤 3：单 GPU 训练

### 本地测试（RTX 3060）
```bash
python pinhan/ime_next/train_p2c_server.py \
  --epochs 1 \
  --batch-size 32 \
  --max-samples 5000
```

### 服务器训练（单 A100）
```bash
python pinhan/ime_next/train_p2c_server.py \
  --epochs 3 \
  --batch-size 256 \
  --lr 5e-5
```

**预期时间**：~2-3 小时，loss 会从 ~6.0 降到 ~0.5

---

## 步骤 4：多 GPU 分布式训练（推荐）

### 如果服务器有 2×A100 或 8×A100

```bash
# 2×A100
torchrun --nproc_per_node=2 pinhan/ime_next/train_p2c_server.py \
  --epochs 3 \
  --batch-size 256

# 8×A100（多机多卡）
torchrun --nproc_per_node=8 --nnodes=1 pinhan/ime_next/train_p2c_server.py \
  --epochs 3 \
  --batch-size 256
```

**预期时间**：
- 2×A100：~1 小时
- 8×A100：~15 分钟

---

## 步骤 5：监控训练

### 实时日志
```bash
# 在服务器上开启 tmux 会话（防止断网丢失）
tmux new-session -d -s training

# 运行训练
tmux send-keys -t training "python pinhan/ime_next/train_p2c_server.py --epochs 3 --batch-size 256" Enter

# 监控
tmux attach -t training
# 按 Ctrl+B 然后按 D 分离会话，训练继续运行
```

### 监控 GPU 使用
```bash
watch -n 1 nvidia-smi
# 或
nvidia-smi -l 1
```

---

## 步骤 6：下载模型

### 训练完成后

```bash
# 在本地运行
scp -r root@server-ip:/path/to/PinHan/models/p2c-t5 ./models/

# 或直接上传到 Hugging Face Hub
huggingface-cli upload your-username/pinyin-t5 models/p2c-t5/
```

---

## 步骤 7：验证模型效果

### 在本地验证
```python
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch

model_path = "./models/p2c-t5"
tokenizer = T5Tokenizer.from_pretrained(model_path)
model = T5ForConditionalGeneration.from_pretrained(model_path)
model.eval()

tests = [
    "ni hao",
    "wo ai ni",
    "jin tian tian qi hen hao",
    "zhong guo ren",
]

for text in tests:
    inputs = tokenizer(text, return_tensors="pt")
    outputs = model.generate(**inputs, max_length=20)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"{text} -> {result}")
```

---

## 成本估算

| 方案 | 硬件 | 小时数 | 单价/小时 | 总费用 |
|-----|-----|--------|---------|--------|
| 本地（不建议） | RTX 3060 | 70 | 0 | 电费~70元 |
| 云单卡 | 1×A100 | 3 | ¥2.5 | ~¥7.5 |
| 云双卡 | 2×A100 | 1.5 | ¥5 | ~¥7.5 |
| **推荐** | **1×A100** | **3** | **¥2.5** | **~¥7.5** |

---

## 常见问题

### Q: 训练中断了怎么办？
A: 脚本每 500 步自动保存 checkpoint。重新运行脚本会自动继续。

### Q: 如何调整学习率？
A: 修改 `--lr` 参数。推荐值 5e-5（默认）。

### Q: Batch size 多大合适？
```
RTX 3060：16-32
V100：64-128
A100：256-512
```

### Q: 模型太大，推理慢怎么办？
A: 可以用 `quantization` 或 `distillation` 压缩。后续实现。

### Q: 能不能用 LoRA 微调加快训练？
A: 可以！但需要额外配置。下一步可以尝试。

---

## 总结

**最划算方案**：
1. 花 ~¥8 在 AutoDL 租 1×A100
2. 3 小时完整训练
3. 总费用 < ¥10

比你电脑训练 70 小时要快 **1400 倍**，还省电费！
