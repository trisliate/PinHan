# PinHan API

以词典 + LLM 为核心的拼音转中文 API 服务。

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

默认地址：
- API: http://127.0.0.1:8000
- 文档: http://127.0.0.1:8000/docs

## LLM 配置（可选）

通过环境变量控制模型加载：

```powershell
$env:PINHAN_LLM_MODEL="Qwen/Qwen3-8B-AWQ"
$env:PINHAN_USE_LLM="true"
$env:PINHAN_USE_MODELSCOPE="true"
python app.py
```

本地模型可将 `PINHAN_LLM_MODEL` 指向本地目录。

## 核心接口

- `GET /health` 健康检查
- `GET /api` 服务状态
- `POST /convert` 拼音转中文
- `POST /chat` LLM 对话
- `POST /reset` 重置上下文
- `GET /stats` 统计信息

`/convert` 请求示例：

```json
{
  "pinyin": "nihaozhongguo",
  "top_k": 5,
  "mode": "llm"
}
```

`mode` 支持：`auto` / `llm` / `dict`。

## 词典构建脚本

使用根目录 `scripts/`：

```powershell
python scripts/convert_university.py
python scripts/build_dict.py
```

## Apifox

仓库已提供导入文件：`apifox_pinhan_collection.json`

