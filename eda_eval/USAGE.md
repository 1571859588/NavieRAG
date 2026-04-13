# NavieRAG × ORD-QA 一键评估集成指引

本目录下的所有文件均运行于 `EDAAgentMemory` 分支，专门用于在 **ORD-QA 基准测试** 上对 Naive RAG 进行评估，以作为与多Agent认知进化方法的对比基线。

---

## 目录结构

```
eda_eval/                       ← 本评估套件根目录
├── config_ordqa.yaml           ← Naive RAG 的 EDA 场景配置（覆盖默认参数）
├── ingest_ordqa.py             ← 将 ORD-QA 文档库写入 FAISS 向量索引
├── evaluate_ordqa.py           ← 主评估脚本（调用 pipeline + 计算全部指标）
├── requirements_eval.txt       ← 仅评估所需的额外依赖
└── USAGE.md                    ← 本文件
```

---

## 快速开始

### 0. 环境要求

- Python ≥ 3.10
- 已安装 `uv`
- OpenAI 兼容的 LLM API

### 1. 安装依赖

在 `baselines/naive_rag` 根目录执行：

```bash
uv pip install -r requirements.txt
uv pip install -r eda_eval/requirements_eval.txt
```

### 2. 配置 API Key

在 `baselines/naive_rag` 根目录创建 `.env` 文件，或直接设置环境变量：

```ini
OPENAI_API_KEY=你的API密钥
OPENAI_API_BASE=https://api.openai.com/v1   # 如使用其他兼容端点请修改
```

如需修改模型、Embedding、Chunk 大小等参数，请编辑 `eda_eval/config_ordqa.yaml`。

### 3. 索引 ORD-QA 文档库

```bash
# 在 baselines/naive_rag 根目录下执行
uv run python eda_eval/ingest_ordqa.py \
    --doc_json  ../../benchmarks/ORD-QA/benchmark/openroad_documentation.json \
    --index_dir eda_eval/index \
    --config    eda_eval/config_ordqa.yaml
```

索引完成后，`eda_eval/index/` 下会生成 `faiss.index` 和 `metadata.jsonl` 两个文件。

> 💡 索引只需执行一次，除非文档库变更。

### 4. 运行评估

```bash
uv run python eda_eval/evaluate_ordqa.py \
    --benchmark     ../../benchmarks/ORD-QA/benchmark/ORD-QA.jsonl \
    --index_dir     eda_eval/index \
    --config        eda_eval/config_ordqa.yaml \
    --output        eda_eval/results_naiverag.json
```

**参数说明：**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--benchmark` | 必填 | ORD-QA.jsonl 的路径 |
| `--index_dir` | `eda_eval/index` | FAISS 索引目录 |
| `--config` | `eda_eval/config_ordqa.yaml` | 配置文件路径 |
| `--output` | `results.json` | 结果输出路径 |
| `--top_k` | 配置文件中的值 | 覆盖检索返回数量 |
| `--question_types` | 全部 | 逗号分隔，如 `functionality,vlsi_flow` |
| `--max_samples` | -1（全部）| 快速调试时限制样本数 |

### 5. 解读评估结果

评估完成后，终端会打印汇总表格，同时完整结果写入 `--output` 文件。

**指标说明：**

| 指标 | 说明 |
|---|---|
| `bleu-1/2/3/4` | N-gram 精确匹配，与 ORD-QA 原论文一致 |
| `rouge_l` | 最长公共子序列 F1 |
| `bert_score_f1` | 语义相似度（DeBERTa-xlarge-mnli） |
| `recall@k` | 检索到的文档 ID 命中率（Gold reference IDs vs 检索到的 chunk ID） |

结果 JSON 顶层结构：

```json
{
  "config": { "top_k": 5, "model": "gpt-4o-mini", ... },
  "aggregate": { "bleu-1": 0.xx, "rouge_l": 0.xx, "recall@k": 0.xx, ... },
  "by_type": {
    "functionality": { ... },
    "vlsi_flow": { ... },
    "gui & installation & test": { ... }
  },
  "details": [ { "id": 1, "question": "...", "pred": "...", "gold": "...", ... } ]
}
```

---

## 与 GraphRAG Baseline 的对比

两套评测脚本使用 **相同的指标计算函数** 和 **相同的 ORD-QA.jsonl**。如需汇总比较，可直接读取两份 `results_*.json` 文件，对比 `aggregate` 字段中各指标的数值。

| 方法 | 检索机制 | 知识结构 | 指标对比文件 |
|---|---|---|---|
| Naive RAG | FAISS 向量检索（Top-K） | 平铺文档块 | `eda_eval/results_naiverag.json` |
| GraphRAG | 实体关系图 + Leiden 社区 | 知识图谱 | `../graphrag/eda_eval/results_graphrag_local.json` |

---

## 常见问题

**Q: FAISS 索引文件太大怎么办？**
> 在 `.gitignore` 里已忽略 `eda_eval/index/`，不会上传到 git。若想共享索引，可压缩后放到网盘并在 USAGE.md 里附上下载链接。

**Q: 如何调整 Chunk 大小？**
> 修改 `eda_eval/config_ordqa.yaml` 中的 `chunking.chunk_size` 和 `chunking.chunk_overlap`，然后重新运行 `ingest_ordqa.py` 重建索引。

**Q: BERTScore 下载很慢？**
> 首次运行会下载 DeBERTa 模型，可在有网络的环境提前 `python -c "import bert_score"` 完成缓存，之后离线使用。
