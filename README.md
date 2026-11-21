# Context Engine - 面向 Agent / RAG / AI Coding 的上下文压缩引擎

<p align="center">
  <strong>把噪声日志、检索片段和代码上下文，压缩成大模型更容易使用的高信号输入。</strong>
</p>

<p align="center">
  面向 Agent 工作流、RAG 管线、AI Coding 助手的任务感知 Context Compression Layer。
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-blue?style=flat-square&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/CLI-Typer-green?style=flat-square" alt="Typer CLI">
  <img src="https://img.shields.io/badge/MCP-fastmcp-orange?style=flat-square" alt="MCP">
</p>

<p align="center">
  <a href="https://gitee.com/wang-longwei777/context-engine">Gitee</a>
</p>

---

## 为什么需要 Context Engine

很多 Agent / RAG / AI Coding 系统的问题，不是“没有上下文”，而是“上下文太脏、太长、太乱”。

日志里有大量重复 heartbeat 和 retry；RAG 检索结果里混着相关与不相关 chunk；代码修复场景里，模型经常拿到一堆文件，却缺少最小修复线索。

`Context Engine` 解决的是这个中间层问题：

> 在把内容交给大模型之前，先按任务类型压缩、排序、去噪，并输出结构化的高信号上下文。

它不是普通摘要工具，而是一个更偏工程化的上下文整理层。

---

## 能力边界问题

| 场景 | 直接丢给模型 | Context Engine |
|:---|:---|:---|
| 长日志 / traceback | 复制全部日志，或者简单截断 | 保留疑似根因、traceback 尾部，折叠重复噪声 |
| RAG 检索结果 | 按检索顺序塞入所有 chunk | 围绕用户问题重新排序，区分高信号与低信号证据 |
| AI Coding 修复 | 把附近文件全部塞进去 | 根据 issue / test output 排序 hotspot file |
| 输入异常 | 抛原始 traceback | 返回结构化错误、错误码和修复提示 |
| Token 不够 | 从头或从尾硬切 | 在标准化和去重后按预算裁剪 |

---

## 系统架构

**核心理念**：先把上下文变成可解释、可预算、可消费的结构，再交给 LLM。

```mermaid
flowchart TB
    classDef input fill:#fff7d6,stroke:#d99b00,stroke-width:2px,color:#5c3b00;
    classDef core fill:#e7f1ff,stroke:#2563eb,stroke-width:2px,color:#123c8c;
    classDef mode fill:#eaf8ef,stroke:#1f8a4c,stroke-width:2px,color:#0f4f2b;
    classDef output fill:#f5ecff,stroke:#7c3aed,stroke-width:2px,color:#3f1d7a;

    subgraph Inputs["输入层"]
        CLI["CLI<br/>本地文件 / 示例"]:::input
        SDK["Python API<br/>CompressionRequest"]:::input
        MCP["MCP Tool<br/>compress_context"]:::input
    end

    subgraph Core["核心 Pipeline"]
        Validate["输入校验<br/>schema + size guard"]:::core
        Normalize["标准化<br/>ContextItem list"]:::core
        Dedupe["去重<br/>重复内容折叠"]:::core
        Budget["预算控制<br/>small / medium / large"]:::core
    end

    subgraph Compressors["任务感知压缩器"]
        Logs["logs<br/>root cause + traceback"]:::mode
        Rag["rag<br/>question-aware evidence"]:::mode
        Code["code<br/>hotspot files + failure signal"]:::mode
    end

    subgraph Outputs["输出契约"]
        Result["ok: true<br/>summary + key facts + llm_ready_context"]:::output
        Error["ok: false<br/>error_code + hint + details"]:::output
    end

    CLI --> Validate
    SDK --> Validate
    MCP --> Validate
    Validate --> Normalize --> Dedupe --> Budget
    Budget --> Logs
    Budget --> Rag
    Budget --> Code
    Logs --> Result
    Rag --> Result
    Code --> Result
    Validate --> Error
```

### 数据流

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户 / Agent
    participant C as CLI / MCP / SDK
    participant V as Validator
    participant P as Pipeline
    participant M as Mode Compressor
    participant O as Output Envelope

    U->>C: 提交 logs / rag / code 输入
    C->>V: 校验字段、大小和模式
    V->>P: 标准化为 ContextItem
    P->>P: 去重、排序、预算裁剪
    P->>M: 进入任务压缩器
    M->>O: 生成 summary / key_facts / llm_ready_context
    O-->>U: 返回结构化结果或结构化错误
```

---

## 用它能得到什么（以及不能）

Context Engine 放在「检索」和「调用大模型」之间：

```text
用户提问 → 知识库 / 向量库检索出一批 chunk → Context Engine 排序、去重、按句摘录、控制长度 → 大模型回答
```

它**不会让检索变快**，检索仍由 Dify、Milvus 等系统完成；它在检索之后多加了一步本地计算（实测 10 段中文 chunk 中位约 7 ms，最多 64 段时 p95 约 35 ms）。它的作用是让交给大模型的内容更短、更准，并且长度可控。

### 优点

以下数字来自 [C-MTEB T2Reranking](https://huggingface.co/datasets/C-MTEB/T2Reranking) dev 前 600 条中文问题（每条带人工标注的相关 / 不相关段落，有效问题 562 个），每个问题随机取 10 段、使用默认 `medium` 预算，不提供检索分数。可用 `benchmarks/eval_t2reranking.py` 复现。

| 优点 | 说明 | 实测 |
|:---|:---|:---|
| 交给模型的内容短很多 | 10 段 chunk 原样拼接约 4544 token，整理后约 390 token | token 总量减少 93.4% |
| 相关资料排在前面 | 第一条证据是相关段落的比例 | 60.5%（不排序时为 45.7%，改进前为 46.3%） |
| 按句摘录，多段共享预算 | 每段只取与问题最相关的句子（表格、列表整体保留），长 chunk 不会独占预算 | 68.5% 的相关段落至少有一整句进入输出；95.0% 的问题至少拿到一条相关证据 |
| 长度可控 | 用 `budget` 或 `max_output_tokens` 限定输出长度 | 562 个问题中没有一次超出输出预算 |
| 本地运行、零成本 | 纯规则计算，不调用模型，不需要 API Key | — |
| 支持中文 | 中文二字切分，可选 jieba | 对每个问题的全部候选段落排序时，改进前有 516 / 576 个问题一个中文关键词都切不出来，现在为 0 |

不同预算的取舍（10 段 chunk）：

| 预算 | 输出 token 中位数 | 相关段落进入输出 | 至少一条相关证据 |
|:---|---:|---:|---:|
| `small` | 197 | 40.2% | 86.5% |
| `medium` | 390 | 68.5% | 95.0% |
| `large` | 761 | 81.6% | 97.5% |

### 在真实 Dify 知识库上的结果

在一个真实业务知识库（16 篇文档、193 个分段，中文业务规则，含大量表格和列表）上，用 Dify 的混合检索（bge-m3 向量 0.7 + 关键词 0.3，top_k=10，未开 rerank）取回结果，再比较三种交给模型的方式。24 个问题的答案均为知识库原文短语；某种方式交出的文本里出现答案原文即算「答到」。三种方式使用同一批 Dify 结果和同样的输出预算。可用 `benchmarks/eval_dify_hits.py` 在自己的知识库上复现。

| 预算 | Dify 结果里有答案 | Context Engine | Dify 结果按顺序拼接后截断 | Dify 结果整段放入直到放不下 |
|:---|---:|---:|---:|---:|
| `small`（220） | 23 / 24 | **17** | 13 | 17 |
| `medium`（420） | 23 / 24 | **20** | 17 | 17 |
| `large`（800） | 23 / 24 | **22** | 20 | 19 |

- 10 段 Dify 结果原样约 3777 token（中位数），整理后 `medium` 约 393 token，24 题都没有超出预算。
- 提供或不提供 Dify 的检索分数，结果基本一致（`medium` 都是 20 / 24）。
- 这是 24 个问题的小样本；按题看，`medium` 下 Context Engine 多答到 5 题、少答到 2 题，差异不足以下统计结论。
- 测试中发现并修复了两个问题：表格行、列表项单独选取时与问题没有共同词，会被丢掉（现在表格和列表连同标题整体作为一个单元）；截断标记本身没有计入预算，偶尔超出 1–8 token（现在一定不超）。

### 局限

- **没有和 Dify 的 rerank 模型比较过。** 上面的 Dify 对照没有开启 rerank；开启后差距可能缩小或消失。
- **只按字面匹配。** 认不出同义词（「请假」和「休假」）。
- **会漏掉一部分资料。** `medium` 预算下约 31% 的相关段落没能进入输出；资料越多、预算越小漏得越多（16 段时为 47%）。
- **证据里仍混有不相关内容。** 按句摘录覆盖了更多段落，但证据中来自相关段落的内容约占 53%，略低于整段粘贴时的 61%。
- **BM25 没有比简单计数更好。** 对每个问题的全部候选段落排序，两者 P@1 为 60.9% 与 61.6%，差异不显著（576 题逐题比较：57 胜 61 负）。
- **token 是估算值。** 一个汉字约 1 个、英文约 4 个字符 1 个，与模型计费的 token 数会有出入。
- 评测数据为公开搜索问答，与具体业务知识库的分布可能不同，接入前建议用自己的数据复测。

---

## 核心能力

### 1. logs：根因导向的日志压缩

`logs` 模式面向长日志、重复日志、异常栈和混合噪声。

| 能力 | 说明 |
|:---|:---|
| 根因提取 | 优先保留 error、exception、failed、fatal 等关键行 |
| Traceback 保留 | 保留更接近根因的 traceback 尾部 |
| 噪声折叠 | 把重复 heartbeat、poll、retry、duplicate line 归并成计数 |
| LLM-ready 输出 | 生成可以直接放进诊断或修复 prompt 的上下文块 |

### 2. rag：围绕问题的证据重排

`rag` 模式接收 `question` 和 `chunks`，把检索结果从“按召回顺序堆叠”变成“围绕问题排序”。

| 分层 | 含义 |
|:---|:---|
| `HIGH` | 与问题重叠度高，可能直接支持回答 |
| `SUPPORT` | 有帮助但不是核心证据 |
| Low signal | 相关性弱，不应该占据主要上下文窗口 |

中文、英文和中英混合的问题都能参与关键词打分：中文默认按二字切分，安装 `zh` extra 后自动改用 jieba 分词。

关键词匹配默认用 BM25 打分（纯计算，不调用模型），把同一次请求里的所有 chunk 当作语料：

- 在越多 chunk 里出现的词越不重要，例如学校知识库里几乎每段都有「学生」，而「请假」只出现在少数几段；
- 同一个 chunk 里重复出现的词会加分，但收益递减；
- 长 chunk 会按长度折算，避免靠篇幅碰巧命中。

只有两三个 chunk 时，「哪个词更稀有」统计不出来，效果接近普通计数。可通过 `scoring.term_weighting = "count"` 切回按命中词数计分。在 C-MTEB T2Reranking 的 576 个中文问题上，BM25 与按命中词数计分效果持平（P@1 60.9% vs 61.6%，差异不显著）；BM25 的优势是几乎不出现同分。

输出证据默认按句子挑选：先给所有 chunk 打分排序，再从排名靠前的每个 chunk 里各取与问题最相关的一句，轮流往下取，直到用完输出预算。被跳过的内容用 ` … ` 标出，重复句子只保留一次，低信号 chunk 只列出来源不贴正文。这样一个很长的 chunk 不会独占整个输出预算。可通过 `scoring.evidence = "chunk"` 切回整段粘贴。

### 3. code：最小修复上下文

`code` 模式接收 `issue`、可选 `test_output` 和 `files`，用于给 AI Coding 助手准备更聚焦的修复输入。

| 信号 | 作用 |
|:---|:---|
| Issue terms | 保留用户描述的问题焦点 |
| Failure terms | 把测试失败、异常信息和候选文件关联起来 |
| Path hints | 可选：通过 `scoring.hot_path_terms` / `cold_path_terms` 给指定路径加权或降权，默认不启用 |
| Supporting files | 保留辅助上下文，但不让它淹没主线 |

### 4. CLI + MCP 双入口

同一套压缩逻辑可通过三种方式使用：

| 入口 | 用途 |
|:---|:---|
| Python API | 集成到自己的包或服务里 |
| CLI | 本地处理日志、样例和脚本任务 |
| MCP Server | 接入支持 MCP 的 Agent / IDE / 自动化环境 |

---

## 快速开始

### 前置要求

| 项目 | 要求 |
|:---|:---|
| Python | `3.11` 到 `3.13` |
| 包管理器 | `pip` |
| MCP 运行时 | 可选，通过 `mcp` extra 安装 |

### 安装

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .[dev,mcp]
# 可选：中文场景用 jieba 分词
python -m pip install -e .[zh]
```

从仓库直接安装：

```powershell
python -m pip install "wlw-context-engine[mcp] @ git+https://gitee.com/wang-longwei777/context-engine.git"
```

### 运行示例

```powershell
python -m pytest -q
context-engine --mode logs --input examples/logs/sample.log --budget medium
context-engine --mode rag --input examples/rag/sample.json --budget medium
context-engine --mode code --input examples/code/sample.json --budget medium
```

---

## CLI 使用

```powershell
context-engine --mode logs --input examples/logs/sample.log --budget small
context-engine --mode rag --input examples/rag/sample.json --budget medium
context-engine --mode code --input examples/code/sample.json --budget large
```

### 预算

`--budget` 选预设档位；需要更精确时，用 `--max-input-tokens` / `--max-output-tokens` 直接指定数字，覆盖档位里对应的那一项：

| 档位 | 输入预算（最多读入多少资料） | 输出预算（`llm_ready_context` 最长多少） |
|:---|:---|:---|
| `small` | 2000 | 220 |
| `medium`（默认） | 4400 | 420 |
| `large` | 8000 | 800 |

```powershell
context-engine --mode rag --input examples/rag/sample.json --budget medium --max-output-tokens 600
```

```python
compress_from_inputs(mode="rag", budget="medium", payload=payload, max_output_tokens=600)
```

- 两个数字都可选；只填一个时，另一个沿用档位值。都不填时行为与只选档位完全相同。
- 允许范围：`max_input_tokens` 100 到 100000，`max_output_tokens` 50 到 8000，必须是整数。超出范围返回 `invalid_budget` 错误。
- 程序不会自动调整预算，用多少由调用方决定。实际使用的值记录在 `stats.input_budget_tokens` 和 `stats.requested_output_tokens`。
- token 为估算值（一个汉字约 1 个，英文约 4 个字符 1 个），与具体模型的计费 token 数会有出入。

### 输入格式

#### logs：纯文本

```text
2026-07-03 10:01:12 ERROR payment.worker failed to charge order
Traceback (most recent call last):
  ...
ValueError: missing customer_id
```

#### rag：JSON

```json
{
  "question": "Why did checkout fail?",
  "chunks": [
    {
      "content": "Checkout fails when customer_id is missing.",
      "metadata": {"source": "runbook.md"}
    }
  ]
}
```

#### code：JSON

```json
{
  "issue": "Checkout test fails when customer_id is omitted.",
  "test_output": "ValueError: missing customer_id",
  "files": [
    {
      "path": "src/payments/checkout.py",
      "content": "def checkout(order): ..."
    }
  ]
}
```

### 可选：调整打分（`scoring`）

`rag` 和 `code` 的 payload 可以带一个可选的 `scoring` 对象。不传时使用与业务无关的默认值，不会对任何特定词语加分或扣分。

```json
{
  "question": "学生请假需要走什么流程？",
  "chunks": [{"content": "...", "source": "请假.md", "score": 0.88}],
  "scoring": {
    "boost_terms": ["审批", "请假"],
    "penalty_terms": ["食堂"],
    "retrieval_weight": 3.0,
    "min_retrieval_score": 0.3
  }
}
```

`rag` 模式可用字段：

| 字段 | 默认 | 作用 |
|:---|:---|:---|
| `boost_terms` | `[]` | 片段里出现这些词就加分 |
| `penalty_terms` | `[]` | 片段里出现这些词就扣分；命中 2 个以上且检索分数低于 0.7 时判为低信号 |
| `term_weighting` | `"bm25"` | 关键词打分方式：`bm25` 或 `count`（按命中词数） |
| `bm25_k1` | `1.2` | 词频饱和度：越大，重复出现的词加分越多 |
| `bm25_b` | `0.75` | 长度折算力度（0 到 1）：0 为不按长度折算 |
| `overlap_weight` | `2.4` | 关键词得分（BM25 分或命中词数）乘以多少计入总分 |
| `retrieval_weight` | `3.0` | 检索系统给出的 `score` 乘以多少计入总分 |
| `priority_weight` | `0.2` | 片段 `priority` 乘以多少计入总分 |
| `boost_weight` | `0.5` | 每命中一个加分词加多少分 |
| `penalty_weight` | `1.5` | 每命中一个扣分词扣多少分 |
| `evidence` | `"sentences"` | 证据写法：`sentences` 按句挑选、多段共享输出预算；`chunk` 整段粘贴 |
| `evidence_order` | `"ranked"` | 证据块的输出顺序：`ranked` 从高到低排列；`edges` 第 1 名放最前、第 2 名放最后、其余放中间（针对 Lost in the Middle）。实测未提升答案准确率，见 Benchmark |
| `max_evidence_chunks` | `8` | `sentences` 模式下最多从多少个 HIGH / SUPPORT chunk 里取句子 |
| `min_retrieval_score` | `0.3` | 检索分数低于此值的片段直接判为低信号；没有 `score` 的片段不受影响 |

`code` 模式可用字段：`hot_path_terms`、`cold_path_terms`（默认均为 `[]`）、`hot_path_weight`（`1.2`）、`cold_path_weight`（`1.6`）。

英文词按整词匹配（`ui` 不会命中 `build`），中文词按子串匹配。未知字段会返回 `invalid_scoring` 错误。

---

## MCP 使用

通过 stdio 启动 MCP Server：

```powershell
context-engine-mcp
```

当前暴露一个工具：

| 工具 | 参数 | 功能 |
|:---|:---|:---|
| `compress_context` | `mode`、`budget`、`content` 或 `payload`；可选 `max_input_tokens`、`max_output_tokens` | 压缩 logs / rag / code 上下文 |

示例错误返回：

```json
{
  "ok": false,
  "error": {
    "error_code": "invalid_field",
    "message": "Field 'chunks' must be a non-empty list.",
    "hint": "Provide at least one item in 'chunks'."
  }
}
```

---

## 输出契约

CLI 和 MCP 都返回统一结构：

| 结果 | 结构 |
|:---|:---|
| 成功 | `{ "ok": true, "result": ... }` |
| 失败 | `{ "ok": false, "error": { "error_code": "...", "message": "...", "hint": "...", "details": ... } }` |

成功结果会包含 schema version、summary、key facts、被丢弃或降权的噪声，以及 `llm_ready_context`。

---

## 安全边界

当前内置限制：

| 限制项 | 当前值 |
|:---|---:|
| 单段文本最大长度 | `200000` 字符 |
| 结构化列表最大数量 | `64` 项 |
| 输入文件最大大小 | `2000000` bytes |
| Schema version | `1.0` |

这些限制用于避免外部工作流把任意超大 payload 直接打进工具。

### 当前已支持

- Python `3.11` 到 `3.13`
- `logs` / `rag` / `code` 三种模式
- 三种模式的 CLI 使用
- 通过 `compress_context` 暴露 MCP 工具
- 纯文本日志输入
- JSON 格式的 RAG 和 code 输入
- 结构化成功 / 失败 envelope
- 基础 benchmark 和 GitHub Actions CI

### 暂不支持

- PDF、图片、Office 文件等二进制输入
- embedding-aware reranking
- 仓库级依赖图分析
- 跨未来大版本的长期兼容性承诺
- 生产级鉴权、持久化、监控和审计能力

---

## Benchmark

Benchmark 资料位于：

- [benchmark_cases.md](benchmarks/benchmark_cases.md)
- [benchmark_results.md](benchmarks/benchmark_results.md)

当前样例集体现的行为：

| 模式 | 对比对象 | 当前效果 |
|:---|:---|:---|
| `logs` | 原始日志 / 简单截断 | 保留根因，折叠重复噪声 |
| `rag` | 直接 dump 检索 chunk | 围绕问题排序证据 |
| `code` | 普通文件摘要 | 保留 issue、失败信号、hotspot file 和支持上下文 |

`v0.1.0` 的 benchmark 还很小，适合作为回归检查和展示样例，不代表完整生产评测。

中文 RAG 评测（C-MTEB T2Reranking，需联网下载，数据缓存在 `benchmarks/.cache/`，不入库）：

```powershell
python benchmarks/eval_t2reranking.py --chunks 10 --budget medium
python benchmarks/eval_t2reranking.py --chunks 10 --budget medium --scoring '{"evidence": "chunk"}'
```

在自己的 Dify 知识库上对比（先导出 Dify 命中测试结果和带答案原文的问题清单，格式见脚本说明）：

```powershell
python benchmarks/eval_dify_hits.py --hits hits.json --questions questions.json --budget medium
```

### 最终答案准确率（端到端，含对照组）

问题：压缩、重排之后，大模型的**最终答案**会更准吗？做法：从 C-MTEB T2Reranking 随机抽 100 个中文问题（固定种子 42），每题 10 个候选片段，用 `deepseek-chat`（temperature=0）只根据给定资料作答，再由同一模型对照人工标注的相关片段判对错。五种上下文用同一批题：

| 方案 | 说明 | 上下文 token（中位数） | 答对 | 正确率（95% 区间） |
|:---|:---|---:|---:|:---|
| 不用本项目 | 10 个原始片段直接拼接 | 4603 | 61 | 61%（51–70%） |
| ranked · medium | 本项目，默认排序，输出预算 420 | 390 | 55 | 55%（45–64%） |
| edges · medium | 本项目，两端排布，输出预算 420 | 390 | 49 | 49%（39–59%） |
| ranked · large | 本项目，默认排序，输出预算 800 | 763 | 61 | 61%（51–70%） |
| edges · large | 本项目，两端排布，输出预算 800 | 763 | 59 | 59%（49–68%） |

![最终答案准确率对比](docs/images/answer_accuracy.png)

![各方案上下文长度](docs/images/answer_accuracy_tokens.png)

怎么读这组结果：

- **省 token 是确定的收益。** `large` 档把上下文从约 4600 token 压到约 760 token（少 83%），正确率与不压缩持平（61% 对 61%）。
- **准确率没有被证明提高。** 所有两两对比的符号检验 p 值都大于 0.1，100 题的样本量分不出这几组的差别。不能据此说“用了本项目答案更准”。
- **输出预算从 medium 加到 large：** 正确率 55% → 61%（16 题变对、10 题变错，p=0.33）。方向一致，同时 `eval_t2reranking.py` 显示相关内容进入输出的比例从 68.5% 升到 81.6%。显著性不足，但 medium 档确实偏紧。
- **`evidence_order: "edges"`（Lost in the Middle 两端排布）没有带来提升。** medium 档比默认低 6 个点（2 题变对、8 题变错，p=0.11），large 档低 2 个点（5 对 7，p=0.77）。差异未达显著，但没有任何一组显示它更好，所以默认保持 `ranked`。原因推测：压缩后只剩几百 token，“中间”本来就很短，位置效应很小。

局限：评分员是大模型而非人工；T2Reranking 没有标准答案，只有相关片段，所以“正确”指与相关片段一致；只测了一个模型、一次运行、100 题、中文、10 个候选片段。换模型、换更长的上下文（例如 30 个以上片段）结论可能不同。

复现（会调用 DeepSeek API，约 147 万输入 token，费用以账单为准；所有调用缓存在 `benchmarks/.cache/`，重跑不重复扣费）：

```powershell
python benchmarks/eval_answer_accuracy.py --n 100 --env-file C:/path/to/.env
python benchmarks/plot_answer_accuracy.py
```

原始结果见 [benchmarks/answer_accuracy_results.json](benchmarks/answer_accuracy_results.json)。

---

## 开发

```powershell
python -m pip install -e .[dev,mcp]
python -m pytest -q
python benchmarks/generate_benchmarks.py
```

CI 会在 push 和 pull request 时运行安装、测试和 benchmark 生成检查。

---

## 发布状态

当前版本目标：`v0.1.0`

获取方式：

- 源码仓库：https://gitee.com/wang-longwei777/context-engine
- 尚未发布到 PyPI 或 MCP Registry，请从源码安装。

这个版本适合早期试用、集成测试和开发者工作流验证。它已经具备可复用包结构、测试、文档和评测脚本，但仍然是范围明确的早期 beta。

---

## Roadmap

- 引入 embedding 或 reranker 驱动的 RAG 排序。
- 加强 code hotspot 识别，加入更可靠的结构化代码信号。
- 扩展 benchmark，加入更多真实脏数据样本。
- 发布更易安装的正式包版本。
- 增加更多 Agent Runtime / MCP 集成示例。

