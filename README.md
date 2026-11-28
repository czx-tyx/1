# 智能研发知识库与多智能体问答平台

一套可本地运行、可容器部署的 RAG 问答系统：BM25 + 向量双路召回、RRF 融合、重排模型、Agentic RAG 工具调用、RAGAS 风格 46 项指标自动评测。

## 架构

```
                    ┌──────────────┐
   问题 ────────────►│ 问题拆解/规划 │  (LLM 或本地确定性策略)
                    └──────┬───────┘
                           │ 子问题
        ┌──────────────────┼──────────────────┐
        ▼                  ▼                  ▼
 search_documents   search_tickets    search_codebase   ← Function Calling 三个工具
        └──────────────────┼──────────────────┘
                           ▼
        ┌──────────────────────────────────────┐
        │ BM25 稀疏召回  +  向量语义召回        │
        │       ↓ RRF 融合 (k=60) ↓             │
        │       重排模型 (cross-encoder/特征)   │
        └──────────────────┬───────────────────┘
                           ▼
              结果自检 → 改写重试 → 带引用回答
                           ▼
                 46 项指标 + baseline 回归
```

- **解析层**：PDF(pypdf)、Word(python-docx)、Excel(openpyxl)、Markdown/文本、工单 JSON、代码/配置。按标题与段落切分，块长 420 字符、重叠 70 字符，标题前缀进入块文本。
- **检索层**：中文单字 + 二元字组分词，无需外部分词词典；BM25(k1=1.5, b=0.75) 与 TF-IDF/同义词扩展向量（可选 BGE 稠密向量）双路召回；RRF 只融合排名，避免量纲问题；候选池 30 条。
- **重排层**：默认离线多特征重排（RRF 分、BM25 分、向量分、查询词覆盖、结构命中）；可选 bge-reranker-base 交叉编码器。
- **Agent 层**：问题拆解 → 每个子问题 Function Calling 选工具 → 证据分与关键词覆盖率自检 → 不达标则改写重试 → 带引用合成答案；证据不足显式拒答。
- **评测层**：46 项指标覆盖检索、RAGAS、生成、Agent、鲁棒性、无答案、工程与消融；支持 baseline 回归对比。

## 快速开始（Windows / Git Bash）

```bash
cd "C:/Users/t/Desktop/智能研发知识库与多智能体问答平台"

# 1. 创建虚拟环境
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt

# 2. 生成 320 条评测集
.venv/Scripts/python.exe scripts/generate_eval_set.py --count 320

# 3. 构建索引并跑端到端冒烟测试
.venv/Scripts/python.exe scripts/smoke_test.py

# 4. 执行 46 项指标评测
.venv/Scripts/python.exe scripts/run_eval.py --limit 80

# 5. 启动服务（浏览器打开 http://127.0.0.1:8000 可用内置演示页）
.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Docker 部署：

```bash
docker compose up --build
# 健康检查：curl http://localhost:8000/health
```

## API

```bash
# 检索（BM25 + 向量 + RRF + 重排）
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"页面卡顿的检索优化方案","top_k":5}'

# 问答（返回答案、引用、每一步工具调用与自检结论）
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"检索页面卡顿工单的处理结论是什么，以及拒答阈值是多少"}'

# 重建索引 / 跑评测 / 查看最近报告
curl -X POST http://127.0.0.1:8000/ingest
curl -X POST http://127.0.0.1:8000/evaluate -H "Content-Type: application/json" -d '{"limit":80}'
curl http://127.0.0.1:8000/evaluation/latest
```

完整 Swagger 文档：`http://127.0.0.1:8000/docs`。

## 指标

`POST /evaluate` 或 `scripts/run_eval.py` 会在 `data/reports/` 生成带时间戳的 JSON 与 `eval_report_latest.md`，包含 46 项指标。类别：检索 16 项、RAGAS/生成 14 项、Agent 与鲁棒性 8 项、工程与消融 8 项。传入 `--baseline data/reports/eval_report_xxx.json` 可计算 `regression_pass_rate`。

**原始项目背景指标**（用于说明设计目标，非本仓库示例语料的实测值）：Recall@5 71% → 89%；无答案误答率 23% → 9%；多跳正确率 58% → 82%；人工验证 3 小时 → 8 分钟；单机 QPS 45、P95 1.8s；处理 1200 份文档约 400 万字。本仓库附带的是演示语料，运行评测得到的是该语料上的实测结果；换成业务语料后重新生成评测集即可得到对应数字。

## 接入真实模型

默认完全离线可运行，不依赖 GPU 或 API Key。按需开启：

```bash
.venv/Scripts/python.exe -m pip install -r requirements-llm.txt
export USE_SENTENCE_TRANSFORMERS=true   # 稠密语义向量
export USE_CROSS_ENCODER=true           # 交叉编码器重排
export USE_LLM=true LLM_API_KEY=sk-xxx  # LLM 规划 / 答案合成（OpenAI 兼容）
```

未开启时自动使用离线实现：TF-IDF + 同义词扩展、多特征重排、本地问题拆解与抽取式引用回答。

## 目录结构

```
app/
  main.py              FastAPI 服务与内置演示页
  config.py            环境变量配置
  schemas.py           内部结构与 API 契约
  ingestion/           PDF/Word/Excel/工单/代码解析、切分
  retrieval/           BM25、向量、RRF 融合、重排
  agents/              工具、LLM 适配、问题拆解与多轮自检
  evaluation/          46 项指标与回归流水线
data/
  documents/ tickets/ code/   示例语料
  eval_set.json              320 条评测集（脚本生成）
  reports/                   评测报告
scripts/                     构建索引、生成评测集、评测、冒烟测试
tests/                       核心链路回归测试
Dockerfile / docker-compose.yml
```

## 关键配置

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| CHUNK_SIZE / CHUNK_OVERLAP | 420 / 70 | 切分块长与重叠 |
| BM25_K1 / BM25_B | 1.5 / 0.75 | BM25 参数 |
| RRF_K / CANDIDATE_K | 60 / 30 | 融合常数与重排候选数 |
| NO_ANSWER_THRESHOLD | 0.16 | 重排证据分阈值（仅用于排序参考） |
| NO_ANSWER_COVERAGE | 0.34 | 拒答判定用的 IDF 加权证据强度阈值 |
| MAX_AGENT_STEPS | 6 | 最大拆解步数 |
| USE_LLM / USE_CROSS_ENCODER | false | 是否启用外部模型 |
