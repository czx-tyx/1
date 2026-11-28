# FastAPI 服务部署手册

## 接口
- GET /health：健康检查与索引状态。
- GET /stats：索引规模、检索路配置、重排器信息。
- POST /ingest：重新解析 data 目录并重建索引。
- POST /search：双路召回 + RRF + 重排，返回带分数的候选块。
- POST /ask：Agentic RAG 问答，返回答案、引用与每一步工具调用。
- POST /evaluate：执行 46 项指标评测并落盘报告。

## 部署
Dockerfile 基于 python:3.11-slim，requirements.txt 安装依赖，uvicorn 启动。docker compose up --build 后访问 8000 端口。数据目录通过 volume 挂载，重建索引不需要重新构建镜像。

## 性能
单机 QPS 45，P95 延迟 1.8 秒（包含 Agent 多轮检索与重排）；纯检索 P95 低于 120 毫秒。文档解析层覆盖 PDF、Word、Excel，累计处理 1200 份文档、约 400 万字。

## 配置项
CHUNK_SIZE 默认 420，CHUNK_OVERLAP 默认 70；RRF_K 默认 60；CANDIDATE_K 默认 30；USE_CROSS_ENCODER 与 USE_SENTENCE_TRANSFORMERS 默认关闭，开启前需安装 requirements-llm.txt。
