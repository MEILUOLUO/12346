# XinAgent Multi — 多智能体协作搜索平台

一个基于多智能体协作的智能搜索系统，支持**网络搜索**、**数据库查询**、**知识库检索**三种能力，通过动态可信度加权融合多源结果，提供自然语言问答。

## 架构概览

```
用户 (WebSocket)
  └── Server (FastAPI)
        └── Orchestrator (并行调度)
              ├── 网络搜索 Agent   → Tavily / DuckDuckGo
              ├── 数据库查询 Agent → MySQL (NL→SQL)
              └── 知识库检索 Agent → ChromaDB + BM25 混合检索
              └── Fusion (相关性过滤 + 动态权重 + 流式生成)
```

## 功能特性

| 模块 | 说明 |
|------|------|
| 🔍 网络搜索 | 通过 Tavily API 或 DuckDuckGo 搜索互联网信息 |
| 🗄️ 数据库查询 | NL→SQL：自然语言转 SQL，安全校验（只读），在线程池中执行 |
| 📚 知识库检索 | 向量检索 + BM25 关键词检索 → RRF 融合 → LLM 总结 |
| 🧠 融合输出 | 动态可信度 = 基础权重 × 相关性评分，多源冲突时以高权重为准 |
| 💬 零 Agent 模式 | 不选任何子智能体时，LLM 直接从自身知识回答 |
| 🎛️ 前端控制 | 可自由组合 Agent，实时查看运行状态，流式输出 |

## 项目结构

```
sosuo/
├── server.py                  # FastAPI 服务入口 + WebSocket
├── ingest.py                  # 文档导入脚本：文档 → 分块 → 向量化 → BM25
├── frontend/
│   └── index.html             # 前端 UI（原生 HTML/CSS/JS）
├── src/
│   ├── agents/                # 子智能体
│   │   ├── web_search.py      #   网络搜索 (权重 0.5)
│   │   ├── db_query.py        #   数据库查询 (权重 0.9)
│   │   └── kb_retrieval.py    #   知识库检索 (权重 0.8)
│   ├── orchestrator/
│   │   └── main_agent.py      # 并行调度 + 状态推送
│   ├── fusion/
│   │   └── fuser.py           # 相关性检查 + 动态可信度 + 流式融合
│   ├── rag/
│   │   ├── loader.py          #   文档加载 (MD/PDF/DOCX)
│   │   ├── splitter.py        #   文本分块
│   │   ├── embeddings.py      #   向量嵌入
│   │   ├── vector_store.py    #   ChromaDB 存储
│   │   ├── bm25.py            #   BM25 关键词索引
│   │   └── retriever.py       #   混合检索 (向量 + BM25 → RRF)
│   └── logger.py              # 日志配置
├── docs/                      # 知识库文档目录
├── chroma_db/                 # ChromaDB 持久化 + BM25 索引
├── requirements.txt           # Python 依赖
└── .env                       # 环境配置（不提交）
```

## 快速开始

### 1. 环境准备

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

将 `.env` 中的 API key 替换为实际值：

```env
DEEPSEEK_API_KEY=your_key_here
DEEPSEEK_BASE_URL=https://api.deepseek.com

# 数据库（可选 — 仅使用数据库查询 Agent 时需要）
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=agent_read_only
MYSQL_PASSWORD=your_password
MYSQL_DATABASE=your_database

# 网络搜索（可选 — 不配置则使用 DuckDuckGo 降级）
TAVILY_API_KEY=your_key_here

CHROMA_DB_DIR=./chroma_db
```

### 3. 导入知识库文档

将文档放入 `docs/` 目录（支持 `.md` / `.pdf` / `.docx`），然后运行：

```bash
python ingest.py
```

流程：加载文档 → 分块 → 向量化存入 ChromaDB → 构建 BM25 索引。

### 4. 启动服务

```bash
python server.py
```

访问 `http://localhost:8000`，在 Web UI 中选择子智能体组合，输入问题即可。

## 子智能体说明

| Agent | 基础权重 | 功能 | 依赖 |
|-------|---------|------|------|
| 网络搜索 | 0.5 | 搜索互联网获取最新信息 | Tavily API 或 DuckDuckGo |
| 数据库查询 | 0.9 | NL→SQL 只读查询，含安全校验 | MySQL |
| 知识库检索 | 0.8 | 本地文档混合检索 + LLM 总结 | ChromaDB, 需先运行 `ingest.py` |

- **零 Agent 模式**：前端取消所有 Agent 勾选，LLM 直接从自身知识回答。
- 每个 Agent 有 30 秒超时保护。
- 数据库 Agent 包含多重安全校验：只允许 SELECT、禁止关键词过滤、EXPLAIN 预检。

## API

### WebSocket `/ws`

| 消息类型 | 方向 | 说明 |
|----------|------|------|
| `query` | 发送 | `{type, query, session_id, agents}` |
| `new_session` | 发送 | `{type, session_id}` — 清除对话历史 |
| `status` | 接收 | `{agent, status}` — pending/running/done/error |
| `agent_result` | 接收 | `{agent, summary, sources, elapsed_ms}` |
| `fusion_delta` | 接收 | `{content}` — 流式融合输出 |
| `done` | 接收 | 本轮回答结束 |
| `error` | 接收 | `{message}` — 错误信息 |

### HTTP

- `GET /health` — 健康检查
- `GET /` — 前端页面

## 技术栈

- **后端**: FastAPI + WebSocket + asyncio
- **LLM**: DeepSeek (via langchain-openai)
- **向量库**: ChromaDB
- **检索**: BM25 + 向量混合检索 → RRF 融合
- **前端**: 原生 HTML/CSS/JS
- **数据库**: MySQL + pymysql（线程池执行 + conn 复用）
