"""Orchestrator：并行调度子智能体 + 实时推送状态 + 流式融合输出。"""
import asyncio
import os
import time
import logging
from typing import Callable, Awaitable

from langchain_openai import ChatOpenAI

from ..agents import AgentResult
from ..agents.web_search import search_web
from ..agents.db_query import query_db
from ..agents.kb_retrieval import retrieve_kb
from ..fusion.fuser import fuse_results

logger = logging.getLogger(__name__)

_AGENT_RUNNERS = {
    "web": search_web,
    "db": query_db,
    "kb": retrieve_kb,
}

_BARE_LLM_CONFIG = {
    "model": "deepseek-v4-flash",
    "api_key": os.environ.get("DEEPSEEK_API_KEY"),
    "base_url": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    "temperature": 0.3,
    "streaming": True,
}


async def _bare_llm_reply(
    query: str, history: list[dict], send_msg: Callable[[dict], Awaitable[None]]
) -> str:
    """零 Agent 模式：直接用 LLM 自身知识回答，流式输出。"""
    llm = ChatOpenAI(**_BARE_LLM_CONFIG)
    messages: list[dict] = [
        {"role": "system", "content": "你是一个有帮助的 AI 助手。请用中文简洁回答用户的问题。"},
    ]
    for h in history[-10:]:
        role = "user" if h["role"] == "user" else "assistant"
        messages.append({"role": role, "content": h["content"]})
    messages.append({"role": "user", "content": query})

    full_reply = ""
    async for chunk in llm.astream(messages):
        content = chunk.content
        if isinstance(content, str) and content:
            await send_msg({"type": "fusion_delta", "content": content})
            full_reply += content
    return full_reply


async def orchestrate(
    query: str,
    agents: list[str],
    history: list[dict],
    send_msg: Callable[[dict], Awaitable[None]],
) -> str:
    """主调度函数：并行执行选中的子智能体，流式输出融合结果。返回完整回复文本。"""
    t0 = time.perf_counter()

    # 过滤有效 agent
    valid_agents = [a for a in agents if a in _AGENT_RUNNERS]
    logger.info("收到查询: agents=%s (有效=%s) query=%s...", agents, valid_agents, query[:50])

    # ── 零 Agent 模式：LLM 直接从自身知识回答 ──
    if not valid_agents:
        full_reply = await _bare_llm_reply(query, history, send_msg)
        dt = int((time.perf_counter() - t0) * 1000)
        logger.info("零Agent回答完成: total_elapsed=%.1fs", dt / 1000)
        await send_msg({"type": "done"})
        return full_reply

    # ── 正常模式：调度子智能体 ──
    for a in agents:
        await send_msg({"type": "status", "agent": a, "status": "pending"})

    async def _run_one(agent: str) -> AgentResult:
        await send_msg({"type": "status", "agent": agent, "status": "running"})
        runner = _AGENT_RUNNERS[agent]
        try:
            result = await asyncio.wait_for(runner(query), timeout=30)
        except asyncio.TimeoutError:
            result = AgentResult(
                agent=agent, status="error",
                error="查询超时 (30s)", elapsed_ms=30000,
            )
        except Exception as e:
            logger.error("子智能体异常: agent=%s error=%s", agent, e)
            result = AgentResult(
                agent=agent, status="error",
                error=str(e), elapsed_ms=0,
            )
        await send_msg({
            "type": "agent_result",
            "agent": agent,
            "summary": result.summary,
            "sources": result.sources,
            "elapsed_ms": result.elapsed_ms,
        })
        return result

    results: list[AgentResult] = await asyncio.gather(
        *[_run_one(a) for a in agents]
    )

    # 融合并流式输出
    full_reply = ""
    async for token in fuse_results(query, results, history):
        await send_msg({"type": "fusion_delta", "content": token})
        full_reply += token

    dt = int((time.perf_counter() - t0) * 1000)
    logger.info("查询完成: total_elapsed=%.1fs", dt / 1000)
    await send_msg({"type": "done"})
    return full_reply
