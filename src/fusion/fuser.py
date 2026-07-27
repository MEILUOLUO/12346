"""加权融合器：动态可信度 + 相关性过滤 + 流式生成。

- 单源：直接基于该源回答，不标注可信度
- 多源：相关性评分 → 动态权重 → 相关源融合 / 无关源入备注栏
"""
import json
import os
import re
import logging
from typing import AsyncGenerator

from langchain_openai import ChatOpenAI

from ..agents import AgentResult

logger = logging.getLogger(__name__)

# ── 基础权重 ──
_BASE_WEIGHTS = {"web": 0.5, "db": 0.9, "kb": 0.8}
_RELEVANCE_THRESHOLD = 0.3

_LLM_CONFIG = {
    "model": "deepseek-v4-flash",
    "api_key": os.environ.get("DEEPSEEK_API_KEY"),
    "base_url": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    "temperature": 0.3,
    "streaming": True,
}

_CHECK_LLM_CONFIG = {**_LLM_CONFIG, "streaming": False, "temperature": 0.0}

_SYSTEM_PROMPT = (
    "你是一个严谨的信息综合助手。\n\n"
    "核心规则：\n"
    "1. 只综合【相关源】中的内容来回答用户问题，以高可信度来源为准\n"
    "2. 【无关源（备注）】中的内容与问题无关——禁止展开、禁止引用其具体数据、禁止将其内容混入回答。"
    "仅在回答最后用 1-2 句注明「以下来源与本次问题无关，未纳入综合」，列出名称即可\n"
    "3. 当相关源之间有冲突时，以动态可信度高者为准，并说明分歧\n"
    "4. 每个结论注明来源（如「数据库查询显示…」「知识库文档指出…」）\n"
    "5. 动态可信度 = 基础权重 × 与当前问题的相关性评分。高可信度来源优先采纳，低可信度来源仅供参考。"
    "若某来源的可信度因相关性低而被显著削弱，请在引用时注明"
)


# ── 辅助 ──

def _label(agent: str) -> str:
    return {"web": "网络搜索", "db": "数据库查询", "kb": "知识库检索"}.get(agent, agent)


def _format_sources(agent: str, sources: list[dict]) -> str:
    if not sources:
        return ""
    if agent == "web":
        lines = [f"  来源: {s.get('title', '')} ({s.get('url', '')})" for s in sources[:3]]
    elif agent == "db":
        lines = [f"  SQL: {s.get('sql', '')} (返回 {s.get('rows', 0)} 行)" for s in sources]
    elif agent == "kb":
        lines = [f"  来源: {s.get('source', '')}" for s in sources[:3]]
    else:
        lines = []
    return "\n".join(lines) + "\n" if lines else ""


# ── 相关性检查 ──

async def _check_relevance(query: str, results: list[AgentResult]) -> dict[str, float]:
    """批量判断各子智能体结果与用户问题的相关性。"""
    if not results:
        return {}

    llm = ChatOpenAI(**_CHECK_LLM_CONFIG)

    items: list[str] = []
    for i, r in enumerate(results):
        label = _label(r.agent)
        if r.status == "error":
            items.append(f"[{i}] {label}: 获取失败")
        else:
            items.append(f"[{i}] {label}: {r.summary[:300]}")

    prompt = (
        "判断以下各信息源与用户问题的相关度，给出 0.0（完全无关）到 1.0（高度相关）的分数。\n"
        f"用户问题: {query}\n\n"
        + "\n".join(items)
        + "\n\n只返回 JSON，格式: {\"0\": 0.8, \"1\": 0.2, ...}"
    )

    try:
        resp = await llm.ainvoke(prompt)
        text = resp.content.strip()
        match = re.search(r"\{[^}]+\}", text)
        if match:
            scores = json.loads(match.group())
            agent_list = [r.agent for r in results]
            result_map: dict[str, float] = {}
            for idx_str, score in scores.items():
                idx = int(idx_str)
                if 0 <= idx < len(agent_list):
                    result_map[agent_list[idx]] = max(0.0, min(1.0, float(score)))
            return result_map
    except Exception as e:
        logger.warning("相关性检查失败，回退为全部相关: %s", e)

    return {r.agent: 1.0 for r in results}


# ── 流式输出辅助 ──

async def _stream(
    user_prompt: str, history: list[dict], system: bool = False
) -> AsyncGenerator[str, None]:
    """调用 LLM 流式生成。"""
    llm = ChatOpenAI(**_LLM_CONFIG)
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": _SYSTEM_PROMPT})
    for h in history[-10:]:
        role = "user" if h["role"] == "user" else "assistant"
        messages.append({"role": role, "content": h["content"]})
    messages.append({"role": "user", "content": user_prompt})

    async for chunk in llm.astream(messages):
        content = chunk.content
        if isinstance(content, str) and content:
            yield content


# ── 主入口 ──

async def fuse_results(
    query: str,
    results: list[AgentResult],
    history: list[dict],
) -> AsyncGenerator[str, None]:
    """动态可信度 + 相关性过滤 + 流式融合。"""
    total = len(results)

    # ── 单源模式：直接用那个源回答，不标注可信度 ──
    if total == 1:
        r = results[0]
        if r.status == "error":
            prompt = (
                f"以下信息源获取失败: {r.error}\n"
                f"请根据你自身的知识回答用户问题。\n\n用户问题: {query}"
            )
        else:
            prompt = (
                f"以下是一个信息源对用户问题的回答:\n\n"
                f"【{_label(r.agent)}】\n{r.summary}\n"
                f"{_format_sources(r.agent, r.sources)}\n\n"
                f"请基于以上信息用中文回答用户问题。\n用户问题: {query}"
            )
        async for token in _stream(prompt, history):
            yield token
        return

    # ── 多源模式：相关性检查 + 动态权重 ──
    relevance = await _check_relevance(query, results)
    logger.info("相关性评分: %s", relevance)

    relevant: list[AgentResult] = []
    irrelevant: list[AgentResult] = []
    dynamic_weights: dict[str, float] = {}

    for r in results:
        rel = relevance.get(r.agent, 1.0)
        base = _BASE_WEIGHTS.get(r.agent, 0.5)
        dynamic_weights[r.agent] = round(base * rel, 2)
        if rel >= _RELEVANCE_THRESHOLD:
            relevant.append(r)
        else:
            irrelevant.append(r)

    # ── 仅一个相关源且无无关源 → 简化，不列可信度 ──
    if len(relevant) == 1 and len(irrelevant) == 0:
        r = relevant[0]
        if r.status == "error":
            prompt = (
                f"信息源获取失败: {r.error}\n"
                f"请根据你自身的知识回答。\n\n用户问题: {query}"
            )
        else:
            prompt = (
                f"以下是一个信息源对用户问题的回答:\n\n"
                f"【{_label(r.agent)}】\n{r.summary}\n"
                f"{_format_sources(r.agent, r.sources)}\n\n"
                f"请基于以上信息用中文回答用户问题。\n用户问题: {query}"
            )
        async for token in _stream(prompt, history):
            yield token
        return

    # ── 多相关源模式：动态权重 + 备注栏 ──
    relevant_sections: list[str] = []
    for r in relevant:
        w = int(dynamic_weights[r.agent] * 100)
        if r.status == "error":
            relevant_sections.append(
                f"【{_label(r.agent)}】(动态可信度: {w}%)\n获取失败: {r.error}\n"
            )
        else:
            relevant_sections.append(
                f"【{_label(r.agent)}】(动态可信度: {w}%)\n"
                f"摘要: {r.summary}\n"
                f"{_format_sources(r.agent, r.sources)}"
            )

    notes_sections: list[str] = []
    for r in irrelevant:
        w = int(dynamic_weights[r.agent] * 100)
        if r.status == "error":
            notes_sections.append(
                f"【{_label(r.agent)}】(动态可信度: {w}%，已降级为备注)\n获取失败: {r.error}"
            )
        else:
            notes_sections.append(
                f"【{_label(r.agent)}】(动态可信度: {w}%，已降级为备注)\n"
                f"摘要: {r.summary[:200]}"
            )

    main_body = (
        "## 相关源（用于综合回答）\n\n"
        + ("\n\n".join(relevant_sections) if relevant_sections else "（无相关源）")
        + "\n\n## 无关源（备注）\n\n"
        + ("\n\n".join(notes_sections) if notes_sections else "（无）")
    )

    fusion_prompt = f"{main_body}\n\n用户问题: {query}"

    async for token in _stream(fusion_prompt, history, system=True):
        yield token
