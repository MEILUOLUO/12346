"""网络搜索子智能体 — 权重 0.5。"""
import os
import time
import logging
import httpx
from . import AgentResult

logger = logging.getLogger(__name__)
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")

_TAVILY_URL = "https://api.tavily.com/search"
_DDG_URL = "https://html.duckduckgo.com/html/"


async def search_web(query: str) -> AgentResult:
    """搜索网络，返回摘要和来源链接。

    优先使用 Tavily Search API，失败或未配置时降级到 DuckDuckGo。
    """
    t0 = time.perf_counter()
    logger.info("开始网络搜索: query=%s...", query[:50])

    try:
        if TAVILY_API_KEY:
            result = await _search_tavily(query)
        else:
            logger.info("TAVILY_API_KEY 未配置，使用 DuckDuckGo")
            result = await _search_duckduckgo(query)
    except Exception as e:
        logger.error("网络搜索失败: %s", e)
        dt = int((time.perf_counter() - t0) * 1000)
        return AgentResult(
            agent="web", status="error",
            error=f"搜索失败: {str(e)}", elapsed_ms=dt,
        )

    dt = int((time.perf_counter() - t0) * 1000)
    result.elapsed_ms = dt
    logger.info("网络搜索完成: elapsed=%.1fs results=%d", dt / 1000, len(result.sources))
    return result


async def _search_tavily(query: str) -> AgentResult:
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            _TAVILY_URL,
            json={"api_key": TAVILY_API_KEY, "query": query,
                   "search_depth": "basic", "max_results": 5},
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        sources = [{"title": r.get("title", ""), "url": r.get("url", ""),
                     "snippet": r.get("content", "")} for r in results]
        summary_parts = [f"- {s['title']}: {s['snippet'][:200]}" for s in sources[:3]]
        summary = "\n".join(summary_parts) if summary_parts else "未找到相关网络信息。"
        return AgentResult(agent="web", status="done", summary=summary, sources=sources)


async def _search_duckduckgo(query: str) -> AgentResult:
    from bs4 import BeautifulSoup
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        resp = await client.get(_DDG_URL, params={"q": query})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        sources: list[dict] = []
        for el in soup.select(".result")[:5]:
            title_el = el.select_one(".result__title")
            snippet_el = el.select_one(".result__snippet")
            link_el = el.select_one(".result__url")
            if title_el:
                sources.append({
                    "title": title_el.get_text(strip=True),
                    "url": link_el.get_text(strip=True) if link_el else "",
                    "snippet": snippet_el.get_text(strip=True) if snippet_el else "",
                })
        summary_parts = [f"- {s['title']}: {s['snippet'][:200]}" for s in sources[:3]]
        summary = "\n".join(summary_parts) if summary_parts else "未找到相关网络信息。"
        return AgentResult(agent="web", status="done", summary=summary, sources=sources)
