"""多智能体协作搜索系统 — FastAPI 服务入口。"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

load_dotenv()

from src.logger import setup_logging, get_logger
from src.orchestrator.main_agent import orchestrate

setup_logging()
logger = get_logger("server")

# Session 存储: {session_id: [{"role": "user/assistant", "content": "..."}]}
_sessions: dict[str, list[dict]] = {}
_MAX_HISTORY = 10  # 最多 10 条消息（5 轮对话）


def _add_to_history(session_id: str, role: str, content: str) -> list[dict]:
    """添加消息到 session 历史，应用滑动窗口。"""
    if session_id not in _sessions:
        _sessions[session_id] = []
    _sessions[session_id].append({"role": role, "content": content})
    while len(_sessions[session_id]) > _MAX_HISTORY:
        _sessions[session_id] = _sessions[session_id][2:]
        logger.debug("session=%s 历史超限，移除最早一轮", session_id)
    return _sessions[session_id]


def _get_history(session_id: str) -> list[dict]:
    """获取 session 历史，不存在则返回空列表。"""
    return _sessions.get(session_id, [])


def _new_session() -> str:
    """生成新的 session_id。"""
    import uuid
    return str(uuid.uuid4())[:8]


def create_app() -> FastAPI:
    app = FastAPI(
        title="XinAgent Multi — 多智能体协作搜索",
        version="0.1.0",
    )

    @app.get("/health")
    async def health():
        return {"status": "ok", "service": "xinagent-multi"}

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await ws.accept()
        logger.info("WebSocket 连接已建立: %s", ws.client)

        try:
            while True:
                data = await ws.receive_json()
                msg_type = data.get("type")

                if msg_type == "new_session":
                    session_id = _new_session()
                    _sessions.pop(data.get("session_id", ""), None)
                    await ws.send_json({
                        "type": "done",
                        "session_id": session_id,
                    })
                    continue

                if msg_type == "query":
                    session_id = data.get("session_id", _new_session())
                    query = data.get("query", "").strip()
                    agents = data.get("agents", ["web", "db", "kb"])

                    if not query:
                        await ws.send_json({
                            "type": "error",
                            "message": "请输入问题",
                        })
                        continue

                    history = _get_history(session_id)

                    async def send_msg(msg: dict):
                        msg["session_id"] = session_id
                        await ws.send_json(msg)

                    logger.info("处理查询: session=%s agents=%s", session_id, agents)
                    full_reply = await orchestrate(query, agents, history, send_msg)

                    # 保存历史
                    _add_to_history(session_id, "user", query)
                    if full_reply:
                        _add_to_history(session_id, "assistant", full_reply)

        except WebSocketDisconnect:
            logger.info("WebSocket 连接断开: %s", ws.client)
        except Exception as e:
            logger.error("WebSocket 错误: %s", e, exc_info=True)

    # 静态文件
    frontend_dir = Path(__file__).parent / "frontend"
    if frontend_dir.exists():
        @app.get("/")
        async def index():
            return FileResponse(frontend_dir / "index.html")

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
