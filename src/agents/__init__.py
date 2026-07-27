"""Agent 共享类型定义。"""
from dataclasses import dataclass, field


@dataclass
class AgentResult:
    """子智能体统一返回类型。"""
    agent: str                        # "web" | "db" | "kb"
    status: str                       # "done" | "error"
    summary: str = ""                 # NL 总结文本
    sources: list[dict] = field(default_factory=list)  # 来源引用
    elapsed_ms: int = 0               # 耗时（毫秒）
    error: str | None = None          # 错误描述（status="error" 时）
