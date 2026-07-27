"""数据库查询子智能体 — 权重 0.2。

将自然语言问题转换为 SQL，执行只读查询，并返回 NL 摘要。
"""

import asyncio
import logging
import os
import re
import time
from decimal import Decimal
from datetime import date, datetime
from typing import Any

import pymysql
from langchain_openai import ChatOpenAI

from . import AgentResult

logger = logging.getLogger(__name__)

# ---- SQL 校验正则 ----
# 禁止的关键词（不区分大小写、独立成词）
_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|TRUNCATE|REPLACE|"
    r"GRANT|REVOKE|EXEC|EXECUTE|LOAD|RENAME|SET|LOCK|UNLOCK|"
    r"FLUSH|SHUTDOWN|KILL|CALL|DO|HANDLER)\b",
    re.IGNORECASE,
)
# 检查是否为合法的 SELECT（开头）
_SELECT_PATTERN = re.compile(r"^\s*SELECT\b", re.IGNORECASE)
# 分号检测（允许末尾有一个分号）
_SEMICOLON_PATTERN = re.compile(r";")

# ---- LLM 配置 ----
_LLM_CONFIG = {
    "model": "deepseek-v4-flash",
    "api_key": os.environ.get("DEEPSEEK_API_KEY"),
    "base_url": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    "temperature": 0.1,
}


def _get_llm() -> ChatOpenAI:
    """每次调用创建新的 ChatOpenAI 实例，避免缓存错误配置。"""
    return ChatOpenAI(**_LLM_CONFIG)


# ============================================================
# 辅助函数
# ============================================================


async def _get_connection() -> pymysql.Connection:
    """使用环境变量创建 MySQL 连接（在线程池中执行以避免阻塞事件循环）。"""
    host = os.environ.get("MYSQL_HOST", "localhost")
    port = int(os.environ.get("MYSQL_PORT", "3306"))
    user = os.environ.get("MYSQL_USER", "root")
    password = os.environ.get("MYSQL_PASSWORD", "")
    database = os.environ.get("MYSQL_DATABASE", "")

    if not database:
        raise ValueError("MYSQL_DATABASE 环境变量未设置")

    def _connect():
        return pymysql.connect(
            host=host, port=port, user=user, password=password,
            database=database, charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor,
            connect_timeout=10, read_timeout=30,
        )

    conn = await asyncio.to_thread(_connect)
    logger.info("已连接 MySQL: %s:%s/%s", host, port, database)
    return conn


async def _get_schema(conn: pymysql.Connection) -> str:
    """获取数据库表结构（在线程池中执行以避免阻塞事件循环）。"""

    def _fetch():
        parts: list[str] = []
        with conn.cursor() as cur:
            cur.execute("SHOW TABLES")
            tables = [row[list(row.keys())[0]] for row in cur.fetchall()]
            if not tables:
                return "(数据库中没有表)"
            for table in tables:
                cur.execute(f"DESCRIBE `{table}`")
                columns = cur.fetchall()
                parts.append(f"\nTable: {table}")
                parts.append("Columns:")
                for col in columns:
                    field = col.get("Field", "?")
                    col_type = col.get("Type", "?")
                    null = "NULL" if col.get("Null", "YES").upper() == "YES" else "NOT NULL"
                    key = col.get("Key", "")
                    default = col.get("Default")
                    extra = col.get("Extra", "")
                    extras = []
                    if key:
                        extras.append({"PRI": "PRIMARY KEY", "UNI": "UNIQUE", "MUL": "INDEX"}.get(key, key))
                    if extra:
                        extras.append(extra)
                    if default is not None:
                        extras.append(f"DEFAULT {default}")
                    line = f"  - {field} ({col_type}, {null}"
                    if extras:
                        line += ", " + ", ".join(extras)
                    line += ")"
                    parts.append(line)
        return "\n".join(parts)

    return await asyncio.to_thread(_fetch)


def _validate_sql(sql: str) -> tuple[bool, str]:
    """校验 SQL 语句安全性。

    规则:
        - 必须以 SELECT 开头
        - 不能包含禁止的关键词 (INSERT/UPDATE/DELETE/DROP 等)
        - 不能包含多个语句（分号仅在末尾时允许）
        - 最小长度检查

    Returns:
        (is_valid, error_message)
    """
    stripped = sql.strip()
    if not stripped:
        return False, "SQL 为空"

    # 必须以 SELECT 开头
    if not _SELECT_PATTERN.match(stripped):
        return False, "不是 SELECT 语句"

    # 禁止的关键词
    forbidden = _FORBIDDEN_KEYWORDS.findall(stripped)
    if forbidden:
        return False, f"SQL 包含禁止的关键词: {', '.join(f.upper() for f in forbidden)}"

    # 分号检测：仅允许末尾有一个分号
    semicolons = _SEMICOLON_PATTERN.findall(stripped)
    if len(semicolons) > 1:
        return False, "SQL 包含多条语句（多个分号）"
    if len(semicolons) == 1 and not stripped.endswith(";"):
        return False, "SQL 包含多条语句（分号不在末尾）"

    # 最小长度
    if len(stripped.rstrip(";").strip()) < 7:
        return False, "SQL 语句过短"

    return True, ""


async def _execute_with_explain(conn: pymysql.Connection, sql: str) -> tuple[bool, str]:
    """对 SQL 执行 EXPLAIN 预检（在线程池中执行）。"""
    clean_sql = sql.strip().rstrip(";").strip()

    def _run():
        try:
            with conn.cursor() as cur:
                cur.execute(f"EXPLAIN {clean_sql}")
                cur.fetchall()
            return True, ""
        except pymysql.Error as e:
            return False, f"EXPLAIN 失败: {e}"

    ok, msg = await asyncio.to_thread(_run)
    if ok:
        logger.info("EXPLAIN 预检通过")
    else:
        logger.warning(msg)
    return ok, msg


# ============================================================
# LLM 相关辅助函数
# ============================================================


async def _generate_sql(
    question: str, schema: str, previous_error: str | None = None
) -> str:
    """使用 DeepSeek LLM 从自然语言问题生成 SQL。

    Args:
        question: 用户自然语言问题
        schema: 数据库表结构文本
        previous_error: 上一次生成 SQL 的 EXPLAIN 错误（用于重试）

    Returns:
        生成的 SQL 字符串
    """
    llm = _get_llm()

    if previous_error:
        prompt = f"""你是一位 MySQL SQL 专家。下面的 SQL 生成失败，请根据错误信息修正。

数据库表结构:
{schema}

用户问题: {question}

上一次生成的 SQL EXPLAIN 失败，错误信息: {previous_error}

请修正 SQL 并只返回 SQL 语句本身，不要包含任何其他内容（不要用 markdown 代码块）。"""
    else:
        prompt = f"""你是一位 MySQL SQL 专家。请根据数据库表结构和用户问题生成一条 SELECT 查询。

数据库表结构:
{schema}

用户问题: {question}

要求:
- 只返回 SQL 语句本身，不要包含任何其他内容（不要用 markdown 代码块）
- 只生成 SELECT 查询，不要使用任何其他类型的 SQL
- 使用合适的 WHERE、JOIN、GROUP BY、ORDER BY 等子句
- 如果问题不明确，做出合理假设"""

    # langchain ChatOpenAI 的 ainvoke 是异步的
    response = await llm.ainvoke(prompt)
    sql = str(response.content).strip()
    # 去掉可能的 markdown 代码块标记
    sql = re.sub(r"^```(?:sql)?\s*", "", sql)
    sql = re.sub(r"\s*```$", "", sql)
    return sql.strip()


async def _check_reasonableness(
    question: str, sql: str, rows: list[dict], row_count: int
) -> str:
    """使用 LLM 检查查询结果是否合理。

    触发条件: row_count == 0 或 row_count > 1000

    Returns:
        LLM 的合理性判断描述
    """
    llm = _get_llm()

    # 准备数据样本（最多 5 行用于 LLM 判断）
    sample = rows[:5] if rows else []

    condition = "0 条结果（空结果集）" if row_count == 0 else f"{row_count} 条结果（超过 1000 条）"

    prompt = f"""你是一位数据库查询结果分析专家。请判断以下查询结果是否合理。

原始问题: {question}
执行的 SQL: {sql}
查询返回: {condition}

{f'结果样本（前5行）: {sample}' if sample else ''}

请简要判断:
1. 结果是否合理（相对于原始问题而言）
2. 如果不合理，可能的原因是什么
3. 如果合理，简要说明为什么

请用 2-3 句话概括。"""

    response = await llm.ainvoke(prompt)
    return str(response.content).strip()


async def _summarize(question: str, sql: str, rows: list[dict]) -> str:
    """使用 LLM 对查询结果进行自然语言摘要。

    Args:
        question: 原始自然语言问题
        sql: 执行的 SQL
        rows: 查询结果行（最多 200 行传给 LLM 以避免超长）

    Returns:
        自然语言摘要
    """
    llm = _get_llm()

    total = len(rows)
    sample = rows[:200]

    prompt = f"""你是一位数据分析师。请用自然语言对以下数据库查询结果进行总结。

原始问题: {question}
执行的 SQL: {sql}
结果总行数: {total}
{'(仅显示前200行)' if total > 200 else ''}

数据:
{sample}

请用简洁的中文对查询结果进行总结，重点回答用户的原始问题。如果数据有趋势或值得注意的特点，请一并指出。"""

    response = await llm.ainvoke(prompt)
    return str(response.content).strip()


# ============================================================
# JSON 序列化辅助
# ============================================================


def _serialize_value(v: Any) -> Any:
    """将 MySQL 返回的非 JSON 类型转换为 JSON 可序列化类型。"""
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    return v


def _serialize_rows(rows: list[dict]) -> list[dict]:
    """转换查询结果中所有行的值为 JSON 安全类型。"""
    return [{k: _serialize_value(v) for k, v in row.items()} for row in rows]


# ============================================================
# 主入口
# ============================================================


async def query_db(query: str) -> AgentResult:
    """将自然语言问题转换为 SQL 查询数据库并返回摘要。

    流程:
        1. 连接 MySQL（环境变量配置）
        2. 获取表结构
        3. LLM 生成 SQL
        4. 校验 SQL（只允许 SELECT）
        5. EXPLAIN 预检（失败则重试 1 次）
        6. 执行 SQL
        7. 合理性检查（> 1000 行或空结果时）
        8. LLM 总结
        9. 返回 AgentResult

    Args:
        query: 自然语言问题

    Returns:
        AgentResult 对象
    """
    t0 = time.perf_counter()
    logger.info("数据库查询开始: query=%s...", query[:80])

    conn: pymysql.Connection | None = None

    try:
        # 1. 连接数据库（在线程池中执行）
        conn = await _get_connection()

        # 2. 获取表结构（在线程池中执行）
        schema = await _get_schema(conn)
        logger.info("获取到 %d 个表", schema.count("Table:"))

        # 3. LLM 生成 SQL
        sql = await _generate_sql(query, schema)
        logger.info("LLM 生成 SQL: %s", sql[:200])

        # 4. 校验 SQL
        valid, err_msg = _validate_sql(sql)
        if not valid:
            raise ValueError(f"SQL 校验失败: {err_msg}")

        # 5. EXPLAIN 预检（在线程池中执行）
        ok, explain_err = await _execute_with_explain(conn, sql)
        if not ok:
            # 重试 1 次
            logger.info("EXPLAIN 失败，尝试让 LLM 修正...")
            sql = await _generate_sql(query, schema, previous_error=explain_err)
            logger.info("LLM 修正后 SQL: %s", sql[:200])

            valid, err_msg = _validate_sql(sql)
            if not valid:
                raise ValueError(f"修正后的 SQL 校验失败: {err_msg}")

            ok, explain_err = await _execute_with_explain(conn, sql)
            if not ok:
                raise ValueError(f"SQL EXPLAIN 预检失败（已重试 1 次）: {explain_err}")

        # 6. 执行 SQL（在线程池中执行）
        clean_sql = sql.strip().rstrip(";").strip()

        def _execute():
            with conn.cursor() as cur:
                cur.execute(clean_sql)
                return cur.fetchall()

        rows = await asyncio.to_thread(_execute)
        rows = _serialize_rows(rows)  # Decimal → float, date → str
        row_count = len(rows)
        logger.info("查询返回 %d 行", row_count)

        # 7. 合理性检查（> 1000 行或空结果）
        reasonableness_note = ""
        if row_count == 0 or row_count > 1000:
            logger.info("触发合理性检查 (rows=%d)", row_count)
            reasonableness_note = await _check_reasonableness(query, sql, rows, row_count)

        # 8. LLM 总结
        summary = await _summarize(query, sql, rows)

        # 附加合理性说明
        if reasonableness_note:
            summary = f"{summary}\n\n[合理性检查] {reasonableness_note}"

        # 9. 构建返回
        # 限制 sources 中的行数以避免过大
        source_rows = rows[:200]
        dt = int((time.perf_counter() - t0) * 1000)

        logger.info("数据库查询完成: elapsed=%.1fs rows=%d", dt / 1000, row_count)
        return AgentResult(
            agent="db",
            status="done",
            summary=summary,
            sources=[{"sql": sql, "rows": source_rows, "total_rows": row_count}],
            elapsed_ms=dt,
        )

    except Exception as e:
        dt = int((time.perf_counter() - t0) * 1000)
        logger.error("数据库查询失败: %s", e)
        return AgentResult(
            agent="db",
            status="error",
            error=str(e),
            elapsed_ms=dt,
        )

    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
