from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

FIXTURES_PATH = Path(__file__).parent / "envs" / "fixtures" / "sql_ops.json"
FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|trigger)\b",
    re.IGNORECASE,
)


class SqlFixtureError(ValueError):
    """Raised when a submitted query is invalid or a fixture is malformed."""


def load_fixtures() -> dict[str, Any]:
    if not FIXTURES_PATH.exists():
        return {}
    data = json.loads(FIXTURES_PATH.read_text())
    return data.get("databases", {})


def validate_readonly_sql(sql: str) -> str:
    text = sql.strip()
    if not text:
        raise SqlFixtureError("empty SQL query")
    if text.endswith(";"):
        text = text[:-1].strip()
    if not text:
        raise SqlFixtureError("empty SQL query")
    if ";" in text:
        raise SqlFixtureError("only a single statement is allowed")
    if FORBIDDEN_SQL.search(text):
        raise SqlFixtureError("only read-only SELECT/WITH queries are allowed")
    lowered = text.lstrip().lower()
    if not (
        lowered.startswith("select ")
        or lowered.startswith("select\n")
        or lowered.startswith("with ")
    ):
        raise SqlFixtureError("query must start with SELECT or WITH")
    return text


def run_readonly_query(fixture_id: str, sql: str) -> list[list[Any]]:
    databases = load_fixtures()
    database = databases.get(fixture_id)
    if not database:
        raise SqlFixtureError(f"unknown fixture {fixture_id!r}")
    query = validate_readonly_sql(sql)
    connection = sqlite3.connect(":memory:")
    try:
        for table, spec in database.get("tables", {}).items():
            columns = spec["columns"]
            column_sql = ", ".join(f'"{name}"' for name in columns)
            connection.execute(f'CREATE TABLE "{table}" ({column_sql})')
            placeholders = ", ".join("?" for _ in columns)
            connection.executemany(
                f'INSERT INTO "{table}" VALUES ({placeholders})',
                [tuple(row) for row in spec.get("rows", [])],
            )
        connection.execute("PRAGMA query_only = ON")
        ticks = 0

        def progress() -> int:
            nonlocal ticks
            ticks += 1
            return 1 if ticks > 5000 else 0

        connection.set_progress_handler(progress, 1000)
        cursor = connection.execute(query)
        return [list(row) for row in cursor.fetchall()]
    except sqlite3.Error as exc:
        raise SqlFixtureError(f"SQL error: {exc}") from exc
    finally:
        connection.close()


def normalize_cell(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def rows_match(expected: list[list[Any]], actual: list[list[Any]], *, ordered: bool) -> bool:
    left = [[normalize_cell(cell) for cell in row] for row in expected]
    right = [[normalize_cell(cell) for cell in row] for row in actual]
    if ordered:
        return left == right
    return sorted(left, key=lambda row: json.dumps(row, sort_keys=True)) == sorted(
        right, key=lambda row: json.dumps(row, sort_keys=True)
    )
