"""
Phase 2: Advanced SQL Credit Risk Analytics Runner.

Executes all named CTE & Window Function queries in sql/risk_analytics.sql
against data/credit_risk.db and exports clean tables to reports/tables/.
"""

from pathlib import Path
import re
import sqlite3
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SQL_PATH = BASE_DIR / "sql" / "risk_analytics.sql"
DB_PATH = BASE_DIR / "data" / "credit_risk.db"
OUT_DIR = BASE_DIR / "reports" / "tables"


def parse_named_queries(sql_text: str) -> dict[str, str]:
    queries = {}
    blocks = re.split(r"--\s*@name:\s*", sql_text)
    for block in blocks[1:]:
        lines = block.strip().splitlines()
        name = lines[0].strip()
        sql_body = "\n".join(lines[1:]).strip()
        queries[name] = sql_body.split(";")[0].strip() + ";"
    return queries


def run_sql_analytics() -> dict[str, pd.DataFrame]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    queries = parse_named_queries(SQL_PATH.read_text(encoding="utf-8"))

    conn = sqlite3.connect(DB_PATH)
    results = {}
    try:
        for name, query in queries.items():
            df = pd.read_sql_query(query, conn)
            df.to_csv(OUT_DIR / f"sql_{name}.csv", index=False)
            results[name] = df
            print(f"[Phase 2 - SQL] '{name}' -> {len(df)} rows exported")
    finally:
        conn.close()
    return results


if __name__ == "__main__":
    run_sql_analytics()
