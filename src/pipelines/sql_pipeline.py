import sqlite3
import sys
import time

import sqlglot
from sqlglot import exp

from generator.llm_client import LLMClient
from generator.sql_generator import SQLGenerator, fill
from utils.schema_loader import SchemaLoader, connect_read_only, load_sql_config

# Statement types that change data or the database; any of these anywhere = rejected
FORBIDDEN = tuple(getattr(exp, n) for n in
                  ("Insert", "Update", "Delete", "Merge", "Drop", "Create", "Alter", "AlterTable",
                   "TruncateTable", "Command", "Pragma", "Attach", "Detach", "Transaction", "Commit")
                  if hasattr(exp, n))
READ_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except)


class UnsafeQuery(Exception):
    # Raised for safety violations: never retried, the pipeline refuses instead
    pass


class SQLValidator:
    # Checks a query with a real SQL parser before it touches the database
    def __init__(self, allowed: dict, dialect: str = "sqlite", row_limit: int = 100, excluded=()):
        self.allowed = allowed                                     # {table: {columns}} from the schema loader
        self.excluded = {t.lower() for t in excluded}             # sensitive tables: hard block
        self.dialect = dialect
        self.row_limit = row_limit

    def validate(self, sql: str) -> str:
        # Returns a clean, limited query, or raises: ValueError (fixable) / UnsafeQuery (refuse)
        try:
            statements = sqlglot.parse(sql, read=self.dialect)
        except sqlglot.errors.ParseError as e:
            raise ValueError(f"SQL syntax error: {str(e).splitlines()[0]}")
        statements = [s for s in statements if s is not None]
        if len(statements) != 1:
            raise UnsafeQuery(f"expected exactly 1 statement, got {len(statements)}")
        tree = statements[0]

        # Read-only: the top must be a SELECT and nothing inside may modify anything
        if not isinstance(tree, READ_ROOTS):
            raise UnsafeQuery(f"only SELECT queries are allowed, got {tree.key.upper()}")
        bad = next(tree.find_all(*FORBIDDEN), None) if FORBIDDEN else None
        if bad is not None:
            raise UnsafeQuery(f"forbidden operation inside the query: {bad.key.upper()}")

        # Tables: excluded ones are a safety block; invented ones are a fixable mistake
        ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
        used = {t.name.lower() for t in tree.find_all(exp.Table)} - ctes
        if used & self.excluded:
            raise UnsafeQuery(f"table not allowed: {', '.join(sorted(used & self.excluded))}")
        unknown = used - set(self.allowed)
        if unknown:
            raise ValueError(f"no such table: {', '.join(sorted(unknown))}")

        # Every column must exist in one of the tables used (or be an alias made in the query)
        known_cols = set().union(*(self.allowed[t] for t in used)) if used else set()
        aliases = {a.alias.lower() for a in tree.find_all(exp.Alias)}
        for col in tree.find_all(exp.Column):
            name = col.name.lower()
            if name and name not in known_cols and name not in aliases:
                raise ValueError(f"no such column: {col.sql()}")

        # Cap the rows: add LIMIT if the query has none
        if isinstance(tree, exp.Select) and not tree.args.get("limit"):
            tree = tree.limit(self.row_limit)
        return tree.sql(dialect=self.dialect)


class SafeExecutor:
    # Runs one validated SELECT on a read-only connection, with a time limit and a row cap
    def __init__(self, db_path: str, timeout_s: float = 10, row_limit: int = 100):
        self.conn = connect_read_only(db_path)
        self.timeout_s = timeout_s
        self.row_limit = row_limit

    def run(self, sql: str) -> dict:
        deadline = time.monotonic() + self.timeout_s
        # Called every 10,000 SQLite steps; returning True aborts the query
        self.conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        try:
            self.conn.execute(f"EXPLAIN QUERY PLAN {sql}")         # dry run: plans the query, reads no data
            cur = self.conn.execute(sql)                           # execute(): one statement only, ever
            columns = [d[0] for d in cur.description]
            rows = cur.fetchmany(self.row_limit + 1)               # +1 tells us if there were more
            return {"columns": columns, "rows": rows[:self.row_limit],
                    "truncated": len(rows) > self.row_limit}
        except sqlite3.OperationalError as e:
            if "interrupted" in str(e):
                raise TimeoutError(f"query took longer than {self.timeout_s}s")
            raise
        finally:
            self.conn.set_progress_handler(None, 0)


def format_table(columns: list, rows: list, max_rows: int) -> str:
    # Markdown table built by code, so the numbers are exactly what the database returned
    def cell(v):
        return f"{v:,.2f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows[:max_rows]]
    return "\n".join(lines)


class SQLPipeline:
    # Question -> schema -> SQL -> validate -> execute -> summarise, with a bounded retry loop
    def __init__(self, cfg_path="config/settings.yaml", llm=None):
        cfg = load_sql_config(cfg_path)
        self.cfg = cfg
        self.llm = llm or LLMClient()
        self.schema = SchemaLoader(cfg_path)                        # read once at start-up
        self.generator = SQLGenerator(self.schema.describe(), cfg["dialect"], llm=self.llm)
        self.validator = SQLValidator(self.schema.allowed(), cfg["dialect"], cfg["row_limit"],
                                      excluded=cfg.get("exclude_tables", []))
        self.executor = SafeExecutor(cfg["db_path"], cfg["timeout_s"], cfg["row_limit"])
        with open("prompts/sql_summary.txt", encoding="utf-8") as f:
            self.summary_template = f.read()

    def _result(self, status, question, answer, attempts, sql=None, data=None):
        return {"status": status, "question": question, "answer": answer, "sql": sql,
                "columns": data["columns"] if data else [], "rows": data["rows"] if data else [],
                "truncated": data["truncated"] if data else False, "attempts": attempts}

    def ask(self, question: str) -> dict:
        attempts = []                                              # every try is logged: sql + error
        out = self.generator.generate(question)
        for n in range(self.cfg["max_retries"]):
            sql = out["sql"]
            if sql is None:
                return self._result("refused", question,
                                    "This question can't be answered from the database.", attempts)
            try:
                clean = self.validator.validate(sql)
                data = self.executor.run(clean)
            except UnsafeQuery as e:
                # Safety violations are never retried: refuse and log
                attempts.append({"sql": sql, "error": f"blocked: {e}"})
                return self._result("blocked", question,
                                    "I can only run read-only queries on the allowed tables.", attempts, sql)
            except (ValueError, sqlite3.Error, TimeoutError) as e:
                attempts.append({"sql": sql, "error": str(e)})
                if n + 1 < self.cfg["max_retries"]:
                    out = self.generator.fix(question, sql, str(e))   # send the error back
                continue
            attempts.append({"sql": clean, "error": None})
            return self._result("ok", question, self.summarise(question, clean, data), attempts, clean, data)

        return self._result("failed", question,
                            "I couldn't build a working query for this question.", attempts)

    def summarise(self, question: str, sql: str, data: dict) -> str:
        if not data["rows"]:
            return "No matching rows were found in the database."  # no LLM call for an empty result
        shown = min(len(data["rows"]), self.cfg["summary_rows"])
        total = f"{len(data['rows'])}+" if data["truncated"] else str(len(data["rows"]))
        prompt = fill(self.summary_template, question=question, sql=sql, shown=shown, total=total,
                      table=format_table(data["columns"], data["rows"], shown))
        return self.llm.generate(prompt).strip()


def print_result(r: dict):
    print(f"Question: {r['question']}\nStatus: {r['status']}\n")
    for i, a in enumerate(r["attempts"], start=1):
        print(f"Attempt {i}: {a['error'] or 'ok'}\n  {a['sql']}\n")
    if r["rows"]:
        print(format_table(r["columns"], r["rows"], 20))
        if r["truncated"] or len(r["rows"]) > 20:
            print(f"(showing 20 of {len(r['rows'])}{'+' if r['truncated'] else ''} rows)")
        print()
    print(f"Answer: {r['answer']}")


if __name__ == "__main__":
    # Run from src/:  python -m pipelines.sql_pipeline "Show total sales by artist for 2013"
    question = " ".join(sys.argv[1:]) or "Show total sales by artist for 2023"
    print_result(SQLPipeline().ask(question))