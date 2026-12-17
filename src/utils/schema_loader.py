import sqlite3
import sys

import yaml


def load_sql_config(path="config/settings.yaml"):
    # Read the sql: block from config
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["sql"]


def connect_read_only(db_path: str) -> sqlite3.Connection:
    # mode=ro: the database itself refuses every write, whatever SQL arrives
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


class SchemaLoader:
    # Reads tables, columns, keys and example values from the database itself
    def __init__(self, cfg_path="config/settings.yaml"):
        cfg = load_sql_config(cfg_path)
        self.conn = connect_read_only(cfg["db_path"])
        self.exclude = {t.lower() for t in cfg.get("exclude_tables", [])}
        self.n_samples = cfg.get("sample_values", 3)
        self.max_distinct = cfg.get("max_distinct_for_samples", 50)
        self.notes = cfg.get("column_notes", {}) or {}

    def tables(self) -> list:
        # All user tables, minus SQLite internals and excluded (sensitive) tables
        rows = self.conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
        return [r[0] for r in rows if not r[0].startswith("sqlite_") and r[0].lower() not in self.exclude]

    def columns(self, table: str) -> list:
        # PRAGMA table_info -> (cid, name, type, notnull, default, pk)
        return [{"name": r[1], "type": r[2], "pk": bool(r[5])}
                for r in self.conn.execute(f'PRAGMA table_info("{table}")')]

    def foreign_keys(self, table: str) -> dict:
        # {column: "OtherTable.OtherColumn"}: these tell the LLM the join paths
        # (links into excluded tables are left out, so the LLM never hears of them)
        return {r[3]: f"{r[2]}.{r[4]}" for r in self.conn.execute(f'PRAGMA foreign_key_list("{table}")')
                if r[2].lower() not in self.exclude}

    def _links_to_excluded(self, table: str, column: str) -> bool:
        return any(r[3] == column and r[2].lower() in self.exclude
                   for r in self.conn.execute(f'PRAGMA foreign_key_list("{table}")'))

    def row_count(self, table: str) -> int:
        return self.conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]

    def samples(self, table: str, col: dict) -> list:
        # Example values only for text/date columns with few distinct values
        # (categories like country or genre; skips names, emails, free text)
        ctype = col["type"].upper()
        if col["pk"] or not any(t in ctype for t in ("CHAR", "TEXT", "DATE")):
            return []
        q = f'"{col["name"]}"'
        distinct, filled, total = self.conn.execute(
            f'SELECT COUNT(DISTINCT {q}), COUNT({q}), COUNT(*) FROM "{table}"').fetchone()
        if "DATE" not in ctype:
            # A category repeats (24 countries over 412 invoices); a personal detail doesn't
            # (every fax number is different). Small lookup tables like Genre are fine.
            repeats = filled and distinct / filled <= 0.5
            if distinct > self.max_distinct or not (repeats or total <= self.max_distinct):
                return []
        rows = self.conn.execute(f'SELECT DISTINCT {q} FROM "{table}" WHERE {q} IS NOT NULL '
                                 f'LIMIT {self.n_samples}').fetchall()
        return [r[0] for r in rows]

    def allowed(self) -> dict:
        # {table_lower: {column_lower, ...}}: what the validator lets queries touch
        return {t.lower(): {c["name"].lower() for c in self.columns(t)} for t in self.tables()}

    def describe(self) -> str:
        # Compact text schema for the prompt
        out = []
        for t in self.tables():
            fks = self.foreign_keys(t)
            out.append(f"Table {t} ({self.row_count(t)} rows)")
            for c in self.columns(t):
                line = f"  {c['name']} {c['type']}"
                # Hide columns that point into excluded tables (e.g. SupportRepId -> Employee)
                if self._links_to_excluded(t, c["name"]):
                    continue
                if c["pk"]:
                    line += " PRIMARY KEY"
                if c["name"] in fks:
                    line += f" -> {fks[c['name']]}"
                ex = self.samples(t, c)
                if ex:
                    line += "   e.g. " + ", ".join(repr(v) for v in ex)
                note = self.notes.get(f"{t}.{c['name']}")
                if note:
                    line += f"   -- {note}"
                out.append(line)
            out.append("")
        return "\n".join(out).strip()


if __name__ == "__main__":
    # Run from src/:  python -m utils.schema_loader
    s = SchemaLoader()
    text = s.describe()
    print(text)
    print(f"\n{len(s.tables())} tables, ~{len(text.split())} words")
