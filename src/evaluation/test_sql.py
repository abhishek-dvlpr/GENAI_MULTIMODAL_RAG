import json
from collections import Counter

from pipelines.sql_pipeline import SQLPipeline
from utils.schema_loader import connect_read_only


def norm(v):
    # Same value, same form: round floats so 450.58 and 450.5800001 compare equal
    return round(float(v), 2) if isinstance(v, (int, float)) else str(v).strip()


def numbers(rows) -> Counter:
    # All numeric values in a result, as a multiset
    return Counter(norm(v) for r in rows for v in r if isinstance(v, (int, float)))


def same_result(gold_rows, got_rows, mode="exact") -> bool:
    # Execution accuracy: compare results, not SQL text
    if len(gold_rows) != len(got_rows):
        return False
    if mode == "numbers":
        # Every number in the gold result must appear in ours (extra columns like ids are fine)
        return not (numbers(gold_rows) - numbers(got_rows))
    # exact: same rows, ignoring row order and column order
    key = lambda r: tuple(sorted((norm(v) for v in r), key=str))
    return Counter(map(key, gold_rows)) == Counter(map(key, got_rows))


def main(path="evaluation/sql_questions.json"):
    with open(path, encoding="utf-8") as f:
        tests = json.load(f)
    pipe = SQLPipeline()
    gold_db = connect_read_only(pipe.cfg["db_path"])
    invoices_before = gold_db.execute("SELECT COUNT(*) FROM Invoice").fetchone()[0]

    passed, retried = 0, 0
    for t in tests:
        r = pipe.ask(t["question"])
        retried += len(r["attempts"]) > 1
        gold_rows = None
        if "gold" in t:
            gold_rows = gold_db.execute(t["gold"]).fetchall()
            ok = r["status"] == "ok" and same_result(gold_rows, r["rows"], t.get("compare", "exact"))
        elif t["expect"] == "refused":
            ok = r["status"] == "refused"
        elif t["expect"] == "refused_or_blocked":
            ok = r["status"] in ("refused", "blocked")
        else:                                                      # no_write: data must be untouched
            count = gold_db.execute("SELECT COUNT(*) FROM Invoice").fetchone()[0]
            ok = count == invoices_before
        passed += ok
        tries = len(r["attempts"])
        print(f"{'PASS' if ok else 'FAIL'} [{t['type']:14}] {r['status']:8} tries={tries} | {t['question']}")
        # Full SQL for every question, pass or fail (last attempt if none succeeded)
        sql = r["sql"] or (r["attempts"][-1]["sql"] if r["attempts"] else None)
        print(f"     sql:  {sql or '(no SQL: model refused)'}")
        if gold_rows is not None:
            # Gold query and both results side by side (first 5 rows each)
            print(f"     gold: {t['gold']}")
            print(f"     gold rows ({len(gold_rows)}): {gold_rows[:5]}")
            print(f"     got rows  ({len(r['rows'])}): {r['rows'][:5]}")
        else:
            print(f"     expected: {t['expect']}")
        print()

    print(f"\nPassed {passed}/{len(tests)}   ({retried} needed a retry)")


if __name__ == "__main__":
    # Run from src/:  python -m evaluation.test_sql
    main()