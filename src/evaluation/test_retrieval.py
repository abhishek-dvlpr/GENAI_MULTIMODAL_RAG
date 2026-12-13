import json

from retriever.query_engine import QueryEngine


def main(path="evaluation/test_questions.json", k=5):
    with open(path, encoding="utf-8") as f:
        tests = json.load(f)

    engine = QueryEngine()                                       # loads model + index once
    stats = {}                                                   # per difficulty: hits@1, hits@k, reciprocal ranks

    for t in tests:
        results = engine.search(t["question"], k=k)              # dense only (Day 1 baseline)
        sources = [r["source"] for r in results]

        # rank of the first chunk from the expected file (1-based), None if missing
        rank = sources.index(t["expected_source"]) + 1 if t["expected_source"] in sources else None

        group = t.get("difficulty", "all")
        s = stats.setdefault(group, {"n": 0, "at1": 0, "atk": 0, "rr": 0.0})
        s["n"] += 1
        s["at1"] += rank == 1
        s["atk"] += rank is not None
        s["rr"] += 1 / rank if rank else 0.0                     # MRR: 1 for rank 1, 0.5 for rank 2, ...

        mark = f"rank {rank}" if rank else "MISS  "
        print(f"[{group:9}] {mark} | dense    | {t['question']}")

    print("\nMode: dense (Day 1 baseline)")
    total = {"n": 0, "at1": 0, "atk": 0, "rr": 0.0}
    for group, s in stats.items():
        for key in total:
            total[key] += s[key]
        print(f"  {group:9} recall@1={s['at1']}/{s['n']}  recall@{k}={s['atk']}/{s['n']}  MRR={s['rr'] / s['n']:.2f}")
    print(f"  {'all':9} recall@1={total['at1']}/{total['n']}  recall@{k}={total['atk']}/{total['n']}  MRR={total['rr'] / total['n']:.2f}")


if __name__ == "__main__":
    # python -m evaluation.test_retrieval
    main()