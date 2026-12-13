import json

from retriever.hybrid_retriever import HybridRetriever


def main(path="evaluation/test_questions.json", k=5):
    with open(path, encoding="utf-8") as f:
        tests = json.load(f)

    retriever = HybridRetriever()                                # loads models + index once
    stats = {}                                                   # per difficulty: hits@1, hits@k, reciprocal ranks

    for t in tests:
        results = retriever.search(t["question"], top_k=k)   # no filters: same as dense test
        sources = [r["source"] for r in results]

        # rank of the first chunk from the expected file (1-based), None if missing
        rank = sources.index(t["expected_source"]) + 1 if t["expected_source"] in sources else None

        group = t.get("difficulty", "all")
        s = stats.setdefault(group, {"n": 0, "at1": 0, "atk": 0, "rr": 0.0})
        s["n"] += 1
        s["at1"] += rank == 1
        s["atk"] += rank is not None
        s["rr"] += 1 / rank if rank else 0.0                     # MRR: 1 for rank 1, 0.5 for rank 2, ...

        # which search found the hit: dense, bm25 or both
        found_by = "+".join(results[rank - 1].get("found_by", [])) if rank else "-"
        search_mode = results[0].get("mode", "?") if results else "empty"
        mark = f"rank {rank}" if rank else "MISS  "
        print(f"[{group:9}] {mark} | {search_mode:8} | found_by={found_by:10} | {t['question']}")

    print("\nMode: hybrid (BM25 + dense, RRF)")
    total = {"n": 0, "at1": 0, "atk": 0, "rr": 0.0}
    for group, s in stats.items():
        for key in total:
            total[key] += s[key]
        print(f"  {group:9} recall@1={s['at1']}/{s['n']}  recall@{k}={s['atk']}/{s['n']}  MRR={s['rr'] / s['n']:.2f}")
    print(f"  {'all':9} recall@1={total['at1']}/{total['n']}  recall@{k}={total['atk']}/{total['n']}  MRR={total['rr'] / total['n']:.2f}")


if __name__ == "__main__":
    # python -m evaluation.test_hybrid_retriever
    main()