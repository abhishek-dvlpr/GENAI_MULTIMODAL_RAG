import json
import sys

from retriever.image_search import ImageSearch


def sources_for(search: ImageSearch, t: dict, k: int) -> list:
    # Run one query in its mode and return the source files of the results, best first
    if t["mode"] == "text_to_image":
        return [r["source"] for r in search.text_to_image(t["query"], k)]
    if t["mode"] == "image_to_image":
        return [r["source"] for r in search.image_to_image(t["query"], k)]
    if t["mode"] == "image_to_text":
        return [h["source"] for h in search.image_to_text(t["query"], k)["text_hits"]]
    if t["mode"] == "text":                                        # Day 2 retriever over the text index
        return [h["source"] for h in search.text_retriever().search(t["query"], top_k=k)]
    raise ValueError(t["mode"])


def main(path="evaluation/image_queries.json", k=3):
    with open(path, encoding="utf-8") as f:
        tests = json.load(f)
    search = ImageSearch()

    stats = {}                                                     # per mode: n, hits@1, hits@k
    for t in tests:
        got = sources_for(search, t, k)
        rank = next((n for n, s in enumerate(got, start=1) if s in t["expected"]), None)
        s = stats.setdefault(t["mode"], {"n": 0, "at1": 0, "atk": 0})
        s["n"] += 1
        s["at1"] += rank == 1
        s["atk"] += rank is not None
        mark = f"rank {rank}" if rank else "MISS  "
        print(f"[{t['mode']:14}] {mark} | {t['query']}\n{'':17}got: {got}")

    print(f"\nrecall@1 and recall@{k} by mode:")
    for mode, s in stats.items():
        print(f"  {mode:14} {s['at1']}/{s['n']}   {s['atk']}/{s['n']}")


if __name__ == "__main__":
    # python -m evaluation.test_image_search
    main(k=int(sys.argv[1]) if len(sys.argv) > 1 else 3)