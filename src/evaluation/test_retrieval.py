import json

from retriever.query_engine import QueryEngine


def main(path="evaluation/test_questions.json", k=5):
    with open(path, encoding="utf-8") as f:
        tests = json.load(f)
    engine = QueryEngine()

    hits = 0
    for t in tests:
        results = engine.search(t["question"], k=k)
        sources = [r["source"] for r in results]
        found = t["expected_source"] in sources              # sahi file top-k mein aayi?
        hits += found
        mark = "HIT " if found else "MISS"
        print(f"{mark} | {t['question']}\n       got: {sources[:3]}")

    print(f"\nrecall@{k} = {hits}/{len(tests)} = {hits / len(tests):.0%}")


if __name__ == "__main__":
    main()