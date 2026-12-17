import json
import re
import sys

REFUSAL = "I could not find this in the documents."          # must match prompts/rag_answer.txt

JUDGE_PROMPT = """You check an answer against its sources.

Sources:
{context}

Answer sentences:
{sentences}

For each sentence, decide whether the sources support it.
If supported, copy the exact supporting words from the sources as "quote" (at most 25 words).
If not supported, set "supported" to false and "quote" to "".
Reply with JSON only, in this form:
{"results": [{"n": 1, "supported": true, "quote": "..."}]}"""

REVISE_PROMPT = """Rewrite the answer so that every sentence is supported by the sources.

Sources:
{context}

Question: {question}

Current answer:
{answer}

Problems found:
{problems}

Rules:
- Use only the sources. Keep correct sentences and their [n] citations.
- Remove or fix the sentences listed as problems.
- If nothing in the sources answers the question, reply exactly: I could not find this in the documents.
Reply with the new answer only."""


# ---------- small helpers ----------
def norm_text(s: str) -> str:
    # Lowercase, keep letters/digits/dots, single spaces: "Iron Maiden | 35.64" -> "iron maiden 35.64"
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.]+", " ", s.lower())).strip()


def parse_json(reply: str):
    # Pull the first {...} block out of an LLM reply; None if there isn't valid JSON
    m = re.search(r"\{.*\}", reply, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def split_sentences(answer: str) -> list:
    # Sentences worth checking: skip tiny fragments like "Sources:" or "Yes."
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", answer.strip())
    return [p.strip() for p in parts if len(p.split()) >= 4]


def numbers_in(text: str) -> set:
    # Numbers in text, without citation markers [n] or thousands commas: "Rs 2,000 [1]" -> {"2000"}
    text = re.sub(r"\[\d+\]", " ", text)
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,]*\.?\d*", text)}


# ---------- scores ----------
def context_match(chunks: list, low: float = -8.0, high: float = 0.0) -> float:
    # Best reranker score of the used chunks, mapped to 0-1 between two calibration points
    # (Day 2: relevant chunks scored about -2 to -4, unrelated ones -7 to -11)
    scores = [c["rerank_score"] for c in chunks if c.get("rerank_score") is not None]
    if not scores:
        return 0.5                                              # no reranker score: unknown, stay neutral
    return round(min(1.0, max(0.0, (max(scores) - low) / (high - low))), 3)


def rule_checks(answer: str, context: str, n_sources: int, question: str = "") -> list:
    # Certain, cheap checks in code; returns a list of problems (empty = all good)
    problems = []
    for n in sorted({int(x) for x in re.findall(r"\[(\d+)\]", answer)}):
        if not 1 <= n <= n_sources:
            problems.append(f"citation [{n}] does not exist (only {n_sources} sources)")
    missing = numbers_in(answer) - numbers_in(context) - numbers_in(question)
    for num in sorted(missing):
        problems.append(f"number {num} does not appear in the sources")
    if re.search(r"[$€£₹](?=\s?\d)", answer) and not re.search(r"[$€£₹]", context + question):
        problems.append("currency symbol added that is not in the sources")
    return problems


def confidence(ctx: float, faith, rules_ok: bool, cfg: dict) -> dict:
    # Weighted average of the signals -> one number and a band
    w = cfg.get("weights", {"context": 0.4, "faithfulness": 0.4, "rules": 0.2})
    parts = {"context": ctx, "rules": 1.0 if rules_ok else 0.0}
    if faith is not None:
        parts["faithfulness"] = faith                           # skipped if the judge couldn't run
    total_w = sum(w[k] for k in parts)
    value = round(sum(w[k] * v for k, v in parts.items()) / total_w, 3)
    band = "high" if value >= cfg.get("high", 0.75) else "medium" if value >= cfg.get("low", 0.5) else "low"
    return {"value": value, "band": band}


class AnswerChecker:
    # Judges answers against their sources and runs the refinement loop
    def __init__(self, llm, cfg: dict = None):
        self.llm = llm
        self.cfg = cfg or {}

    def judge(self, answer: str, context: str) -> dict:
        # LLM judge per sentence; a "supported" verdict counts only if its quote really is in the sources
        sentences = split_sentences(answer)
        if not sentences:
            return {"faithfulness": 1.0, "unsupported": []}
        numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(sentences, start=1))
        reply = self.llm.generate(JUDGE_PROMPT.replace("{context}", context).replace("{sentences}", numbered))
        data = parse_json(reply)
        if not data or not isinstance(data.get("results"), list):
            return {"faithfulness": None, "unsupported": [], "judge_error": "judge reply was not valid JSON",
                    "judge_raw": reply[:500]}                   # keep the broken reply for debugging
        verdicts = {r.get("n"): r for r in data["results"] if isinstance(r, dict)}
        ctx_norm = norm_text(context)
        unsupported, details = [], []
        for i, sent in enumerate(sentences, start=1):
            v = verdicts.get(i, {})
            said = bool(v.get("supported"))
            quote = norm_text(str(v.get("quote", "")))
            found = len(quote.split()) >= 2 and quote in ctx_norm
            details.append({"sentence": sent, "judge_said": said,
                            "quote": v.get("quote", ""), "quote_found": found})  # why it passed or failed
            if not (said and found):
                unsupported.append(sent)                        # no real quote = not supported
        return {"faithfulness": round(1 - len(unsupported) / len(sentences), 3), "unsupported": unsupported,
                "details": details}

    def check(self, question: str, answer: str, context: str, n_sources: int, chunks: list) -> dict:
        ctx = context_match(chunks, self.cfg.get("rerank_low", -8.0), self.cfg.get("rerank_high", 0.0))
        if answer.strip() == REFUSAL:
            return {"refused": True, "context_match": ctx, "faithfulness": 1.0, "unsupported": [],
                    "rule_problems": [], "confidence": {"value": None, "band": "refused"}}
        rules = rule_checks(answer, context, n_sources, question)
        j = self.judge(answer, context)
        conf = confidence(ctx, j["faithfulness"], not rules, self.cfg.get("confidence", {}))
        if j["faithfulness"] is None and conf["band"] == "high":
            conf["band"] = "medium"                             # judge failed: unchecked is never "high"
        return {"refused": False, "context_match": ctx, "faithfulness": j["faithfulness"],
                "unsupported": j["unsupported"], "rule_problems": rules, "confidence": conf,
                "judge_details": j.get("details", []),
                **({"judge_error": j["judge_error"], "judge_raw": j["judge_raw"]} if "judge_error" in j else {})}

    @staticmethod
    def is_clean(s: dict) -> bool:
        return s["refused"] or (not s["rule_problems"] and not s["unsupported"])

    def refine(self, question: str, draft: str, context: str, n_sources: int, chunks: list) -> dict:
        # Check -> revise -> re-check, at most `rounds` times; keep the best-scoring version
        rounds = self.cfg.get("refine_rounds", 2)
        best_answer, best_report = draft, self.check(question, draft, context, n_sources, chunks)
        history = [{"answer": draft, "confidence": best_report["confidence"]["value"]}]
        current, current_report = draft, best_report
        for _ in range(rounds):
            if self.is_clean(current_report):
                break                                           # nothing to fix: stop early
            problems = [f'- "{s}": not supported by the sources' for s in current_report["unsupported"]]
            problems += [f"- {p}" for p in current_report["rule_problems"]]
            prompt = (REVISE_PROMPT.replace("{context}", context).replace("{question}", question)
                      .replace("{answer}", current).replace("{problems}", "\n".join(problems)))
            current = self.llm.generate(prompt).strip()
            current_report = self.check(question, current, context, n_sources, chunks)
            history.append({"answer": current, "confidence": current_report["confidence"]["value"]})
            if self._rank(current_report) > self._rank(best_report):
                best_answer, best_report = current, current_report
        return {"answer": best_answer, "scores": best_report, "rounds": len(history) - 1, "history": history}

    @staticmethod
    def _rank(s: dict) -> float:
        # Refusal ranks just below a clean answer, above a hallucinating one
        if s["refused"]:
            return 0.6
        return s["confidence"]["value"] + (0.5 if not s["rule_problems"] and not s["unsupported"] else 0)


def sql_scores(result: dict, cfg: dict = None) -> dict:
    # /ask-sql: the numbers come from the database, so check the summary against the table
    cfg = cfg or {}
    status = result["status"]
    if status != "ok":
        return {"context_match": None, "faithfulness": None, "rule_problems": [],
                "confidence": {"value": None, "band": status}}  # refused / blocked / failed
    table_text = " ".join(" ".join(str(v) for v in r) for r in result["rows"]) + " " + " ".join(result["columns"])
    rules = rule_checks(result["answer"], table_text, n_sources=0, question=result["question"])
    ctx = 1.0 if result["rows"] else 0.7                        # a valid query; empty is still an answer
    ctx = max(0.0, ctx - 0.15 * (len(result["attempts"]) - 1))  # each retry lowers trust a little
    faith = 1.0 if not rules else 0.5
    return {"context_match": round(ctx, 3), "faithfulness": faith, "rule_problems": rules,
            "confidence": confidence(ctx, faith, not rules, cfg.get("confidence", {}))}


# ---------- before / after evaluation ----------
def numbered_context(chunks: list) -> str:
    return "\n\n".join(f"[{i}] (source: {c.get('source')})\n{c.get('text', '').strip()}"
                       for i, c in enumerate(chunks, start=1))


def source_list(chunks: list, answer: str) -> list:
    # Which chunks the answer saw: [n], chunk id, file name, page, reranker score, and whether [n] was cited
    cited = {int(x) for x in re.findall(r"\[(\d+)\]", answer)}
    return [{"n": c.get("n", i), "chunk_id": c.get("chunk_id"), "source": c.get("source"),
             "page": c.get("page"), "rerank_score": c.get("rerank_score"), "cited": c.get("n", i) in cited}
            for i, c in enumerate(chunks, start=1)]

def main(path="evaluation/rag_eval_questions.json", start=1, end=None):
    # Same questions, same judge: Day 1 baseline vs the full Day 5 pipeline
    # start/end are question numbers, counted from 1 and inclusive: start=10, end=15 runs questions 10-15
    import yaml
    from generator.sql_generator import fill
    from pipelines.rag_answer import RAGPipeline
    from retriever.query_engine import QueryEngine

    with open("config/settings.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f).get("app", {})
    with open(path, encoding="utf-8") as f:
        all_questions = json.load(f)
    end = min(end or len(all_questions), len(all_questions))
    questions = all_questions[start - 1:end]                   # list index starts at 0, question numbers at 1
    print(f"running questions {start}-{end} of {len(all_questions)}")

    rag = RAGPipeline()                                        # Day 2: hybrid + rerank + context builder
    dense = QueryEngine()                                      # Day 1: dense search only
    checker = AnswerChecker(rag.llm, cfg)
    results = {"before": [], "after": []}

    for i, q in enumerate(questions, start=start):           # i = the question's real number in the file
        question = q["question"]
        # BEFORE: Day 1 dense top-5, no threshold, no checks
        
        chunks = dense.search(question, k=5)
        
        ctx = numbered_context(chunks)
        ans = rag.llm.generate(fill(rag.template, context=ctx, question=question)).strip()
        
        s = checker.check(question, ans, ctx, len(chunks), [])
        results["before"].append({"id": i, "question": question, "answer": ans, **s})

        # AFTER: Day 2 retrieval + context builder, then the Day 5 refinement loop
        chunks = rag.retriever.search(question)
        built = rag.builder.build(chunks)
        
        if not built["sources"]:
            ans, s = REFUSAL, checker.check(question, REFUSAL, "", 0, [])
        else:
            
            ans = rag.llm.generate(fill(rag.template, context=built["context"], question=question)).strip()
            used = [c for c in chunks if c["chunk_id"] in {x["chunk_id"] for x in built["sources"]}]
            
            out = checker.refine(question, ans, built["context"], len(built["sources"]), used)
            ans, s = out["answer"], {**out["scores"], "rounds": out["rounds"]}
        
        results["after"].append({"id": i, "question": question, "answer": ans,
                         "sources": source_list(built["sources"], ans), **s})
        print(f"{i}/{end} done: {question}")

    print()
    summary = {}
    for name, rows in results.items():
        bad = [r for r in rows if not AnswerChecker.is_clean(r)]
        rate = len(bad) / len(rows) if rows else 0
        summary[name] = {"hallucinating": len(bad), "total": len(rows), "rate": round(rate, 3),
                         "refused": sum(r["refused"] for r in rows)}
        print(f"{name:6}: {len(bad)}/{len(rows)} answers with an unsupported claim ({rate:.0%}), "
              f"{summary[name]['refused']} refusals")
    b, a = summary["before"]["rate"], summary["after"]["rate"]
    if b:
        summary["reduction"] = round((b - a) / b, 3)
        print(f"reduction: {(b - a) / b:.0%}")
    full = start == 1 and end == len(all_questions)
    out_path = "evaluation/rag_eval_results.json" if full else f"evaluation/rag_eval_results_{start}-{end}.json"
    summary["questions"] = f"{start}-{end}"
    with open(out_path, "w", encoding="utf-8") as f:            # a range gets its own file: no overwriting
        json.dump({"summary": summary, **results}, f, indent=2, ensure_ascii=False)
    print(f"details -> {out_path}")


if __name__ == "__main__":
    # Run from src/:  python -m evaluation.rag_eval            (all questions)
    #                 python -m evaluation.rag_eval 5          (questions 1-5)
    #                 python -m evaluation.rag_eval 10 15      (questions 10-15)
    args = [int(a) for a in sys.argv[1:]]
    if len(args) == 2:
        main(start=args[0], end=args[1])
    elif len(args) == 1:
        main(end=args[0])
    else:
        main()