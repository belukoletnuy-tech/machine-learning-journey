"""
Step 4: compare models on the same test queries with the same retrieved context.

Metrics per model:
  - grounded %      : answers that recommend ONLY hotels from the context
  - valid JSON %    : answers that followed the output format
  - avg latency (s)
  - avg tokens in/out

  python compare_models.py --models openai:gpt-4o-mini groq:llama-3.1-8b-instant
Results -> results/comparison.md and results/answers.json
"""
import argparse
import json
from pathlib import Path
from statistics import mean

from llm import LLM, grounding_check
from retriever import HotelRetriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="provider:model, e.g. openai:gpt-4o-mini gemini:gemini-2.5-flash")
    ap.add_argument("--queries", default="test_queries.json")
    ap.add_argument("--backend", default="embeddings", choices=["embeddings", "tfidf"])
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()

    queries = json.load(open(args.queries, encoding="utf-8"))
    retriever = HotelRetriever(backend=args.backend)
    # Retrieve once, so every model gets exactly the same context (fair comparison).
    contexts = [retriever.search(q, k=args.k)[0] for q in queries]

    all_answers, rows = [], []
    for spec in args.models:
        provider, _, model = spec.partition(":")
        llm = LLM(provider, model or None)
        stats = []
        for q, ctx in zip(queries, contexts):
            try:
                res = llm.recommend(q, ctx)
            except Exception as e:  # rate limits, network, etc.
                print(f"  [{llm.name}] error on '{q[:40]}': {e}")
                continue
            check = grounding_check(res, ctx)
            stats.append((res, check))
            all_answers.append({"model": llm.name, "query": q,
                                "retrieved": [h["name"] for h in ctx],
                                "answer": res, "check": check})
            flag = "OK " if check["grounded"] else "BAD"
            print(f"  [{llm.name}] {flag} {res['_meta']['latency_s']:>5}s  {q[:60]}")

        if not stats:
            continue
        n = len(stats)
        rows.append({
            "model": llm.name,
            "answered": f"{n}/{len(queries)}",
            "grounded": f"{100 * sum(c['grounded'] for _, c in stats) / n:.0f}%",
            "valid_json": f"{100 * sum(not r.get('parse_error') for r, _ in stats) / n:.0f}%",
            "latency": f"{mean(r['_meta']['latency_s'] for r, _ in stats):.2f}",
            "tok_in": f"{mean((r['_meta']['prompt_tokens'] or 0) for r, _ in stats):.0f}",
            "tok_out": f"{mean((r['_meta']['completion_tokens'] or 0) for r, _ in stats):.0f}",
        })

    Path("results").mkdir(exist_ok=True)
    json.dump(all_answers, open("results/answers.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    header = "| Model | Answered | Grounded | Valid JSON | Avg latency, s | Avg tokens in | Avg tokens out |"
    lines = [header, "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['answered']} | {r['grounded']} | {r['valid_json']} | "
              f"{r['latency']} | {r['tok_in']} | {r['tok_out']} |" for r in rows]
    table = "\n".join(lines)
    Path("results/comparison.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)
    print("\nSaved results/comparison.md and results/answers.json - read the answers too, "
          "numbers alone don't show quality.")


if __name__ == "__main__":
    main()
