"""
Interactive hotel assistant in the terminal.

  python app.py                          # OpenAI, semantic search
  python app.py --provider gemini        # Gemini
  python app.py --provider groq          # LLaMA via Groq
  python app.py --backend tfidf          # keyword search instead of embeddings
  python app.py --retrieval-only         # no LLM, just show what search finds
"""
import argparse

from retriever import HotelRetriever


def show(result: dict, retrieved: list[dict]):
    from llm import grounding_check
    for i, r in enumerate(result.get("recommendations", []), 1):
        print(f"\n{i}. {r.get('hotel')}")
        print(f"   ✔ {r.get('why')}")
        if r.get("downside"):
            print(f"   ✖ {r['downside']}")
    if result.get("note"):
        print(f"\nℹ {result['note']}")
    if result.get("parse_error"):
        print("\n[!] Model did not return valid JSON:\n", result.get("raw"))
    check = grounding_check(result, retrieved)
    if check["invented"]:
        print(f"\n[!] Hallucination: model named hotels not in context: {check['invented']}")
    m = result["_meta"]
    print(f"\n[{m['model']} | {m['latency_s']}s | "
          f"tokens in/out: {m['prompt_tokens']}/{m['completion_tokens']}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="openai", choices=["openai", "gemini", "groq"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--backend", default="embeddings", choices=["embeddings", "tfidf"])
    ap.add_argument("-k", type=int, default=5, help="how many hotels to retrieve")
    ap.add_argument("--retrieval-only", action="store_true")
    args = ap.parse_args()

    retriever = HotelRetriever(backend=args.backend)
    llm = None
    if not args.retrieval_only:
        from llm import LLM
        llm = LLM(args.provider, args.model)

    print("Hotel assistant. Cities: London, Amsterdam, Paris, Barcelona, Milan, Vienna.")
    print("Example: 'quiet hotel in Vienna for a couple, good breakfast'. Empty line = exit.")
    while True:
        query = input("\n> ").strip()
        if not query:
            break
        hits, city = retriever.search(query, k=args.k)
        print(f"Retrieved {len(hits)} hotels" + (f" in {city}" if city else "") + ":")
        for h in hits:
            print(f"  - {h['name']} ({h['city']}, {h['avg_score']}/10, sim={h['similarity']})")
        if llm:
            show(llm.recommend(query, hits), hits)


if __name__ == "__main__":
    main()
