# Hotel RAG Assistant

A small retrieval-augmented generation (RAG) prototype that recommends European hotels from real guest reviews, plus a script that compares LLMs on the same task.

**Data:** [515K Hotel Reviews Data in Europe](https://www.kaggle.com/datasets/jiashenliu/515k-hotel-reviews-data-in-europe) (Kaggle, Booking.com reviews, 1,493 hotels in London, Amsterdam, Paris, Barcelona, Milan, Vienna).

## How it works

```
515K raw reviews ──clean & aggregate──▶ 1 text profile per hotel
                                              │ embeddings
user query ──embed──▶ similarity search (+ city filter) ──▶ top-5 hotels
                                              │
                          LLM gets ONLY these 5 profiles ──▶ JSON: top-3 + why + downside
                                              │
                          grounding check: did the model invent any hotel?
```

1. **`prepare_data.py`**: removes duplicates, normalizes whitespace, drops the dataset's `"No Negative"` / `"No Positive"` placeholders, derives the city from the address, parses the `Tags` column (trip type: couple, family, business…), and builds one profile per hotel with its score, audience and representative positive and negative review snippets.
2. **`retriever.py`**: multilingual sentence embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), so a Ukrainian query matches English reviews. Cosine similarity plus a city filter. `--backend tfidf` gives a keyword-search baseline.
3. **`llm.py`**: one OpenAI-compatible client for OpenAI, Gemini and Groq (LLaMA). The system prompt restricts answers to the context, asks for an honest downside, handles missing data (no prices in the dataset) and requires JSON output.
4. **`compare_models.py`**: runs 10 test queries (`test_queries.json`, English and Ukrainian, including trick queries about price and pets) through several models with identical context and reports grounding rate, JSON validity, latency and tokens.

## Run

```bash
pip install -r requirements.txt
# download Hotel_Reviews.csv from Kaggle into ./data/
python prepare_data.py --input data/Hotel_Reviews.csv

export OPENAI_API_KEY=...        # or GEMINI_API_KEY / GROQ_API_KEY (both have free tiers)
python app.py                    # interactive assistant
python app.py --provider groq    # LLaMA via Groq
python app.py --retrieval-only   # inspect search results without an LLM

python compare_models.py --models openai:gpt-4o-mini groq:llama-3.1-8b-instant gemini:gemini-2.5-flash
```

Model names change over time. Pass any current one with `--model` or `provider:model`.

## Results

_Fill in after running `compare_models.py` (results/comparison.md)._

## Limitations / next steps

- No prices or availability in the dataset, so the assistant says so instead of guessing.
- Reviews are from 2015–2017 and English-only.
- Next: hybrid search (BM25 + embeddings), a re-ranker, LLM-based query parsing (city, budget, trip type), a small web UI, and an n8n workflow wrapper.
