# Quote Copilot

An agent that reads a customer's quote request email for cut-to-size plastic or metal
parts and prepares a priced draft quote. A person reviews the draft and approves it before
anything is saved or sent.

> "Could you quote 4 pcs of HDPE plate, 500 x 300 x 10 mm?"
>
> The agent extracts material, shape, dimensions, quantity and tolerance, checks offcut
> stock, computes weight and price with deterministic code, and stops for review.

Everything runs on free software and free plans. With no API key at all, the project
still works end to end with a rule-based extractor and local retrieval. With a free Groq
key (or a local Ollama model) the extraction step uses an LLM.

All data in this repository (material prices, stock, customers, quotes, emails) is
fictional. Material densities are typical published values.

## Why

Distributors of cut-to-size plastics and metals receive many short, messy quote
requests. Each one needs the same work: read the specs, identify the material, see if an
offcut can be used, compute weight and price, and write a reply. The agent does the
reading and the paperwork, the pricing is plain code, and a person signs off.

The LLM never computes prices, VAT or discounts. It only fills a Pydantic schema with what
the customer wrote. Weights and prices come from the `price_cut` MCP tool, and
`create_quote` recomputes every line on the server, so each number on a quote is
deterministic and covered by tests.

## Architecture

```mermaid
flowchart LR
    email[Quote request email] --> lm

    subgraph agent["agent/ (LangGraph)"]
        lm[load_memory] --> ex[extract<br/>LLM or rules]
        ex -->|missing, ambiguous<br/>or impossible| cl[clarify]
        ex --> rt[retrieve<br/>datasheets + past quotes]
        rt --> ct[call_tools<br/>get_material, search_stock]
        ct -.->|unknown material name| rs[resolver<br/>LLM, read-only lookups]
        ct --> pr[price<br/>price_cut per line]
        pr --> dr[draft]
        dr --> hr{{human_review<br/>interrupt}}
        hr -->|edit| ct
        hr -->|approve| sd[send<br/>create_quote]
    end

    subgraph mcp["mcp-server/ (MCP)"]
        tools[get_material<br/>search_stock<br/>price_cut<br/>create_quote]
    end

    ct & pr & sd & rs <-->|MCP: stdio or HTTP| tools
    tools <--> db[(Postgres or SQLite<br/>materials, 500 offcuts, quotes)]
    rt <--> kb[(knowledge_chunks<br/>local vectors)]
    ui[web/ reviewer UI] <-->|start / resume| hr
```

| Part | What it does |
|---|---|
| `mcp-server/` | MCP server with 4 tools over a seeded database (10 materials, 500 offcut pieces, 24 past quotes). SQLAlchemy Core, so it runs on Postgres or SQLite. |
| `agent/` | LangGraph graph: extract, retrieve, look up material and stock, price every line, draft, wait for human approval (`interrupt`), save. Customer memory in the LangGraph store handles "same as last time but 20 mm thick". |
| `evals/` | 40-case gold set with a held-out split, metrics, and `python -m evals.run`. |
| `web/` | Streamlit reviewer UI: inbox, extracted lines, open questions, tool calls, retrieved context with sources, quote preview, approve / edit / reject. |

### Pricing model

```
unit weight (kg) = density (kg/m³) × volume (m³)
material         = unit weight × price per kg × quantity     (−30% when cut from offcut stock)
cutting          = saw cuts per part × cost per cut × quantity  (plate: 2, rod/tube: 1)
precision        = +15% when the tolerance is tighter than a saw cut (±0.2 mm plastics, ±0.5 mm metals)
```

Offcut search matches thickness (plates) or diameter (rods, tubes) exactly, then counts
how many parts fit each piece, allowing for the 3 mm saw kerf and rotation. Smallest pieces
are used first.

### When the agent asks instead of quoting

Code decides this, not the model. The agent sends a clarification email instead of a
quote when:

- a required field is missing for any line (plates need material, thickness, width,
  length and quantity; rods need diameter and length; tubes also need the inner diameter),
- a value is impossible, such as an inner diameter larger than the outer one,
- the extractor reports an ambiguity, for example "PA6 or POM" or "20 or 25 mm thick",
- the customer refers to a previous order that is not on record,
- a material name matches nothing in the catalog and the controlled lookup below finds no
  confirmed match.

### Controlled tool use by the LLM

When the extracted material is not a catalog name (a trade name, for instance), the graph
gives the LLM a small task: find the catalog material. For that task the model can call
`get_material`, and the policy also allows `search_stock`. Both are read-only. The rules:

- `price_cut` and `create_quote` are never offered to the model. A call to them, or to any
  tool outside the allowlist, is refused and logged.
- Every argument is validated against the tool's MCP input schema before the call runs.
- At most 3 calls. After that the tools are withdrawn and the customer gets asked.
- The answer counts only if a successful `get_material` call returned that exact code.

This covers the one decision where a model adds something rules cannot (mapping names it
has seen elsewhere) while pricing and writes stay in plain code. Code in
`agent/src/quote_agent/resolver.py` and `mcp_tools.py`, tests in `agent/tests/test_tool_policy.py`.

## Free stack

| Need | Choice | Cost |
|---|---|---|
| LLM extraction | Groq free plan, `openai/gpt-oss-20b` with strict JSON schema | free, no card. Limits checked on Groq's docs in December 2026: 30 requests/min, 1,000/day, 8,000 tokens/min, 200,000 tokens/day for this model |
| Local LLM (alternative) | Ollama, default `qwen2.5:3b` | free, runs on your machine |
| Paid LLM (optional) | OpenAI through the same client | never required |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` via fastembed (ONNX, CPU, ~90 MB) | free, local |
| Vector store | `knowledge_chunks` table in the existing Postgres or SQLite, cosine similarity in Python | free |
| Agent, tools, UI | LangGraph, MCP Python SDK, Streamlit | open source |
| CI | GitHub Actions | free for public repos |

Groq's free-plan limits can change; check https://console.groq.com/docs/rate-limits.
The client paces itself to 10 requests a minute by default (`LLM_REQUESTS_PER_MINUTE`),
waits for `Retry-After` on HTTP 429, and fails fast to the rule extractor when the wait
would exceed a minute (daily quota used up).

## Evaluation

### Gold set

`evals/gold/cases.jsonl` holds 40 synthetic requests. Each has the email, the expected
items (material, shape, dimensions in mm, quantity, tolerance, unit as written, operation),
the missing fields per item, whether the agent must ask the customer, and, for quotable
requests, the expected price and offcut choice per line. Prices were computed by hand from
the formula and the seeded stock; a test checks that they agree with the real pricing tool.
Labelling rules are in [`evals/gold/README.md`](evals/gold/README.md).

| Split | Cases | Use |
|---|---:|---|
| dev | 10 | Allowed while building extractors |
| test | 30 | Held out. Not used to write rules or prompts |

The test split has 11 straightforward requests (informal writing, typos, metres and inches,
spelled-out quantities, signature noise, a trade name, a follow-up), 6 multi-item requests,
8 incomplete or incorrect ones and 5 ambiguous ones. 8 of the 40 emails are in French.

### Metrics

Items are compared in email order. A missing or extra item counts as wrong on every field.

| Metric | Definition |
|---|---|
| Exact field accuracy | Share of the 11 item fields (nulls included) that match |
| Field precision / recall / F1 | Over non-null values: a wrong value is both a false positive and a false negative, a guessed value for a null field is a false positive |
| Material, quantity, unit, operation accuracy | Share of items with that field right |
| Dimension accuracy | Share of items with all five dimension fields right |
| Missing-field detection | Share of cases whose per-item missing fields match exactly |
| Clarification decision | Share of cases where "quote" vs "ask the customer" was right |
| Line price accuracy | Quotable cases where every line total (within 0.5%) and offcut choice is right |
| Complete request accuracy | Item count, every field, the clarification decision and every line price right |
| Unsafe quotes | Cases priced and sent to review although the customer should have been asked |

Numbers match within 0.5%. Strings ignore case.

### Results

Measured with `python -m evals.run` on all 40 cases, same dataset for both extractors.

**Rule baseline** (`RuleExtractor`, deterministic):

| Metric | All 40 | Dev (10) | Held-out test (30) | Straightforward (18) | Multi-item (7) | Incomplete (9) | Ambiguous (6) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact field accuracy | 78.8% | 100.0% | 72.5% | 84.3% | 57.6% | 93.9% | 92.4% |
| Field precision | 97.3% | 100.0% | 96.0% | 99.1% | 96.8% | 100.0% | 90.0% |
| Field recall | 73.5% | 100.0% | 64.7% | 78.0% | 53.1% | 88.5% | 97.3% |
| Field F1 | 83.7% | 100.0% | 77.3% | 87.3% | 68.6% | 93.9% | 93.5% |
| Material accuracy | 87.5% | 100.0% | 83.8% | 88.9% | 73.3% | 100.0% | 100.0% |
| Dimension accuracy | 58.3% | 100.0% | 45.9% | 61.1% | 40.0% | 88.9% | 50.0% |
| Quantity accuracy | 66.7% | 100.0% | 56.8% | 77.8% | 46.7% | 55.6% | 100.0% |
| Unit accuracy | 66.7% | 100.0% | 56.8% | 66.7% | 46.7% | 88.9% | 83.3% |
| Missing-field detection | 45.0% | 100.0% | 26.7% | 55.6% | 14.3% | 44.4% | 50.0% |
| Clarification decision | 60.0% | 100.0% | 46.7% | 55.6% | 28.6% | 100.0% | 50.0% |
| Line price accuracy | 45.8% | 100.0% | 18.8% | 55.6% | 16.7% | n/a | n/a |
| Complete request accuracy | 42.5% | 100.0% | 23.3% | 55.6% | 14.3% | 44.4% | 33.3% |
| Unsafe quotes | 3 | 0 | 3 | 0 | 0 | 0 | 3 |

The rules were written while looking at the dev cases, so 100% on dev says nothing about
quality. The held-out column is the honest number: the baseline gets 23% of unseen requests
fully right. It is precise (it rarely invents a value) but misses a lot: numbered and
inline multi-item lists, French dimension wording, inches, spelled-out numbers, trade
names. All 3 unsafe quotes are ambiguous requests where it picked a value instead of
asking.

**LLM** (Groq free plan, `openai/gpt-oss-20b`, strict JSON schema, one run on 13 December 2026):

| Metric | All 40 | Dev (10) | Held-out test (30) | Straightforward (18) | Multi-item (7) | Incomplete (9) | Ambiguous (6) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact field accuracy | 96.0% | 98.3% | 95.3% | 98.5% | 99.4% | 85.9% | 95.5% |
| Field precision | 98.2% | 97.6% | 98.4% | 97.9% | 100.0% | 100.0% | 92.5% |
| Field recall | 97.4% | 97.6% | 97.3% | 97.9% | 99.1% | 90.4% | 100.0% |
| Field F1 | 97.8% | 97.6% | 97.9% | 97.9% | 99.6% | 94.9% | 96.1% |
| Material accuracy | 95.8% | 100.0% | 94.6% | 100.0% | 93.3% | 88.9% | 100.0% |
| Dimension accuracy | 95.8% | 100.0% | 94.6% | 100.0% | 100.0% | 88.9% | 83.3% |
| Quantity accuracy | 93.8% | 100.0% | 91.9% | 100.0% | 100.0% | 66.7% | 100.0% |
| Unit accuracy | 89.6% | 90.9% | 89.2% | 88.9% | 100.0% | 77.8% | 83.3% |
| Missing-field detection | 87.5% | 100.0% | 83.3% | 100.0% | 85.7% | 66.7% | 83.3% |
| Clarification decision | 95.0% | 90.0% | 96.7% | 94.4% | 100.0% | 100.0% | 83.3% |
| Line price accuracy | 95.8% | 87.5% | 100.0% | 94.4% | 100.0% | n/a | n/a |
| Complete request accuracy | 77.5% | 80.0% | 76.7% | 83.3% | 85.7% | 55.6% | 83.3% |
| Unsafe quotes | 1 | 0 | 1 | 0 | 0 | 0 | 1 |

40 requests to Groq, 45,295 input and 7,255 output tokens, no fallback to rules, no errors,
$0. Latency per case (whole graph) was 6.0 s at p50 and 6.6 s at p95, most of it the
client-side pacing of 10 requests a minute.

On held-out requests the LLM gets 76.7% fully right against 23.3% for the rules, and cuts
unsafe quotes from 3 to 1. What it still gets wrong:

- `test-28`: "PTFE rod dia 2, length 10" was read as millimetres and priced. This is the
  one unsafe quote.
- `dev-01`: it asked the customer what "standard tolerance" means instead of quoting.
- `test-22` ("Price for PTFE please?"): it returned no item at all instead of an item with
  only the material. The agent still asked the customer, which is the right outcome.
- On incomplete requests it sometimes leaves a stated quantity out, and it labels units
  inconsistently when the customer mixes cm or m with mm.

This is one run of a sampled model, so the numbers can move by a case or two between runs.

### Reproduce

```bash
python -m evals.run                    # rule baseline, plus the LLM when a provider is configured
python -m evals.run --extractor llm    # LLM only
python -m evals.run --split test       # held-out cases only
```

Each run writes `evals/results/<rules|llm>.json` with every case, the predicted items, tool
calls, token usage and latency, plus the dataset hash and git commit, and a Markdown table
next to it. The script reads `.env` in the repo root if present and prints only the names of
the variables it loaded.

Each case runs the real LangGraph graph up to the human-review stop against a freshly
seeded SQLite database and the in-process MCP server. Retrieval is not scored and uses the
hashing embedder in evals, so results do not depend on downloading a model.

## Retrieval

`agent/src/quote_agent/retrieval.py` indexes `data/knowledge/*.jsonl` (10 material
datasheets, 24 past quotes) into a `knowledge_chunks` table in any SQLAlchemy database: the
compose Postgres in Docker, a SQLite file otherwise. Each row stores the text, metadata
(`kind`, `material_code`, `customer_email`), the source file and line, a content hash, the
embedder name and the vector.

- Indexing is idempotent. Unchanged documents are skipped by content hash, changed ones are
  re-embedded, and vectors from a different embedder are never mixed in a search.
- Search filters on metadata, then ranks by cosine similarity and returns the top k with
  score and source reference. The graph asks for the material's datasheet first, then the
  most similar past quotes of the same material.
- Embedders: `FastEmbedEmbedder` (all-MiniLM-L6-v2, `pip install "./agent[embeddings]"`) or
  `HashingEmbedder`, a dependency-free hashed bag of words and character trigrams used in
  tests. The hashing one matches vocabulary, not meaning.

```bash
python -m quote_agent.retrieval index
python -m quote_agent.retrieval search "PTFE rod tolerance" --material PTFE
python -m quote_agent.retrieval delete quote:Q-2025-0001
```

Cosine similarity in Python is fine for a few hundred documents. For tens of thousands,
pgvector or FAISS would replace the search step behind the same `VectorStore` interface.

## Run it

### With Docker

```bash
cp .env.example .env        # optional: add GROQ_API_KEY
docker compose up --build   # Postgres + seed + MCP server (HTTP) + reviewer UI
```

Open http://localhost:8501. The image downloads the MiniLM model at build time, so
containers start without network access to Hugging Face.

### Without Docker (SQLite)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e "./mcp-server[dev]" -e "./agent[dev,embeddings]" streamlit

python -m quote_mcp.seed --reset                       # creates quote_copilot.db
python -m quote_agent.cli agent/samples/request_plate.json --approve
streamlit run web/app.py
```

The CLI starts the MCP server as a subprocess over stdio. Set `MCP_URL` to use a server
running over HTTP instead.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | unset | Enables LLM extraction with Groq. Create one at https://console.groq.com/keys |
| `LLM_PROVIDER` | `groq` when a Groq key is set | `groq`, `ollama` or `openai` |
| `LLM_MODEL` | per provider | `openai/gpt-oss-20b`, `qwen2.5:3b`, `gpt-5-mini` |
| `LLM_BASE_URL` | per provider | Override the OpenAI-compatible endpoint |
| `LLM_REQUESTS_PER_MINUTE` | 10 for Groq | Client-side pacing |
| `EXTRACTOR` | unset | `rules` forces the baseline |
| `EMBEDDER` | fastembed if installed | `fastembed` or `hashing` |
| `KNOWLEDGE_DATABASE_URL` | `sqlite:///./knowledge.db` | Where vectors are stored |
| `DATABASE_URL` | `sqlite:///./quote_copilot.db` | Business database for the MCP server |
| `MCP_URL` | unset | Use an MCP server over HTTP instead of stdio |

For Ollama: install it, run `ollama pull qwen2.5:3b`, then set `LLM_PROVIDER=ollama`. From
Docker, also set `LLM_BASE_URL=http://host.docker.internal:11434/v1`.

### Tests

```bash
ruff check . && ruff format --check .
(cd mcp-server && pytest)   # pricing, tools, MCP protocol
(cd agent && pytest)        # extraction, LLM client (mocked), tool policy, retrieval, graph end to end
pytest evals                # metrics, dataset schema and integrity, hand prices vs pricing tool
(cd web && pytest)          # headless UI: run the agent, approve a quote
```

## CI

GitHub Actions, free for public repositories, no paid service and no required secret:

- lint (ruff),
- MCP server tests on SQLite and on a Postgres service container,
- agent tests, with the LLM provider mocked,
- retrieval tests with the real MiniLM model (this job fails if the MiniLM test is skipped),
- headless UI test,
- Docker build and compose validation,
- evals: metric tests, dataset schema and integrity checks, then the 40-case rule baseline
  with a regression guard (`evals/thresholds.json` holds the measured values above; CI fails
  if the baseline gets worse),
- the live Groq eval on pushes to `main`, only when the `GROQ_API_KEY` secret exists.
  Without it the step writes "skipped" to the job summary and passes.

## Feature status

| Feature | Status |
|---|---|
| MCP server, 4 tools, Postgres and SQLite | Implemented and tested |
| Deterministic pricing, server-side repricing in `create_quote` | Implemented and tested |
| LangGraph pipeline with human approval, edit and reject | Implemented and tested |
| Multi-item quotes | Implemented and tested |
| Clarification for missing, ambiguous and impossible values | Implemented and tested |
| Customer memory ("same as last time") | Implemented and tested |
| Rule-based extractor | Implemented and tested, measured on the gold set |
| LLM extractor with Groq | Implemented, tested with a mocked provider, and live-measured on the gold set |
| LLM extractor with Ollama or OpenAI | Implemented but not live-tested (same client, different base URL) |
| Controlled read-only tool use by the LLM | Implemented and tested with a scripted model. Not live-tested: no gold case triggered it, because the model mapped every material name itself |
| Local vector retrieval (MiniLM, Postgres or SQLite) | Implemented and tested |
| 40-case gold set, metrics, reproducible eval command | Implemented and tested |
| Streamlit reviewer UI | Implemented and tested (headless) |
| OpenAI adapter | Optional. Same client, never required |
| Email sending | Not implemented. Sending is simulated |
| PDF and drawing extraction | Not implemented |
| Authentication | Not implemented |
| Deployment | Not implemented |

## Security notes

- No credentials in the repository. Keys come from environment variables; `.env` is
  git-ignored. The client never logs or prints key values.
- The Postgres password in `docker-compose.yml` is for local development only.
- `create_quote` recomputes every price on the server and ignores totals sent by the caller.
- Nothing is saved or sent before a person approves.
- The LLM cannot reach pricing or write tools (see "Controlled tool use").
- The MCP HTTP server checks the `Host` header, and compose publishes ports on `127.0.0.1`
  only. There is no authentication on the MCP server or the UI, so do not expose them to a
  network.

## Limitations

- The gold set is synthetic and small. Its emails and labels were written by the same
  person who wrote the rule extractor, so held-out results are a fair check against
  overfitting but not a measure of real-world accuracy.
- Items are matched by position. An extractor that finds the right lines in a different
  order is scored as wrong.
- The LLM result is a single run. Groq's free plan allows 1,000 requests a day for this
  model, enough for about 25 full runs.
- The hashing embedder used in tests and evals does not capture meaning; only the MiniLM
  path does, and retrieval quality is not scored.
- LangGraph checkpoints and customer memory are in memory, so a pending review is lost when
  the process restarts.
- One currency (EUR), no VAT or discounts, no delivery pricing.

## Roadmap

- [x] **M1: Skeleton.** Seeded DB, MCP server with 4 tools, LangGraph pipeline, customer
  memory, eval harness, CI, Streamlit reviewer.
- [x] **M2: Evaluation and free LLM.** 40-case gold set with a held-out split, metrics,
  `python -m evals.run`, Groq / Ollama extraction, multi-item quotes, local vector
  retrieval, controlled read-only tool use.
- [ ] **M3: Attachments.** PDF text and drawing title-block extraction into `Attachment.text`.
- [ ] **M4: Persistence.** Postgres checkpointer and store for LangGraph, so reviews survive restarts.
- [ ] **M5: React reviewer.** React + TypeScript UI with a FastAPI backend in place of Streamlit.
- [ ] **M6: Auth.** Reviewer login, and bearer-token auth on the MCP HTTP endpoint.

## License

MIT
