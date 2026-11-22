# Quote Copilot

An AI agent that turns an industrial customer's quote request email into a priced
draft quote, which a person reviews and approves before anything is sent.

> "Could you quote 4 pcs of HDPE plate, 500 x 300 x 10 mm?"
> → material, shape, dimensions, quantity and tolerance extracted → offcut stock checked →
> weight and price computed → draft quote ready for review.

Built with **LangGraph**, **OpenAI structured outputs**, **MCP**, **Postgres**, **Pinecone**
and **Streamlit**, plus an eval harness that runs in GitHub Actions on every PR.

All data in this repository (materials prices, stock, customers, quotes) is fictional.
Material densities are typical published values.

> **Demo GIF:** coming soon (reviewer UI: inbox → run agent → approve).
<!-- Record the flow and replace this line with: ![Demo](docs/demo.gif) -->



## Why

Distributors of cut-to-size plastics and metals get a steady stream of short,
messy quote requests. Each one needs the same steps: read the specs, find the
material, check whether an offcut can be used, compute weight and price, and write
a reply. The agent does the reading and the paperwork; the pricing is plain code;
a human signs off.

**Design rule: the LLM never computes prices.** It only extracts fields into a
Pydantic schema. Weights and prices come from the `price_cut` MCP tool, so every
number on a quote is deterministic and covered by tests.

## Architecture

```mermaid
flowchart LR
    email[Quote request email] --> lm

    subgraph agent["agent/ (LangGraph)"]
        lm[load_memory] --> ex[extract<br/>OpenAI structured output]
        ex -->|missing fields| cl[clarify]
        ex --> rt[retrieve<br/>datasheets + past quotes]
        rt --> ct[call_tools<br/>get_material, search_stock]
        ct --> pr[price<br/>price_cut]
        pr --> dr[draft]
        dr --> hr{{human_review<br/>interrupt}}
        hr -->|edit| ct
        hr -->|approve| sd[send<br/>create_quote]
    end

    subgraph mcp["mcp-server/ (MCP)"]
        tools[search_stock<br/>get_material<br/>price_cut<br/>create_quote]
    end

    ct & pr & sd <-->|MCP: stdio or HTTP| tools
    tools <--> db[(Postgres<br/>materials, 500 offcuts, quotes)]
    rt <--> pc[(Pinecone<br/>or local index)]
    ui[web/ reviewer UI] <-->|start / resume| hr
```

| Part | What it does |
|---|---|
| `mcp-server/` | MCP server with 4 tools over a seeded database (10 materials, 500 offcut pieces, 24 past quotes). SQLAlchemy Core, so it runs on Postgres or SQLite. |
| `agent/` | LangGraph graph: extract → retrieve → tools → price → draft → **human approval** (`interrupt`) → send. Customer memory in the LangGraph store ("same as last time but 20 mm thick"). |
| `evals/` | Gold set of requests with expected fields and prices. Scores field accuracy, price error, tool-call correctness, cost per request and latency. |
| `web/` | Streamlit reviewer UI: inbox, extracted fields, tool calls, quote preview, approve / edit / reject. |

### Pricing model

```
unit weight (kg) = density (kg/m³) × volume (m³)
material         = unit weight × price per kg × quantity     (−30% when cut from offcut stock)
cutting          = saw cuts per part × cost per cut × quantity  (plate: 2, rod/tube: 1)
precision        = +15% when the tolerance is tighter than a saw cut (±0.2 mm plastics, ±0.5 mm metals)
```

Offcut search matches thickness (plates) or diameter (rods, tubes) exactly, then
counts how many parts fit each piece, allowing for the 3 mm saw kerf and rotation.
Smallest pieces are used first.

### Two modes

| | Extraction | Retrieval | Needs |
|---|---|---|---|
| Online | OpenAI Responses API, `text_format=ExtractedSpec` | OpenAI embeddings + Pinecone | `OPENAI_API_KEY`, `PINECONE_API_KEY` |
| Offline | Regex baseline (`RuleExtractor`) | TF-IDF over the same documents | nothing |

The offline mode keeps tests and CI free and deterministic, and gives the LLM a
baseline to beat.

## Eval results

Offline baseline on the current 5 sample cases (`python evals/run_evals.py`):

| Metric | Rule baseline | OpenAI (gpt-5-mini) |
|---|---|---|
| Field extraction accuracy | 100% | not run yet |
| Mean price error | 0.00% | not run yet |
| Tool-call correctness | 100% | not run yet |
| Cost per request | $0 | not run yet |
| Latency p50 / p95 | 0.06 s / 0.24 s | not run yet |

The rule baseline was written against these 5 cases, so 100% here is a smoke
test, not a measure of quality. The 40-case gold set (milestone 2) adds held-out
phrasing, units in cm, missing fields and multi-line requests.

## Run it

### With Docker

```bash
cp .env.example .env          # optional: add OPENAI_API_KEY / PINECONE_API_KEY
docker compose up --build     # Postgres + seed + MCP server (HTTP) + reviewer UI
```

Open http://localhost:8501.

### Without Docker (SQLite)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e "./mcp-server[dev]" -e "./agent[dev]" streamlit

python -m quote_mcp.seed --reset                       # creates quote_copilot.db
python -m quote_agent.cli agent/samples/request_plate.json --approve
streamlit run web/app.py
```

The CLI starts the MCP server as a subprocess over stdio. Set `MCP_URL` to use a
server running over HTTP instead.

### Tests and evals

```bash
(cd mcp-server && pytest)     # pricing, tools, MCP protocol
(cd agent && pytest)          # extraction, graph end to end, memory, edit/reject
(cd evals && pytest)          # metric functions
python evals/run_evals.py                      # offline
python evals/run_evals.py --extractor openai   # needs OPENAI_API_KEY
```

To use Pinecone, index the documents once: `python -m quote_agent.retrieval --index`.

## Security notes

- No real credentials in the repo. Keys come from environment variables (`.env` is git-ignored).
  The Postgres password in `docker-compose.yml` is for local development only.
- `create_quote` recomputes every price on the server and ignores totals sent by the caller.
- Nothing is saved or sent before a human approves; sending is simulated.
- The MCP HTTP server checks the `Host` header (DNS-rebinding protection) and
  compose publishes ports on `127.0.0.1` only.
- There is no authentication on the MCP server or the UI yet (see roadmap).
  Don't expose them to a network.

## Roadmap

- [x] **M1: Skeleton.** Seeded DB, MCP server with 4 tools and tests, LangGraph pipeline
  end to end, customer memory, eval harness with 5 cases, CI, Streamlit reviewer.
- [ ] **M2: Gold set.** 40 synthetic requests with expected fields and prices, including
  held-out phrasing, unit conversion, missing fields and follow-ups.
- [ ] **M3: LLM evals.** Run the OpenAI extractor in CI (repository secret), publish the
  comparison table, track cost and latency per PR.
- [ ] **M4: Attachments.** PDF text and drawing title-block extraction into `Attachment.text`.
- [ ] **M5: Multi-line quotes.** Several parts per email; `create_quote` already accepts lines.
- [ ] **M6: Persistence.** Postgres checkpointer and store for LangGraph, so reviews survive restarts.
- [ ] **M7: React reviewer.** React + TypeScript UI with a FastAPI backend in place of Streamlit.
- [ ] **M8: Auth.** Reviewer login, and bearer-token auth on the MCP HTTP endpoint.

## License

MIT
