# FinTech AI Engineer Interview

A compact, tool-calling **banking AI agent** built as part of a FinTech AI Engineer interview. It demonstrates how to wire an LLM to a set of financial "tools" (check balance, list transactions, transfer funds) with the production concerns that actually matter in fintech: **authorization, human-in-the-loop confirmation, idempotency, auditing, and resilient retries.**

## 📺 Walkthrough Video

> **Watch the walkthrough:** [FinTech AI Engineer Interview — Walkthrough](https://www.youtube.com/watch?v=REPLACE_ME) &nbsp;*(placeholder — swap in the real link)*

<!-- To embed a clickable thumbnail, replace REPLACE_ME with the video ID:
[![Watch the walkthrough](https://img.youtube.com/vi/REPLACE_ME/maxresdefault.jpg)](https://www.youtube.com/watch?v=REPLACE_ME)
-->

## What it does

The agent takes a natural-language request (e.g. *"Transfer 1000 to my savings account"*), reasons over the available tools, calls them, reads the results back, and produces a grounded answer — never inventing balances or figures.

```
User → LLM (tool-calling loop) → dispatch → banking tools → results → LLM → final answer
```

## Key design decisions

| Concern | How it's handled |
| --- | --- |
| **Authorization** | Account ownership is checked against the `authenticated_user` from a *trusted context* the model can't tamper with — tool arguments never carry identity. |
| **Human-in-the-loop** | Transfers above `CONFIRMATION_THRESHOLD` (5,000) require explicit confirmation before executing. |
| **Idempotency** | Each transfer derives an idempotency key so a retried call can't double-move money. |
| **Auditing** | Every executed transfer is appended to an `audit_log`. |
| **Resilience** | `with_retry` uses exponential backoff + jitter, retries only *transient* errors, and never retries guardrail violations. |
| **Grounding** | The system prompt forbids fabricated figures; the model may only state tool-returned values. |
| **Trusted context vs. model args** | Sensitive fields (`account_id`, `authenticated_user`) are injected at dispatch time, never taken from model-generated arguments. |

## Architecture

- **Tools** — `get_balance`, `list_transactions`, `transfer_funds`, each with a JSON schema exposed to the model.
- **`dispatch`** — routes a tool call by name, injects trusted context, and turns exceptions into structured errors the model can read and retry.
- **`run_agent`** — the core loop: call the LLM, execute any tool calls, feed results back, repeat until a final answer or the step budget is exhausted.
- **`call_llm`** — thin wrapper over the OpenAI chat completions API with `tool_choice="auto"`.

## Getting started

### Prerequisites
- Python 3.9+
- An OpenAI API key

### Setup

```bash
# Clone
git clone https://github.com/gostak-dd/fintech-ai-engineer-interview.git
cd fintech-ai-engineer-interview

# Create a virtual environment
python3 -m venv env
source env/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure your key
cp .env.example .env
# then edit .env and set OPENAI_API_KEY
```

### Run

```bash
python main.py
```

By default this runs a sample request:

```python
run_agent(
    "Transfer 1000 to account: savings",
    trusted_context={"account_id": "checking", "authenticated_user": "user_123"},
)
```

## Project structure

```
.
├── main.py            # The agent, tools, dispatch loop, and retry logic
├── requirements.txt   # Python dependencies
├── .env.example       # Template for your OpenAI key
└── README.md
```

## Notes

- Account data is **in-memory mock data** — this is an interview/demo project, not a real banking backend.
- No real funds move; the "transfer API" mutates a dictionary.
- Secrets live in `.env`, which is git-ignored.

## License

MIT
