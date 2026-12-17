# FinPilot v2 — Project Instructions

## Objective
Incrementally redesign FinPilot into a tool-using multi-agent financial research system using LangGraph and LangChain. Preserve the existing working application and frontend.

## Tech Stack
- Frontend: Existing React, TypeScript, Vite.
- Backend: Python, FastAPI.
- Orchestration: LangGraph.
- Tool-using agents: LangChain.
- LLM: OpenAI (GPT-6 Luna, subject to API compatibility); Groq as an alternative.
- Financial data: yfinance and additional reliable sources when required.
- Validation: Pydantic.
- Persistence: SQLite initially.

## Target Workflow

User Query → Clarification → Briefing → Supervisor → Five Parallel Research Agents → Structured Aggregation → Report Generator → Final Report.

The supervisor reviews specialist outputs and can request targeted additional research within defined limits.

## Agent Responsibilities

- Clarification: Resolve ambiguous user requirements.
- Briefing: Identify the company, ticker, research objectives and shared context.
- Supervisor: Assign tasks, coordinate execution, review results and manage retries.
- Fundamental: Financial statements, earnings, growth and ratios.
- Technical: Price movements, indicators, trends and volume.
- News: Recent developments, sentiment and potential catalysts.
- Valuation: Valuation models, multiples and assumptions.
- Risk: Financial, business, regulatory and market risks.
- Report Generator: Combine structured findings into a source-grounded financial report.

Specialists must independently select appropriate tools. Agents communicate through typed shared state rather than unrestricted conversations.

## Proposed Backend Structure

```text
backend/
├── app/
│   ├── api/v1/
│   │   ├── demo.py
│   │   └── analysis.py
│   ├── agents/
│   │   ├── clarifier.py
│   │   ├── briefing.py
│   │   ├── supervisor.py
│   │   ├── fundamental.py
│   │   ├── technical.py
│   │   ├── news.py
│   │   ├── valuation.py
│   │   ├── risk.py
│   │   └── report_generator.py
│   ├── workflow/
│   │   ├── graph.py
│   │   ├── state.py
│   │   └── aggregation.py
│   ├── tools/
│   │   ├── market_data.py
│   │   ├── financial_data.py
│   │   ├── technical_indicators.py
│   │   ├── news_search.py
│   │   └── calculator.py
│   ├── models/
│   │   ├── schemas.py
│   │   └── evidence.py
│   ├── persistence/
│   │   ├── database.py
│   │   └── jobs.py
│   ├── core/
│   │   ├── config.py
│   │   └── llm.py
│   ├── tests/
│   └── main.py
├── .env
└── requirements.txt
```

Adapt this structure after inspecting existing repository files. Reuse compatible modules instead of duplicating them.

## Architecture Rules
- Use LangGraph for explicit routing, parallel execution and shared state.
- Use LangChain for bounded specialist tool-calling loops.
- Use deterministic Python for calculations, validation and predictable operations.
- Maintain structured claims, evidence IDs, source URLs, timestamps, units, financial periods and assumptions.
- Preserve conflicting evidence and explicitly identify unavailable data.
- Apply timeouts, bounded retries, token budgets and partial-failure handling.
- Use a configurable LLM provider module. Keep API keys in backend environment variables.
- Avoid unnecessary LLM calls and passing complete conversation histories between agents.

## Development Phases
1. Repository inspection, dependencies, configuration and schemas.
2. Financial tools and LLM provider integration.
3. Clarification and briefing agents.
4. Five independent tool-using specialist agents.
5. Supervisor, LangGraph orchestration and parallel execution.
6. Structured aggregation and report generation.
7. API integration with existing frontend.
8. Testing, persistence and reliability improvements.

## Migration Rules
- Work on a separate `finpilot-v2` branch.
- Preserve existing `demo.py` endpoints and working frontend.
- Introduce new analysis endpoints independently.
- Switch the frontend only after end-to-end verification.
- Preserve existing reports and avoid duplicate analysis jobs.

## Deferred Features
Do not implement these yet:
- Guarded Witness Compression (GWC/GWS).
- Personal Vault and RAG.
- Production authentication and deployment.
- Research benchmarking experiments.

Keep aggregation modular and preserve structured evidence so GWC can replace the temporary aggregator later.

## Coding Instructions
- Implement one phase at a time.
- Inspect relevant files before making changes.
- Prefer simple, modular, maintainable code over unnecessary abstractions.
- Verify library compatibility before introducing dependencies.
- Do not modify unrelated files.
- Use mocked LLM responses for routine tests to conserve API credits.
- Never claim functionality works without testing it.
- After each phase, briefly report changed files, test results, remaining issues and the next step.
- Keep explanations concise. Wait for approval before starting another phase.