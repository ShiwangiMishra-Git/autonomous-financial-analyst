# Autonomous Financial Analyst

**Live demo:** [shivmi-autonomous-financial-analyst.hf.space](https://shivmi-autonomous-financial-analyst.hf.space) ([Space page](https://huggingface.co/spaces/shivMi/autonomous-financial-analyst))

A financial research assistant built with LangGraph. It routes technology and pharmaceutical questions through a shared workflow that gathers evidence, produces research summaries or deterministic comparisons, and checks citations.

The course write-up traces the notebook from the base agent to retrieval and domain routing. [Course submission](docs/SUBMISSION_SUMMARY_WITH_HLD.md)

## High-level architecture and workflow

The architecture follows Hello Interview’s Agentic System Design Delivery Framework and describes the deployed Gradio application. [System design](docs/HLD.md) · [Architecture pillars](docs/HLD.md#architecture-pillars) · [Event sequence](docs/HLD.md#event-sequence) · [Hello Interview framework](https://www.hellointerview.com/learn/agentic-system-design/in-a-hurry/delivery)

### Requirements

Answer supported technology or pharmaceutical research questions, show the evidence used, and produce repeatable company comparisons. Surface missing data, unsupported companies, and unresolved citation problems in the response.

### Core entities

Each conversation has a session ID. A domain profile defines its available tools and research prompt. A turn records the user question, tool results, and final report or comparison.

### System interface

The browser client sends a question or follow-up to the application server and displays progress and the response. Starting a new chat creates a new session.

### High-level design

```mermaid
flowchart TD
    Client["Browser client (Gradio)"] -->|Submit question| Server
    subgraph Backend["Application server (one Python process)"]
        Server["Query router<br/>Resolve domain and company"] -->|Technology or pharma profile| Agent
        Server -->|Unsupported or mixed request| Notice["Return scope or coverage guidance"]
        subgraph Workflow["Workflow boundary"]
            Agent["Workflow orchestrator (LangGraph)<br/>Plan research and assemble the answer"]
            Agent -->|Select tools| Evidence["Evidence and deterministic scoring<br/>Public data and retrieved documents"]
            Evidence -->|Tool results| Agent
            Agent --> Verify["Validation and quality gate<br/>Check citations against tool results"]
            Verify -->|Bounded citation correction| Agent
        end
    end
    Verify --> Result["Research response<br/>Report, comparison, or citation warning"]
    Notice --> Result

    classDef access fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef workflow fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    classDef validation fill:#dcfce7,stroke:#15803d,color:#14532d
    class Client,Server,Result access
    class Agent,Evidence workflow
    class Verify validation
    style Backend fill:transparent,stroke:#64748b,stroke-width:2px
    style Workflow fill:transparent,stroke:#7c3aed,stroke-width:2px
```

### Deep dives

The two domain profiles use the same tool loop and citation checks. The tool layer uses Yahoo Finance, Tavily news search, sentiment analysis, Chroma retrieval, and ClinicalTrials.gov for pharma. Python calculates comparison scores from available evidence and marks missing values `N/A`. A citation issue that remains after retries is shown as a warning on the report.

### Evals

The repository includes offline tests for citation authenticity, comparison routing, and partial evidence handling. Recorded notebook outputs illustrate both domain paths. [Tests](tests/) · [Evaluation details](docs/HLD.md#6-evals)

See the [demo timing report](docs/demo-timing-report.md) for benchmark results and recommendations.

<details>
<summary>Detailed request lifecycle</summary>

![Full request lifecycle diagram](diagrams/full_lifecycle_diagram.png)

</details>

## Example output

Real recorded turns from the notebook's chat panel — technology (public-tool synthesis) and pharma (private-document RAG with citations):

| Technology | Pharma RAG |
|---|---|
| ![Technology example](diagrams/chat_ui_technology_example.png) | ![Pharma RAG example](diagrams/chat_ui_pharma_example.png) |

## Contents

- `Autonomous_financial_analyst_FINAL_SUBMISSION.ipynb` — the main notebook.
- `content/` — RAG source data and pre-built vector stores (tracked via Git LFS): `Companies-AI-Initiatives.zip` + `vectorstore_technology/` (technology) and `pharma_rag_official_sources.zip` + `vectorstore_pharma/` (pharma filings).
- `tests/` — deterministic tests for notebook-support code.
- `diagrams/` — architecture diagrams and example output.
- `docs/HLD.md` — deployed architecture, workflow, and evaluation design.
- `docs/SUBMISSION_SUMMARY_WITH_HLD.md` — course submission write-up.
- `hf_spaces/autonomous-financial-analyst/` — the deployed [Hugging Face Space](https://huggingface.co/spaces/shivMi/autonomous-financial-analyst) (Gradio app), extracted from the notebook into a UI-agnostic `financial_analyst/` package. This is a **git submodule** with its own remote/history — a plain `git clone` of this repo leaves it empty; use `git clone --recurse-submodules`, or `git submodule update --init` afterward, to fetch it.

## Setup

1. `cp config.json.example config.json` and fill in `OPENAI_API_KEY`, `OPENAI_API_BASE`, `TAVILY_API_KEY` (gitignored, never commit it).
2. `pip install -r requirements.txt`
3. Run with `jupyter lab`, or open in VS Code/Cursor and select a kernel.

Part 2 (RAG) expects a local `content/Companies-AI-Initiatives.zip` — Colab-specific path, adjust to run locally.
