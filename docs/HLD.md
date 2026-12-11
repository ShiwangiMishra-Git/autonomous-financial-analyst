# Autonomous Financial Analyst high-level design

Autonomous Financial Analyst researches technology and pharmaceutical companies and produces source-labeled briefings and same-sector comparisons. The Gradio app uses a shared LangGraph workflow for both sectors. [Live demo](https://shivmi-autonomous-financial-analyst.hf.space) · [Course submission and design evolution](SUBMISSION_SUMMARY_WITH_HLD.md)

It follows [Hello Interview’s Agentic System Design Delivery Framework](https://www.hellointerview.com/learn/agentic-system-design/in-a-hurry/delivery).

## 1. Requirements

### Functional requirements

1. **Research a supported company.** Accept a question, resolve the company and sector, and return a briefing that combines relevant market data, news, and sector-specific evidence.
2. **Compare supported companies.** Compare peers within the same sector using a selected risk profile. Calculate totals and ranks from available evidence with a deterministic scoring tool. Flag unsupported companies and mark unavailable inputs `N/A`.
3. **Support conversational follow-ups.** Show progress as tools run, retain the conversation across turns, and let users start a fresh session. Prompt for a single sector when the question mixes technology and pharma.

### Non-functional requirements

| Priority | Requirement | How to assess it |
| --- | --- | --- |
| Traceability | Check citations against the evidence gathered and surface unresolved citation failures. | Test valid and fabricated citations against recorded tool results. |
| Predictable scoring | Keep calculations reproducible for the same evidence and risk profile. Preserve missing values as `N/A`. | Assert totals and ranks against fixed inputs, including unsupported peers and partial evidence. |
| Reliability | Keep conversations separate by session, bound tool rounds and citation corrections, and report evidence gaps. | Test session isolation, provider failures, and exhausted retry limits. |
| Latency | Show progress during research and keep response times predictable across queries. | Measure median and p95 time to first progress and to final response. Compare cache hits and misses. |
| Cost | Bound the tool loop, reuse eligible cached results, and monitor prompt growth across follow-ups. | Record model and paid tool calls, token usage, and cost per turn, including citation corrections. |

### Proposed p95 latency targets

These are starting targets for supported queries at low concurrency on a running server. Measure from submission in the browser and include provider calls and retries. Compare data-provider cache hits and misses separately.

| Workflow | Measurement | Proposed p95 target |
| --- | --- | --- |
| First visible progress | Submit a supported question → display the first progress update or the answer if it finishes first. | **≤ 10 seconds** |
| Single-company public-data briefing | Submit the question → display the final report. | **≤ 60 seconds** |
| Document-backed briefing | Submit the question → display the final report, including RAG and citation checks. | **≤ 90 seconds** |
| Same-sector comparison | Submit the comparison → display the scoring report. | **≤ 120 seconds** |

Benchmark each path and report errors and timeouts alongside latency. Use the same runs to establish a cost baseline.

The product is an educational research assistant. Trading, portfolio management, personalized investment advice, and a backtested investment strategy are outside scope.

## 2. Core entities

| Entity | Contents and ownership |
| --- | --- |
| Research turn | User question, session ID, resolved sector and company tickers, and the selected research or comparison task. |
| Sector profile | System instructions, callable tools, and sector-specific analysis conventions for technology or pharma. |
| Workflow state | LangGraph checkpoint keyed by session ID. Holds conversation messages, tool results, and execution counters. |
| Evidence | A market-data field, news result, clinical-trial record, or document passage. A tool result carries the evidence or describes an unavailable result. |
| Research report | Briefing or comparison with source labels, evidence gaps, and any validation warning. Comparison reports also include risk profile, component scores, and supported-company ranks. |

## 3. System interface

| User action | Request | Result |
| --- | --- | --- |
| **Send a research question** | Natural-language question and current session ID. | Tool progress followed by a source-labeled answer, supported-scope guidance, or a validation warning. |
| **Send a follow-up** | New question in the same session. | A new research turn with access to the checkpointed history. The router can reuse the last resolved sector when the new question lacks a sector signal. |
| **New Session** | Reset the conversation in the browser. | Fresh session ID and empty chat history. |

Gradio serves the browser interface and streams progress yielded by the Python chat handler. The handler calls `route_query()` with a session ID. The course notebook uses the same router and shared graph to demonstrate research workflows in Jupyter. [Deployed application source](../hf_spaces/autonomous-financial-analyst) · [Course notebook](../Autonomous_financial_analyst_FINAL_SUBMISSION.ipynb)

## 4. High-level design

```mermaid
---
config:
  flowchart:
    nodeSpacing: 22
    rankSpacing: 40
---
flowchart TB
    Client["Browser client (Gradio)"]
    subgraph Backend["Application server (one Python process)"]
        Server["Application interface (Python query router)<br/>Resolve company and sector"]
        subgraph Workflow["Workflow boundary"]
            Orchestrator["Workflow orchestrator (LangGraph)<br/>Context assembly, tool loop, and citation checks"]
        end
        Server <-->|Dispatch research and receive result| Orchestrator
        Orchestrator <-->|Read and write workflow state| State[("Workflow state (LangGraph)<br/>In-memory session checkpoint")]
        Orchestrator <-->|Research results and scores| Tools["Research and scoring tools (Python)<br/>Public data and deterministic scores"]
        Orchestrator <-->|Knowledge Retrieval| Retrieval["RAG (Python)<br/>Chroma vector DB (disk-backed)<br/>Reference source (company documents)"]
    end
    Client <-->|Questions, progress, and results| Server
    Tools <-->|Public data queries| Providers["Public data APIs (Yahoo Finance, Tavily, ClinicalTrials.gov)"]
    Orchestrator <-->|Model context and responses| Model["Model API (OpenAI-compatible)<br/>Text generation and embeddings"]
    Retrieval <-->|Embeddings and answer generation| Model

    classDef access fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef orchestration fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    classDef state fill:#fef3c7,stroke:#b45309,color:#78350f
    classDef tools fill:#cffafe,stroke:#0e7490,color:#164e63
    classDef knowledge fill:#dcfce7,stroke:#15803d,color:#14532d
    classDef inference fill:#fce7f3,stroke:#be185d,color:#831843
    classDef external fill:#f1f5f9,stroke:#475569,color:#0f172a
    class Client,Server access
    class Orchestrator orchestration
    class State state
    class Tools tools
    class Retrieval knowledge
    class Model inference
    class Providers external
    style Backend fill:transparent,stroke:#64748b,stroke-width:2px
    style Workflow fill:transparent,stroke:#7c3aed,stroke-width:2px
```

### Architecture pillars

#### Components

| Where | What runs there | Role |
| --- | --- | --- |
| **Client (browser)** | Gradio chat interface | Sends questions and shows progress and answers. |
| **Application server** | One Python process with a sector router, a LangGraph workflow with a citation validation node, a RAG tool, and scoring tools | Routes the question to the right sector, gathers evidence, calculates scores, and checks citations. |
| **External dependencies** | OpenAI-compatible model API, Yahoo Finance, Tavily, and ClinicalTrials.gov | Provide chat responses and embeddings, market data, news, and clinical-trial records. |

#### Workflow state and model context

| Item | Where it lives or goes | What it holds |
| --- | --- | --- |
| **Workflow state (LangGraph checkpoint)** | **Server memory**, keyed by session ID | Workflow context (questions, replies, and tool results) + tool-round and citation-retry counters. |
| **Chroma vector indexes** | **Server disk** | Searchable company documents, with one prebuilt index per sector. |
| **Main-agent model context** | **Server memory → model API** | Workflow context + sector instructions + available tool definitions. |
| **RAG model context** | **Server memory → model API** in a separate call | Research query + excerpts retrieved from Chroma + instructions to answer from those excerpts. |

The workflow adds the RAG answer to the session checkpoint as a tool result. The router keeps the last-used sector in a separate session map. [Main agent](https://huggingface.co/spaces/shivMi/autonomous-financial-analyst/blob/04d27e730cf76f66544571f743dede0877f68e38/financial_analyst/graph.py) · [RAG tool](https://huggingface.co/spaces/shivMi/autonomous-financial-analyst/blob/04d27e730cf76f66544571f743dede0877f68e38/financial_analyst/rag_technology.py)

### Event sequence

Blue marks the request and result, purple marks workflow execution, and green marks validation. LangGraph loads and updates one in-memory checkpoint for the session. The in-process RAG tool receives a research query and makes its own request to the model API. Its answer is added to the session as a tool result.

```mermaid
---
config:
  sequence:
    actorMargin: 26
    wrap: true
---
sequenceDiagram
    participant C as Browser client (Gradio)
    participant S as Application server (Python)
    participant W as Workflow (LangGraph, in-process)
    participant R as RAG tool (in-process)
    participant M as Model API (remote)
    participant G as Citation validation (LangGraph node)

    rect rgba(59, 130, 246, 0.18)
        C->>S: Submit research question
    end
    S->>S: Resolve company and sector

    alt Supported research scope
        rect rgba(59, 130, 246, 0.18)
            S->>W: Start run with selected profile and session ID
        end
        rect rgba(124, 58, 237, 0.16)
            W->>W: Load workflow state by session ID
            W->>M: Main agent model call
            Note over W,M: Workflow context (messages and tool results) + sector instructions + available tool definitions
            M-->>W: Return tool requests or a draft response
            loop While tools are requested and the round budget allows
                opt Knowledge retrieval requested
                    W->>R: Send research query
                    R->>R: Retrieve company-document excerpts from Chroma
                    R->>M: Separate RAG model call
                    Note over R,M: Research query, retrieved excerpts, and instructions to answer from them
                    M-->>R: Return document-based answer
                    R-->>W: Return answer as a tool result
                end
                opt Public data or scoring requested
                    W->>W: Run the other requested tools
                end
                W->>W: Add tool results to the workflow context
                W->>M: Main agent model call with updated context
                M-->>W: Return next tool requests or draft response
            end
        end
        rect rgba(22, 163, 74, 0.16)
            W->>G: Check citations or select the deterministic comparison output
            G-->>W: Return check result or comparison
        end
        opt Citation issues remain
            W->>W: Retry correction within the limit
            Note over W,G: If issues persist, return the report with a validation warning
        end
        rect rgba(59, 130, 246, 0.18)
            W-->>S: Return research result
            S-->>C: Display report, comparison, or warning
        end
    else Unsupported or mixed request
        S-->>C: Show scope or coverage guidance
    end
```

### Route the question

The Python application sends the question to the query router. The router first checks company aliases and sector keywords, resolves clear ticker matches, and uses a model fallback for ambiguity. It offers scope guidance for mixed-sector questions or unsupported companies. When the request is in scope, it selects one profile and invokes the shared workflow with that profile’s instructions and tools. The router’s responsibility ends at dispatch. [Router implementation](https://huggingface.co/spaces/shivMi/autonomous-financial-analyst/blob/04d27e730cf76f66544571f743dede0877f68e38/financial_analyst/router.py)

### Gather evidence and validate the report

Inside the workflow boundary, one tool-using agent decides whether it needs another tool result or can draft the report. The workflow executes the profile’s allowed tools and appends the results to conversation state. Depending on the question, the tools query Yahoo Finance for market data, Tavily for news, ClinicalTrials.gov for pharma trial records, or Chroma for sector-specific documents. When the agent returns a report, the citation validator checks source labels against tool use and requests bounded corrections when needed. Unresolved citation issues return with the report as an explicit validation warning. [Workflow implementation](https://huggingface.co/spaces/shivMi/autonomous-financial-analyst/blob/04d27e730cf76f66544571f743dede0877f68e38/financial_analyst/graph.py)

### Compare supported peers

For an in-sector comparison, the selected scoring tool gathers inputs, applies the risk-profile weights in Python, and renders the ranked report. A successful comparison tool response is shown directly to preserve the calculations and evidence details. The technology profile includes AI initiative signals and the pharma profile includes clinical signals. A single supported company receives a deep dive. If there are no supported peers, the workflow returns coverage guidance. [Comparison scoring implementation](https://huggingface.co/spaces/shivMi/autonomous-financial-analyst/blob/04d27e730cf76f66544571f743dede0877f68e38/financial_analyst/scoring.py)

## 5. Deep dives

### CAP theorem and partition behavior

CAP applies to replicated data. During a partition, a store can favor a current, consistent view of its data or let isolated replicas keep serving operations that may see older values. [Gilbert and Lynch’s CAP proof](https://www.comp.nus.edu.sg/~gilbert/pubs/BrewersConjecture-SigAct.pdf)

Financial Analyst currently keeps conversation checkpoints in one server process. If those checkpoints move to a replicated store, **favor consistency for follow-up writes**. Accept a turn against the current session version so isolated workers cannot create conflicting conversation histories. During a data-provider outage, cached research inputs can still be used where the freshness rules permit. Otherwise, surface the evidence gap. That handling addresses an upstream dependency failure independently of session replication.

### Routing and workflow boundaries

Profile selection happens before graph invocation. The selected agent owns the tool loop, and the same graph definition applies to both sectors. This keeps shared failure and citation rules in one place while giving each domain its own prompt, evidence sources, and scoring. The last-sector fallback supports short follow-ups. Switching sectors deliberately or referring back to several companies is harder because this routing heuristic only records the last sector. [Routing and state design notes](SUBMISSION_SUMMARY_WITH_HLD.md#the-routing-chain-step-by-step)

### Evidence, retrieval, and citation checks

The Space ships separate prebuilt technology and pharmaceutical Chroma indexes from AI-initiative documents and official filings. Retrieval embeds the query, selects relevant passages from the active sector’s index, and uses those passages as model context. The application also consumes external tool results. The citation gate checks whether cited tools returned results, so a plausible source label cannot stand in for an executed tool. Claim-level entailment is a separate quality question that requires evaluation with known evidence. [Technology retrieval](https://huggingface.co/spaces/shivMi/autonomous-financial-analyst/blob/04d27e730cf76f66544571f743dede0877f68e38/financial_analyst/rag_technology.py) · [Pharma retrieval and clinical trials](https://huggingface.co/spaces/shivMi/autonomous-financial-analyst/blob/04d27e730cf76f66544571f743dede0877f68e38/financial_analyst/rag_pharma.py)

### Keeping model context within budget

The current workflow sends the accumulated conversation messages on each call. The per-turn tool limit bounds one research turn, while a long conversation can still grow until the request exceeds the model’s context window. A future context builder could reserve room for the answer, keep the current question and recent messages verbatim, and summarize older turns when the input crosses a token budget. Keep source IDs, exact figures, and quotes in structured evidence records, then retrieve the ones relevant to the current question. Test long follow-ups and corrected facts to verify that context compaction preserves the evidence the answer needs.

### State, freshness, and cost

The deployed app allows up to eight tool rounds per turn and two citation correction attempts. Workflow state and routing memory are lost on restart. The prebuilt indexes and disk-backed provider cache have separate lifetimes. Category-specific cache expiration balances freshness and repeated tool cost. Scoring-critical calls can require fresh results. For a multi-instance deployment, durable session state, provider deadlines, and per-run traces would make recovery and cost easier to manage. [Provider cache implementation](https://huggingface.co/spaces/shivMi/autonomous-financial-analyst/blob/04d27e730cf76f66544571f743dede0877f68e38/financial_analyst/cache.py)

## 6. Evals

**Representative cases.** A technology deep dive with document retrieval, a pharma briefing with trials and filings, a same-sector comparison, an unsupported ticker, a mixed-sector question, a provider failure, and a follow-up in the same session.

**Deterministic checks.** Validate routing, ticker coverage, citation authenticity, correction termination, and scoring arithmetic on fixed inputs. Check that absent evidence is `N/A` and unsupported companies do not get a rank. Existing notebook-support tests cover representative citation and correction behavior. [Citation tests](../tests/test_nb04_citation_authenticity.py) · [Correction routing tests](../tests/test_nb05_correction_routing.py) · [Partial comparison tests](../tests/test_v116_stable_partial_comparison.py)

**Report quality and version comparison.** Grade claim support against a labeled evidence set and check whether the report answers the question and exposes gaps. Compare prompt, model, or retrieval changes on the same cases and record completion rates, provider cost, latency, and citation issues. Use live smoke runs to catch provider drift and add recurring failures as offline fixtures. The existing tests provide regression checks. The broader evaluation plan describes work to measure end-to-end research quality.

## 7. Future improvements

### Show queue position and test higher concurrency

Across 18 hosted requests in three-user waves, first research progress took 58.7 seconds at p95 against a 10-second target. Show the user their queue position on submission. Measure queue wait, workflow time, and provider call time separately. Test concurrency increases in stages, with model and news-provider quotas and session isolation in view.

### Measure provider cache behavior per request

The same NVIDIA document briefing took 8.01 seconds on an empty provider cache and 3.78 seconds on repeat in the isolated test. Record provider cache hits and misses per request. Rotate arrival order across repeated three-user benchmarks so each workflow is measured in different queue positions. Report p95 and timeouts by workflow and cache state.

### Validate news relevance and coverage

Both Pfizer public briefings returned citation warnings, and the Microsoft briefings returned three of five requested headlines. Verify that each headline matches the requested company and publication window. Check headline counts and citation validity, and disclose gaps when the available evidence falls short of the request.
