# Autonomous Financial Analyst demo timing report

December 11, 2026

The public Space delivered 18 of 18 requested reports in three-user waves. First research progress exceeded 10 seconds in 7 attempts, and 2 delivered briefings crossed their completion target. The isolated NVIDIA document test confirmed a cold provider-cache miss and a warm hit.

## Hosted three-user benchmark

On the CPU Basic Space, three fresh Gradio sessions submitted independent questions 0.6 seconds apart. Client timings ran from submission through the first research progress event and final streamed report, including queue wait. Each wave started with a document request, then a comparison, then a public-data request. Repeats kept the same order and prompts. Hosted cache hits were unverified. [Live Financial Analyst Space](https://huggingface.co/spaces/shivMi/autonomous-financial-analyst)

| **Workflow** | **First p95 (s)** | **Repeat p95 (s)** | **All p95 (s)** | **Proposed target** |
| --- | --- | --- | --- | --- |
| Document briefing | 9.9 (3/3) | 5.6 (3/3) | 9.9 (6/6) | 90 s |
| Sector comparison | 57.8 (3/3) | 25.7 (3/3) | 57.8 (6/6) | 120 s |
| Public-data briefing | 90.6 (3/3) | 46.4 (3/3) | 90.6 (6/6) | 60 s |

Parentheses show eligible completions/attempts. The nearest-rank p95 equals the slowest eligible sample at the sample sizes shown. First-progress p95 was 58.7 (18/18) s against a 10 s target. Hosted attempts included 0 incomplete or provider-degraded results, 0 timeouts, and 2 delivered citation warnings.

## Verified local cold and warm cache

The matching application revision loaded both prebuilt Chroma indexes. The same NVIDIA document prompt took 8.01 seconds on an empty provider cache (1 miss, 0 hits) and 3.78 seconds on repeat (0 misses, 1 hit). See the [local mixed-workload results](#local-cache-counters-with-three-users). [Deployed cache implementation](https://huggingface.co/spaces/shivMi/autonomous-financial-analyst/blob/04d27e730cf76f66544571f743dede0877f68e38/financial_analyst/cache.py)

## Recommendations

Show queue position immediately and measure queue wait alongside provider and workflow time. Benchmark a staged concurrency increase with model and news-provider quotas in view. Record cache hits and misses per request and repeat with rotated arrival order to estimate tail latency. Require company and publication-date matches for news, and evaluate relevance, headline count, and citation validity.

## Hosted request results

| **Wave** | **Request** | **Progress (s)** | **Final (s)** | **Outcome** |
| --- | --- | --- | --- | --- |
| 1 first | Microsoft AI documents | 1.01 | 7.39 | Delivered |
| 1 first | NVIDIA and Microsoft | 7.53 | 25.63 | Delivered |
| 1 first | Microsoft market cap and news | 26.21 | 44.61 | Delivered |
| 1 repeat | Microsoft AI documents | 0.86 | 3.57 | Delivered |
| 1 repeat | NVIDIA and Microsoft | 3.84 | 22.46 | Delivered |
| 1 repeat | Microsoft market cap and news | 22.98 | 38.01 | Delivered |
| 2 first | IBM AI documents | 0.94 | 9.91 | Delivered |
| 2 first | Amazon and Alphabet | 13.10 | 57.84 | Delivered |
| 2 first | NVIDIA market cap and news | 58.72 | 90.58 | Delivered |
| 2 repeat | IBM AI documents | 1.17 | 5.54 | Delivered |
| 2 repeat | Amazon and Alphabet | 5.88 | 25.74 | Delivered |
| 2 repeat | NVIDIA market cap and news | 26.26 | 36.43 | Delivered |
| 3 first | Pfizer SEC filings | 1.04 | 6.99 | Delivered |
| 3 first | Pfizer and Merck | 7.16 | 43.82 | Delivered |
| 3 first | Pfizer market cap and news | 44.32 | 69.05 | Citation warning |
| 3 repeat | Pfizer SEC filings | 1.05 | 5.59 | Delivered |
| 3 repeat | Pfizer and Merck | 5.83 | 22.28 | Delivered |
| 3 repeat | Pfizer market cap and news | 22.59 | 46.35 | Citation warning |

Final time captures report delivery or the end of an unsuccessful attempt. Microsoft reports returned three of five requested headlines, including a generic Wikiquote page. Both Pfizer briefings delivered three off-topic items and a citation warning after two correction attempts.

### Local cache counters with three users

Three overlapping requests produced 21 misses and 3 hits on first use. Repeating the same three produced 2 misses and 22 hits. First to repeat completion times were Document briefing 6.2 s to 12.0 s, Sector comparison 45.3 s to 29.1 s, Public-data briefing 71.7 s to 42.6 s.

### Earlier smoke tests

Earlier Microsoft browser reports were visible by 19.77 and 20.63 seconds, with progress by 5.24 seconds in one run. A third browser timing was unreliable. Two earlier API attempts had no confirmed result at 132–135 seconds.
