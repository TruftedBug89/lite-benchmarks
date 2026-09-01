# E2E Test Infra: lite-benchmarks

## Test Philosophy
- Opaque-box, requirement-driven.
- Methodology: Category-Partition + Boundary Value Analysis + Pairwise Combinations + Real-World Workload Testing.

## Feature Inventory
| # | Feature | Source | Tier 1 | Tier 2 | Tier 3 |
|---|---------|--------|:------:|:------:|:------:|
| 1 | Monolith Decomposition (<500 LOC) | ORIGINAL_REQUEST §R1 | 5 | 5 | ✓ |
| 2 | Swappable Benchmark Registry | ORIGINAL_REQUEST §R2 | 5 | 5 | ✓ |
| 3 | Math Scoring & SymPy Precision | Survey 2 & 3 | 5 | 5 | ✓ |
| 4 | Windows Low-IL & Job Sandbox | ORIGINAL_REQUEST §R3 | 5 | 5 | ✓ |
| 5 | Dedicated Linux Sandbox & Namespaces | ORIGINAL_REQUEST 2026-09-01 | 5 | 5 | ✓ |
| 6 | Engine Execution & Journal Recovery | ORIGINAL_REQUEST §R1 | 5 | 5 | ✓ |
| 7 | Provider Error Recovery & Resilience | ORIGINAL_REQUEST §R3 | 5 | 5 | ✓ |
| 8 | LLM Judge Verifier Modularization | ORIGINAL_REQUEST §R1 | 5 | 5 | ✓ |
| 9 | Storage, Continue Run & Readme | ORIGINAL_REQUEST §R1 | 5 | 5 | ✓ |
| 10 | CLI Commands & Arguments (`bench_192.py`) | ORIGINAL_REQUEST §R1 | 5 | 5 | ✓ |
| 11 | Web Application & SSE (`web_app.py`) | ORIGINAL_REQUEST §R1 | 5 | 5 | ✓ |
| 12 | CI Workflows (Ruff & Pytest) | ORIGINAL_REQUEST §R4 | 5 | 5 | ✓ |
| 13 | Astro Site Build & Sync (`refresh_site.py`) | ORIGINAL_REQUEST §R4 | 5 | 5 | ✓ |

## Test Architecture
- Test runner: `pytest -q` and `ruff check .`
- Subpackage unit tests under `tests/`
- Site build runner: `npm run build` inside `site/`
- Refresh sync runner: `python refresh_site.py`

## Real-World Application Scenarios (Tier 4)
| # | Scenario | Features Exercised | Complexity |
|---|----------|--------------------|------------|
| 1 | Full Benchmark Run with Swapped Custom Benchmark | F2, F6, F7, F9, F10 | High |
| 2 | Crash Recovery via Journal Replay | F6, F9 | High |
| 3 | Sandbox Execution of Untrusted Code (Win/Linux) | F4, F5 | High |
| 4 | Web App SSE Stream & Model Evaluation Trigger | F6, F11 | High |
| 5 | End-to-end Benchmark Execution -> Summary Sync -> Site Build | F6, F9, F13, F14 | High |

## Coverage Thresholds
- Tier 1: ≥5 per feature
- Tier 2: ≥5 per feature
- Tier 3: pairwise coverage of major feature interactions
- Tier 4: ≥5 realistic application scenarios
- Tier 5: Adversarial edge-case hardening
