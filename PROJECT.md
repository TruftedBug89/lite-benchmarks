# Project: lite-benchmarks Refactoring & Production Hardening

## Architecture
- **Package Layout**: Modular subpackages under `lite_bench/`:
  - `lite_bench/benchmarks/`: Benchmark definitions and dynamic, thread-safe `BenchmarkRegistry` with decorator and `config.yaml` swappability.
  - `lite_bench/benchmarks/math/`: Symbolic math evaluation and parsing modules.
  - `lite_bench/sandbox/`: Unified sandbox framework supporting Windows Low-IL / Job Object confinement, dedicated Linux namespace / prctl / rlimit confinement, POSIX process group fallback, and secure child shims.
  - `lite_bench/engine/`: Modular benchmarking engine (runner, question worker, scoring aggregator, journal replay, callbacks).
  - `lite_bench/providers/`: Provider API resilience (retry backoff, circuit breakers, streaming continuations, reasoning effort ladders, token clamping, secrets redaction).
  - `lite_bench/verifier/`: LLM-as-a-judge verifier submodules.
  - `lite_bench/results_store/`: Results storage, JSON serialization, and locking.
  - `lite_bench/continue_run/`: Run continuation, failure planning, and status inspection.
  - `lite_bench/readme_gen/`: Documentation and leaderboard README generation.
  - `lite_bench/web/`: Web application server, SSE event streaming, security CSP headers, Fast Recorder service, and routes.
  - `lite_bench/fast_recorder/`: High-speed questioning engine, session store, and judge feeder.
- **Root Entry Point Facades**:
  - `web_app.py`: Web server facade invoking `lite_bench.web`.
  - `windows_sandbox.py`: Windows sandbox facade re-exporting all ctypes definitions and self-test harness.
  - `refresh_site.py`: Standalone Astro site data synchronization script.

## Feature Inventory
| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| F1 | Monolith Decomposition (<500 LOC) | Decompose all 15 Python files >500 LOC so that 100% of Python files in the repo are <500 LOC. | M1, M2, M3, M4, M5, M6 | ORIGINAL_REQUEST §R1 |
| F2 | Swappable Benchmark Registry | Dynamic, thread-safe `BenchmarkRegistry` with `@register_benchmark`, `class_path` in `config.yaml`, and plugin entry points. | M1 | ORIGINAL_REQUEST §R2 |
| F3 | Math Scoring Decomposition & SymPy Fixes | Split `math_scoring.py` into `lite_bench/benchmarks/math/` and resolve SymPy 1.13+ deprecation warnings. | M1 | Survey Report 2, 3 |
| F4 | Unified Sandbox & Windows Hardening | Modularize Windows Low-IL & Job Object confinement, fix handle cleanup in `spawn_confined_child`. | M2 | ORIGINAL_REQUEST §R3, Survey 3 |
| F5 | Dedicated Linux Sandbox Implementation | Implement dedicated Linux sandbox module with namespaces, `prctl`, `rlimit`, POSIX fallbacks, failing closed. | M2 | ORIGINAL_REQUEST 2026-09-01T12:05:47Z |
| F6 | Engine & Lifecycle Modularization | Decompose `engine.py` into runner, worker pool, scoring, journal recovery. | M3 | ORIGINAL_REQUEST §R1 |
| F7 | Provider Resilience & Error Recovery | Decompose `providers.py` preserving jitter backoff, circuit breakers, adaptive streaming, reasoning ladders, secret redaction. | M3 | ORIGINAL_REQUEST §R3 |
| F8 | LLM Judge Verifier Modularization | Decompose `llm_verifier.py` into client, judge, evaluators, prompts. | M3 | ORIGINAL_REQUEST §R1 |
| F9 | Storage, Continue & Readme Modularization | Decompose `results_store.py`, `continue_run.py`, and `readme_gen.py`. | M4 | ORIGINAL_REQUEST §R1 |
| F10 | Web & Verifier CLI Flags | Preserve `--port`, `--host`, `--no-browser`, `--check-verifier`, and `--speed-test` in `web_app.py` / `lite_bench/web/server.py`. | M4 | ORIGINAL_REQUEST §R1 |
| F11 | Web App Modularization | Decompose `web_app.py` into `lite_bench/web/` preserving all endpoints, SSE, and CLI flags. | M5 | ORIGINAL_REQUEST §R1 |
| F12 | Test Suite Modularization & New Tests | Split large test files and add tests for benchmark registry, Linux sandbox, and modular subpackages. | M6 | ORIGINAL_REQUEST §R1, §R4 |
| F13 | Full CI & Ruff/Pytest Verification | Verify 100% pass on `ruff check .` (0 errors) and `pytest -q` across Python 3.12. | M7 | ORIGINAL_REQUEST §R4 |
| F14 | Astro Site Build & Sync Verification | Verify `npm run build` inside `site/` and `py refresh_site.py` with zero schema drift. | M7 | ORIGINAL_REQUEST §R4 |
| F15 | Strict Privacy & Secrets Policy | Guarantee zero exposure of credentials, tokens, .env files, or AI logs across all artifacts. | All | ORIGINAL_REQUEST 2026-09-01T12:05:29Z |
| F16 | GitHub Clean Commit & Push | Ensure all changes are committed cleanly and pushed / uploaded to repository. | M7 | ORIGINAL_REQUEST 2026-09-01T12:05:29Z |

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| M1 | Benchmark Registry & Math Modularization | `lite_bench/benchmarks/registry.py`, `lite_bench/benchmarks/math/`, `lite_bench/config.py` validation | none | DONE |
| M2 | Unified Sandbox & Dedicated Linux Sandbox | `lite_bench/sandbox/` subpackage, `windows_sandbox.py` facade, Linux namespace/prctl sandbox, POSIX fallback, handle leak fix | M1 | PLANNED |
| M3 | Engine, Providers & Verifier Modularization | `lite_bench/engine/`, `lite_bench/providers/`, `lite_bench/verifier/` subpackages | M1, M2 | PLANNED |
| M4 | Storage, Continue & Readme Decomposition | `lite_bench/results_store/`, `lite_bench/continue_run/`, `lite_bench/readme_gen/` | M3 | DONE |
| M5 | Web Application Decomposition | `lite_bench/web/` subpackage, `web_app.py` facade | M3, M4 | DONE |
| M6 | Test Suite Modularization & New Coverage | `tests/` modularization (<500 LOC), test coverage for registry, Linux sandbox, modular imports | M1, M2, M3, M4, M5 | PLANNED |
| M7 | E2E CI, Astro Build & Git Upload | Full suite `ruff check .`, `pytest -q`, `npm run build`, `refresh_site.py`, clean git commit & push | M6 | PLANNED |

## Interface Contracts

### `lite_bench.benchmarks.registry` ↔ Core Engine & Config
- `BenchmarkRegistry.register(name: str, cls: type[BenchmarkBase]) -> None`
- `BenchmarkRegistry.get(name: str) -> type[BenchmarkBase]`
- `BenchmarkRegistry.create(name: str, config: BenchmarkConfig, settings: Settings) -> BenchmarkBase`
- `BenchmarkRegistry.list_benchmarks() -> list[str]`
- `BENCHMARK_CLASSES: Mapping[str, type[BenchmarkBase]]` (backward-compatible dict proxy)
- Dynamic loading: `config.yaml` benchmark entry with `class_path: "package.module:ClassName"` resolves and instantiates seamlessly.

### `lite_bench.sandbox` ↔ Engine & Benchmarks
- `execute_sandboxed(code: str, test_code: str, timeout: float, ...) -> ExecutionResult`
- `spawn_confined_child(...) -> ConfinedChild`
- `confinement_support_reason() -> str | None`
- Fails closed on any security or configuration fault.

### `lite_bench.engine` ↔ CLI & Web App
- `run_engine(config: Config, on_event: Callable | None = None) -> list[BenchmarkSummary]`
- `process_question(...) -> QuestionResult`

## Code Layout
- Every source file MUST be < 500 lines of code.
- Package layout:
  ```
  lite_bench/
  ├── __init__.py
  ├── config.py
  ├── metadata.py
  ├── logging_utils.py
  ├── charts.py
  ├── benchmarks/
  │   ├── __init__.py
  │   ├── base.py
  │   ├── registry.py
  │   ├── choice_bench.py
  │   ├── code_bench.py
  │   ├── qa_bench.py
  │   └── math/
  │       ├── __init__.py
  │       ├── symbolic.py
  │       ├── parsing.py
  │       └── evaluators.py
  ├── sandbox/
  │   ├── __init__.py
  │   ├── base.py
  │   ├── windows_job.py
  │   ├── windows_token.py
  │   ├── windows_hooks.py
  │   ├── windows_confinement.py
  │   ├── linux_confinement.py
  │   ├── posix_fallback.py
  │   ├── child_shim.py
  │   └── child_hooks.py
  ├── engine/
  │   ├── __init__.py
  │   ├── runner.py
  │   ├── worker.py
  │   ├── scoring.py
  │   ├── journal.py
  │   └── callbacks.py
  ├── providers/
  │   ├── __init__.py
  │   ├── base.py
  │   ├── resilience.py
  │   ├── streaming.py
  │   ├── effort.py
  │   └── token_budget.py
  ├── verifier/
  │   ├── __init__.py
  │   ├── client.py
  │   ├── judge.py
  │   ├── evaluators.py
  │   └── prompts.py
  ├── results_store/
  │   ├── __init__.py
  │   ├── aggregate.py
  │   ├── fatal_errors.py
  │   ├── hashing.py
  │   ├── history.py
  │   ├── history_lock.py
  │   ├── json_utils.py
  │   ├── load.py
  │   ├── schema.py
  │   └── store.py
  ├── continue_run/
  │   ├── __init__.py
  │   ├── conditions.py
  │   ├── manifest.py
  │   └── plan.py
  ├── readme_gen/
  │   ├── __init__.py
  │   ├── context.py
  │   ├── sections_docs.py
  │   ├── sections_media.py
  │   └── sections_top.py
  ├── fast_recorder/
  │   ├── __init__.py
  │   ├── feeder.py
  │   ├── model_discovery.py
  │   ├── recorder_engine.py
  │   └── session_store.py
  └── web/
      ├── __init__.py
      ├── callbacks.py
      ├── engine.py
      ├── handler.py
      ├── models.py
      ├── recorder.py
      ├── recorder_state.py
      ├── routes_get.py
      ├── routes_post.py
      ├── routes_recorder.py
      ├── run_config.py
      ├── runtime.py
      ├── server.py
      └── utils.py
  ```
