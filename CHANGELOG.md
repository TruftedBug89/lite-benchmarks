# Changelog

## [Unreleased] — 2026-09-05

### Architecture & Web Dashboard
- **Web dashboard modularized** (`lite_bench/web/`, `web_app.py`): decomposed the 2,000+ line `web_app.py` monolith into focused `<500 LOC` submodules (`models.py`, `utils.py`, `callbacks.py`, `run_config.py`, `engine.py`, `runtime.py`, `recorder_state.py`, `recorder.py`, `routes_get.py`, `routes_post.py`, `routes_recorder.py`, `handler.py`, `server.py`) while keeping `web_app.py` as a slim facade preserving all routes, security checks, and CLI flags.
- **Fast Recorder integrated into dashboard** (`web/recorder.html`, `lite_bench/web/recorder.py`, `lite_bench/fast_recorder/`): retired standalone `bench_192.py`, `fast_recorder.py`, and Tkinter `lite_bench/fast_recorder/gui.py` in favor of the unified web studio at `py web_app.py` (`/`, `/visualizer`, `/recorder`, `/inspector`).
- **Bug fixes in `web_app` POST handlers**: fixed `F823` (`UnboundLocalError` on `re` in `/api/custom-models` caused by `except RuntimeError as re:` in `do_POST`), fixed `F402` (`field` loop variable shadowing in `/api/verifier/update`), and hardened UI XSS escaping and error handling across `web/*.html`.

## [Unreleased] — 2026-08-25

Security & reliability fixes from the follow-up audit sweep.

### Security
- **MATH-500 sympy RCE closed** (`lite_bench/benchmarks.py`): `_symbolic_equivalent`
  feeds model output to `sympy.parse_expr`, which `eval()`s its input. The previous
  `global_dict = {"__builtins__": {}}` mitigation was nullified by
  `.update(sympy.__dict__)`, which smuggled the full builtins back in (module dicts
  carry their own `__builtins__` entry), and dunder chains like
  `(1).__class__.__mro__[1].__subclasses__()` evaluated fine. Both operands must now
  match a strict math alphabet (no underscores, quotes or brackets — i.e. no escape
  syntax) *before* parsing, and the eval namespace is restricted to sympy's public
  names with builtins explicitly emptied. Regression test spies on `parse_expr` input.

### Scoring integrity
- **TauBench malformed arguments no longer score** (`lite_bench/benchmarks.py`): an
  `arguments` string that fails JSON parsing used to degrade to `{}`, awarding 1.0
  against zero-argument gold tools. Malformed arguments now fail the prediction.

### Engine
- **Force Stop no longer orphans in-flight questions** (`lite_bench/engine.py`):
  `Future.cancel()` only stops QUEUED work, so on stop, already-running questions
  kept executing in background threads after `run_engine` returned — burning API
  credit and discarding the results. Both executors now reap running work with a
  short bounded grace (`_STOP_REAP_GRACE_SECONDS = 5`): questions finishing inside
  the grace keep their results (the spend is already paid), anything still running
  after it is left to finish on its own, and stop stays fast (the existing <1s
  force-stop contract is preserved).

### Hygiene
- Fixed ruff F811: `tests/test_config.py` defined
  `test_thinking_effort_and_extra_params_are_loaded` twice; the duplicate shadowed
  the original so one copy never ran. Removed.
- Fixed ruff UP035: `lite_bench/providers.py` imports `Callable` from
  `collections.abc` instead of the deprecated `typing` alias.

New tests: sympy sandbox-escape regression (positive controls + parse_expr spy),
TauBench malformed-argument cases, stop grace-period result retention and
no-orphaned-threads. 336 tests pass.


## [Unreleased] — 2026-08-22

### Continue / resume runs (new)

A first-class **continue** system so an interrupted benchmark run is never
wasted. Instead of partial runs, you can resume under the *same conditions* —
same provider, endpoint, thinking effort, token caps, temperature and seed.

- **Conditions fingerprint** (`lite_bench/continue_run.py`): every benchmark
  result now records a `conditions_hash` alongside its `question_hash`. A
  continue only reuses prior work when *both* match; if the provider or
  settings changed since the prior run, that benchmark is re-run cleanly
  instead of silently mixing conditions.
- **Run manifest** (`results/run_manifest.json`): a durable, secret-free record
  of each run's conditions and per-(model, benchmark) progress, so a continue
  plan can be computed instantly without re-downloading any dataset.
- **Continue planner**: `plan_continue()` decides skip-complete /
  resume-partial / re-run-drift / run-new for every (model, benchmark) pair.
- **CLI**: `py bench_192.py --bench all --continue` resumes; add `--plan-only`
  to preview the plan without running. The plan works fully offline (falls back
  to `custom_models.json` when the rig is unreachable).
- **Dashboard**: a ⏩ Continue button with a plan-preview modal
  (`POST /api/continue-plan`), and `POST /api/run` now accepts
  `{"mode": "continue"}` to resume instead of starting fresh.
- **Safety**: `run_async` now validates the payload *before* setting
  `is_running`, so a bad request can no longer wedge the dashboard.

Runtime resilience against endpoints that cap request duration.

- **Streaming + auto-continue for long generations** (`lite_bench/providers.py`):
  some servers/proxies kill any request longer than a fixed wall clock (observed:
  exactly 300s on an OpenAI-compatible rig, surfacing as `upstream error` 5xx or a
  mid-stream connection drop). Buffered requests lose everything at the cut, so
  long thinking generations could never complete. `generate()` now detects the
  mid-generation-cut error signature, switches that model to streaming-first
  (partial text survives the cut), and automatically continues the generation with
  follow-up "continue exactly where you left off" requests until the model
  finishes, the token budget is exhausted (reported as `finish_reason=length`), or
  a continuation limit is hit. Attempt counts, dropped params, and summed token
  usage are recorded; non-cut errors still propagate to the engine's retry loop.
- **`bench_192.py` resume support**: benchmarks already completed in
  `results/latest.json` are skipped (hash-matched) instead of re-billed, and
  in-flight benchmarks replay their per-question checkpoint journals.
- **`bench_192.py` unsafe-exec fixes**: loads `.env` (like the dashboard) and reads
  the documented `LITE_BENCH_ALLOW_UNSAFE` name (was a typo'd
  `LITEBENCH_ALLOW_UNSAFE` that never matched), and threads the flag into
  `Settings` so sandboxed code benchmarks actually run from the CLI.

## [Unreleased] — 2026-08-21

Production-readiness audit fixes: scoring integrity, sandbox escapes, web security.

### Scoring integrity (critical)
- **Deterministic graders are actually used now**: `BenchmarkBase.evaluate_detailed`
  previously routed every benchmark without its own override to the LLM judge, leaving
  the deterministic verifiers for scibench / aime / math_500 / supergpqa / scicode /
  tau_bench as dead code. `evaluate_detailed` now wraps the deterministic
  `evaluate()`; the judge is only reachable via an explicit `uses_judge = True`
  opt-in. A registry-wide test asserts no benchmark silently routes to the judge.
- **Judge fail-open removed**: unparseable judge output no longer guesses "correct"
  from prose ("not true" used to score 1.0). It now retries and then surfaces as a
  judge failure — never as a pass.
- **Score denominator fixed**: provider errors now count as wrong in the headline
  score (a model erroring on half the questions no longer scores 100% on the rest).
  A new `answered_score` (correct / graded) is reported alongside for transparency.
  `eval_error` (harness failure) is excluded from both denominators and counted
  separately; a storm of eval errors (>25% of questions) aborts the benchmark with a
  loud harness-error marker instead of burning spend.
- **Multiple-choice extraction hardened**: `"The answer is not C"` no longer scores
  as C; captured letters are boundary-anchored; the weak pattern can no longer
  return the pronoun "I"; negated letters are rejected.
- **Question hash hardened**: checkpoint/resume hashes now cover seed, dataset,
  subset/split/revision, num_samples and the full question content — stale results
  can no longer be reused after a dataset or seed change.

### Sandbox security (critical)
- **Verdict forgery blocked**: untrusted code runs inside a trusted bridge that
  intercepts `SystemExit` — `raise SystemExit(0)` before the harness can no longer
  forge a PASS. The parent additionally requires an HMAC'd verdict file keyed by a
  nonce hidden from the solution.
- **AST scan made scope-aware**: `def dummy(eval): pass` no longer un-blocks
  module-level `eval`/`exec`/`getattr`. String-name bypasses
  (`operator.attrgetter("__globals__")`, `from operator import attrgetter`) and
  closure-cell escapes (`open.__closure__[0].cell_contents`) are blocked.
- **OS-level confinement**: Windows children now spawn suspended under a
  privilege-stripped Low-IL token via `CreateProcessAsUser`, with the sandbox root
  labeled Low integrity and a Job Object enforcing a 2GB memory cap — outside-root
  writes are denied by the kernel and memory bombs die in under a second. POSIX
  children get RLIMIT_AS/CPU/NPROC/FSIZE plus process-group kill on timeout.
  Fail-closed: if confinement setup fails, execution is graded as an infrastructure
  error, never silently unconfined.
- **Network shim**: `sendto`/`sendmsg` and name resolution are loopback-only now —
  UDP egress and DNS side channels are blocked.
- **Resource caps**: child stdout/stderr capped (1MB default) with kill on overflow;
  child stdin is `DEVNULL`; sandbox-dir cleanup failures are logged.

### Web dashboard security & fixes
- **TDZ crash fixed**: `isTerminal` was referenced before declaration in
  `updateCardDOM`, throwing on every update and silently freezing live progress
  bars, sparklines, and the leaderboard mid-run.
- **Env-secret exfiltration closed**: `/api/speed-test` and `/api/verifier/check`
  accepted arbitrary `api_base` + `api_key_env` from the payload; endpoints are now
  validated against the server-side registry (same rule as `/api/run`), so a
  resolved key can never be sent to an arbitrary URL.
- **DNS-rebinding blocked**: Host headers validated against loopback / bound host /
  private-IP ranges on every request.
- **Spend caps server-side**: `num_samples` ≤ 2000, `max_tokens` ≤ 32768 (settings
  and per-model), speed-test prompt ≤ 20k chars.
- **XSS hardened**: `thinking_effort` whitelisted server-side and escaped; defense-
  in-depth escaping for question/benchmark fields in both visualizers.
- **Misc**: benchmark count derived from `/api/config` (was hardcoded 12); embedded
  visualizer reads the correct `/api/results` shape; security headers added
  (`X-Frame-Options`, CSP, `nosniff`, `no-store`); EWMA throughput labeled as
  smoothed; silent exception swallowing replaced with debug logging.

### Engine & providers
- **Judge resilience**: transient judge errors (429/5xx/timeout) retry with backoff;
  the admin-pause controller only fires after 5 consecutive total failures; a
  pre-flight check aborts immediately (before generating answers) if the judge is
  required but unreachable. Judge token/cost/time telemetry is aggregated when used.
- **Retry policy**: `max_retries` now defaults to 10 (was 0 = infinite); the
  consecutive-identical-error circuit breaker also applies to provider exceptions,
  so a steady 503 can no longer hang a run forever. Note: `config.yaml` still pins
  `max_retries: 0` — remove the line to pick up the new default.
- **Param visibility**: `litellm.drop_params` no longer silently drops rejected
  parameters — drops are logged and recorded per question (`params_dropped`).
  Context-overflow clamping persists per model (consistent budgets within a run) and
  is recorded (`params_adjusted`, `max_tokens_effective`); prompt-only overflow fails
  fast instead of paying for a wasted retry.
- **Truncation handling**: empty output with `finish_reason=length` retries once at a
  doubled token budget before being recorded as an explicit error.
- **Checkpointing**: per-question append-only journals under `results/checkpoints/`
  make resume work mid-benchmark; `append_run_history` is called by the engine at
  run end; history lock stealing (PID + timestamp) removes the permanent 30s stall;
  `fsync` before atomic replaces.
- **Config validation**: unknown benchmark names fail at load (typo = hard error,
  not a silently skipped benchmark); enabled-but-uncategorized benchmarks warn.
- **IFEval verifiers aligned with official semantics** (letterless lowercase/caps
  fail, case-insensitive repeat/end checks, seeded language detection, no JSON fence
  stripping).
- **README claims are data-driven**: "100% programmatic scoring" is only stated when
  no judge was used; judge-scored benchmarks are disclosed with the judge model.
- **Local-model detection** uses URL parsing (host/port) instead of a `"1234"`
  substring; LM Studio concrete-config parsing implemented (was a truncated function
  that crashed runs); fabricated `q8_0`/flash-attention defaults removed.
- **Log scrubbing** covers Anthropic (`sk-ant-`), OpenAI project (`sk-proj-`), xAI,
  Google, and GitHub token shapes.
- **`bench_192.py --bench` actually runs benchmarks now** (engine + save + history,
  proper exit codes); unknown model IDs are a hard error. Previously it printed a
  message and exited 0 without running anything.
- **CI**: added `windows-latest` to the matrix so the Windows sandbox (Job Objects,
  restricted tokens) is actually tested in CI.

## [Unreleased] — 2026-07-29

Deterministic-verifier hardening and code-benchmark fairness.

### Code-execution benchmarks: no more guaranteed-fail tasks
- **Runtime confinement shim** (`lite_bench/sandbox_child.py`, Layer 2.5): prepended
  to every sandboxed child. `open`/`io`/`os.open`/`sqlite3.connect` are confined to
  the sandbox directory (reads also allow the Python install so imports work); sockets
  are confined to loopback, with non-loopback connects failing fast (`OSError`) instead
  of hanging; and `os`/`shutil` are allowed but confined — process-spawning
  (`os.system`/`popen`/`exec*`/`spawn*`/`kill`/…) is blocked outright and every
  filesystem call is restricted to the sandbox dir (mirroring `windows_sandbox.py`).
  This makes BigCodeBench's file-I/O, `os`/`shutil`, and network tasks legitimately
  runnable.
- **AST blocklist realignment**: unblocked the modules the shim confines
  (`open`, `io`, `tempfile`, `pathlib`, `glob`, archives, `os`, `shutil`, `socket`,
  `ssl`, `select`, `smtplib`, `requests`, `urllib`, `http`, `getpass`, `sqlite3`,
  `codecs`, path helpers). Genuinely unconfineable modules (`subprocess`,
  `multiprocessing`, `ctypes`, `importlib`, `pickle`, `psutil`, `sys`, …) and all
  dunder/reflection escapes stay blocked. Previously ~23% of BigCodeBench-Hard was
  unpassable because its forced preambles use `open()`/`os`/`socket`.
- **Deterministic pre-sampling filter**: HumanEval/MBPP/BigCodeBench now drop, *before
  sampling*, tasks whose reference solution the sandbox would still reject. BigCodeBench
  scans the FULL reconstructed solution (forced `code_prompt` imports + body), excluding
  only the 9/148 Hard tasks that force `subprocess`/`psutil`/`sys` or use `hasattr`
  (139 remain passable); HumanEval drops `/160` (`eval`); MBPP drops `/596` (`sys`).
  `num_samples` is now an honest count of passable tasks. Note: this changes the sampled
  pools, so prior code-benchmark results won't resume.
- **Exclusion transparency**: benchmarks record how many tasks were filtered as
  ungradeable (`excluded_count` in the results JSON) and emit a note to the dashboard
  log, so a score is auditable.

### Verifier correctness
- **Single evaluation per question**: the engine now calls `evaluate_detailed` once and
  takes the score + metadata from it, instead of calling `evaluate()` *and*
  `evaluate_detailed()`. Code benchmarks no longer run the sandbox twice per question
  (2× cost, port-binding collisions, score/judge-log divergence).
- **Scientific-notation extraction**: `_extract_number` now understands `4.4e-9` and
  LaTeX `4.4 \times 10^{-9}` / `\cdot 10^{n}`, fixing SciBench false negatives (and a
  gold-side bug where a float gold like `4.4e-09` was misread as its exponent).
- **SciBench tolerance**: the absolute floor now scales with the gold magnitude
  (`1e-9 * max(1, |g|)`) instead of a fixed `1e-8` that marked any two sub-1e-8 answers
  equal.
- **MATH-500 symbolic equivalence**: a deterministic sympy fallback (no LLM) now marks
  factually-equal answers correct across forms (`2^5`≡`32`, `\frac{1}{2}`≡`0.5`,
  `\sqrt{4}`≡`2`) while preserving false-positive guards (`\sqrt{2}`≠`2`).

## [Unreleased] — 2026-07-29 (continued) — Post-0.2.0 robustness, security, and correctness polish. Pre-0.2.0 sample
leaderboards were reset/archived (`results/archive/`); the live `results/`
directory starts empty and is regenerated on the next run.

### Security — code-execution sandbox (Windows)
- **Three-layer sandbox**: model-generated code now runs under (1) an AST static
  scan, (2) a hardened subprocess (scrubbed env allowlist, throwaway cwd, wall-clock
  timeout), and (3) on Windows a fresh Job Object (`windows_sandbox.py`) that blocks
  grandchild processes and UI/clipboard access. `windows_sandbox.py` is now wired into
  the real code-exec path via `execute_sandboxed`.
- **Fail-closed opt-in gate** enforced *at the sandbox layer*
  (`execute_sandboxed(... allow_execution=False)` runs nothing) — a direct caller can
  never execute model code by accident, even if it skips the engine's bench-level skip.
- **Hardened AST scan**: added reflection / introspection modules (`gc`, `ast`,
  `pkgutil`, `_thread`, `importlib`, …) to the import blocklist; `getattr`/`hasattr`/
  `setattr`/`delattr`/`vars` are blocked outright, closing the name-based dunder escape
  (`getattr(o, "__subclasses__")`) at the root. Self-escape by importing the sandbox /
  harness modules (`windows_sandbox`, `lite_bench`) is vetoed.
- **API-key exfiltration hole closed**: the sandboxed child inherits only an allow-listed
  env (no `*_API_KEY` / `HF_TOKEN` / `PYTHONPATH`); the `/api/run` server keeps keys in a
  server-side registry and never echoes them.

### Scoring correctness
- **MATH-500 / AIME**: numeric comparison only fires when the *gold* answer is itself a
  plain number, so symbolic golds (`\sqrt{2}`, `3\sqrt{2}`, `2^5`) are no longer matched
  to digits pulled out of the model response. `\frac`/`\dfrac`/`\tfrac` no longer leak
  incidental digits.
- **Multiple-choice extraction**: lowercase article "a"/"i" and the pronoun "I" ("I
  think …") no longer hijack the answer letter — relevant for 10-option sets (A–J) where
  "I" is a valid option.
- **GPQA**: option-shuffle + gold-letter logic now handles both the Idavidrein column
  schema and the JSON-`metadata` mirror schema (`Correct Answer` / `Incorrect Answer N`),
  seeded by `seed:question` for determinism.
- **SuperGPQA**: hard subset filtered *before* sampling so a true n≈50 is drawn.
- **IFEval**: verifiers re-aligned to official semantics — `number_paragraphs` counts
  `***`-separated paragraphs; `more than` / `at most` / `equal to` relations; regex-safe
  keyword matching (`C++`).
- **Aggregation**: `None` (failed/unscored) benchmarks are excluded — never coerced to 0.0
  — so a single provider failure no longer tanks an otherwise-good model's category score.

### Engine & providers
- Reasoning-model telemetry (thinking tokens), retry-with-exponential-backoff + jitter,
  per-run checkpoint isolation, and None-score handling throughout.
- **Wait for a good response**: with `max_retries <= 0` (new default), a failed question
  stops advancing and retries transient provider errors (timeouts, 429, 5xx, connection
  resets, empty responses) with exponential backoff until a good response arrives or the
  user hits Force Stop. Stays visible in the dashboard via per-question retry notes and a
  throttled system log. Permanent errors (context length, content filter) and fatal
  auth/quota errors still give up immediately — they can never succeed. A positive
  `max_retries` keeps the old capped behaviour.
- **Interruptible backoff** (0.5s slices) so Force Stop unwinds during a retry wait instead
  of running a hung question; stopped mid-wait questions record as `cancelled`.

### Web dashboard
- Fixed startup blocker, CWD-relative asset paths, and robustness; fixed log-freeze,
  an `escapeAttr` XSS, and silent fetch failures in the SPA. `/api/run` validates
  Content-Type, Origin, and CSRF.
- **Error visibility**: the live cards show a capped error/retry line (char-limited so the
  grid stays readable) with the complete error available on hover; long provider
  exceptions no longer flood the web log. Live progress is now the count of completed
  questions (monotonic) instead of the out-of-order question id, and the scored/failed
  accounting matches the engine (provider errors are failures, not zeros).

### Reports
- `README.md` footer honors `SOURCE_DATE_EPOCH` (hermetic/reproducible builds); chart
  links are anchored to the real `charts_dir`; `None`-score and zero-model results render
  gracefully (N/A / "No results yet") instead of crashing.

### Tests & hygiene
- Expanded offline tests (MC non-hijack, MATH false-positive guard, GPQA mirror schema,
  None-score exclusion, hardened AST, sandbox fail-closed gate, Windows Job-Object self
  tests). Full suite green offline; `python-dotenv` declared as a dependency; generated
  charts/results/sandbox scratch are now gitignored and untracked.

## [0.2.0] - 2026-07-23

### ⚠️ Scoring v2 (Breaking Changes)
- **Seeded Random Sampling**: Replaced deterministic uniform strided dataset indexing with true seeded random sampling (`random.Random(seed).sample(...)`). Questions sampled differ from v0.1.0; results are not directly comparable to pre-v0.2.0 runs.
- **Strict HLE Scorer**: Removed substring free-pass matching; exact boxed, single-letter, or numerical extraction is required. Multimodal questions are filtered out at load time.
- **Tau-Bench Tool Matching**: Evaluates precise function name AND argument dictionary match.

### Added
- **Unified Engine (`lite_bench/engine.py`)**: Extracted all execution loops into a single engine with callback support.
- **Results Schema v2 (`lite_bench/results_store.py`)**: Stores Python, LiteLLM, Datasets versions, git SHA, per-benchmark question hashes, and full prompt/response text. Automatically drops stale benchmark keys from legacy runs.
- **Cost Tracking**: Integrated LiteLLM cost calculation per question (`total_cost_usd`) and added "Est. Cost" column to token usage tables.
- **Per-Model `max_tokens`**: Configurable per model in `config.yaml` or Web UI (defaults to 16,384 for reasoning models).
- **Wilson Confidence Intervals**: Per-benchmark tables in README show 95% Wilson score interval half-widths (±pp).
- **Web-First Dashboard**: Web UI (`web_app.py`) is the sole execution interface; removed deprecated CLI and terminal dashboard scripts.
- **Security Hardening**: Binding defaults to `127.0.0.1`, removed POST `env_vars` injection, sanitized `/api/config` responses, and added strict path traversal protection.

### Removed
- Removed `run_benchmark.py` CLI and `run_dashboard.py` terminal dashboard.
- Cleaned up tracked binaries (`archive.tar`, `files.zip`) and leftover test data fixtures.
