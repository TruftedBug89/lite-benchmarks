# Agent Orchestration & Testing Guide: Tips, Tricks & Invariants

This guide compiles practical architectural patterns, concurrency heuristics, and auditing strategies developed while orchestrating large-scale multi-model LLM benchmarking across constrained local hardware (e.g., Raspberry Pi inference/routing gateways) and host testbeds.

---

## 1. Gateway Pacing & Hardware Constraints (The "Pi Saturation Cliff")

When routing benchmarks through low-power gateway devices (e.g., Raspberry Pi, mini-PCs, or edge reverse-proxies):

- **The Problem**: Opening high concurrency (e.g., 16+ simultaneous TCP connections) saturates the gateway's socket backlog, RAM, and proxy worker pool, resulting in `Connection error (10061)`, `502 Bad Gateway`, or false `429 RateLimit` errors.
- **The Two-Tier Concurrency Formula**:
  $$\text{Total Active Streams} = \text{max\_concurrent\_models} \times \text{max\_concurrency\_per\_model}$$
  - Pacing at `max_concurrent_models: 2` and `max_concurrency: 2` (4 total simultaneous HTTP streams) gives optimal throughput while maintaining **100% gateway uptime and zero dropped sockets**.
- **Staggered Request Starts**: Never fire worker requests in an instant burst. Add a tiny jitter (e.g., 100–300ms random offset) between worker starts to prevent socket stampedes.
- **Circuit Breakers with Backoff**: If a model endpoint returns connection errors 3 times in a row, trigger a circuit breaker with exponential backoff (e.g., 5s $\rightarrow$ 10s $\rightarrow$ 20s) rather than a tight polling loop that prevents the remote service from recovering.

---

## 2. Idempotent Journal Checkpoints & Resuming Runs

Long-running test runs across dozens of models and benchmarks inevitably encounter network blips, quota resets, or restarts.

- **Streaming JSONL Journals**:
  - Write each evaluated question to `results/checkpoints/<model>___<benchmark>.jsonl` with an atomic file append.
  - Never hold results solely in process memory; if the process dies, you lose at most 1 question.
- **Condition Hashing**:
  - Record a hash of runtime conditions (`provider`, `temperature`, `max_tokens`, `thinking_effort`, `seed`) in the checkpoint journal header.
  - **Resume Logic**:
    - **Identical conditions**: Replay the journal in milliseconds and resume from question $N+1$.
    - **Changed conditions**: If the user changed temperature or token caps, automatically re-run cleanly to prevent contaminated, non-comparable benchmark results.
- **Manifest Tracking**:
  - Keep a high-level manifest (`results/run_manifest.json`) marking which benchmarks are `complete` vs `in_progress` to enable zero-overhead skipping of completed evaluations on startup.

---

## 3. Sandboxed Code Execution & AST Defense

Running hundreds of LLM-generated solutions for coding benchmarks (`BigCodeBench`, `HumanEval+`, `MBPP+`, `SciCode`) requires defense in depth:

- **Static AST Pre-Screening**:
  - Parse candidate code with Python's `ast` module before execution.
  - Block prohibited calls statically (e.g., `os.system`, `subprocess.Popen`, socket networking, filesystem overwrites, `psutil`).
  - Pre-screening catches unsafe constructs in < 1ms without needing to spawn a sandbox process.
- **Process Isolation (Windows Job Objects & POSIX Limits)**:
  - Run the test harness in a disposable temporary directory (`tempfile.mkdtemp(prefix="litebench_sbx_")`).
  - Restrict child process tokens to low integrity and assign them to a Windows Job Object with strict CPU, wall-clock, and memory limits.
- **Verdict Nonce Authentication**:
  - Generate a secure random token (`secrets.token_hex(32)`) passed into the harness runner environment.
  - The harness signs the verdict with this nonce. Because the untrusted code never has access to the nonce, malicious model code cannot spoof a `PASS` verdict by printing fake test output.

---

## 4. Multi-Tier LLM Verifier & Fast Judge Failover

Deterministic exact matching fails on open-ended reasoning and mathematical derivations (e.g., equivalent fractions, LaTeX formatting variations).

- **Tiered Verifier Architecture**:
  - **Primary Judge**: Fast, high-throughput model (e.g., `Gemini 3.5 Flash Lite` at ~760ms latency) to handle 95%+ of grading volume.
  - **Fallback Judge**: Heavyweight reasoning model (e.g., `Gemini 3.7 Flash` at ~2,500ms latency) automatically engaged on primary judge timeouts or HTTP 5xx errors.
- **LiteLLM Provider Normalization**:
  - *Gotcha*: When sending models named `gemini/*` to a custom OpenAI-compatible proxy (like LiteLLM or vLLM on a LAN), LiteLLM default logic attempts to invoke Google's cloud SDK instead of sending standard OpenAI HTTP requests.
  - *Fix*: Normalize model names by prefixing `openai/` whenever a custom `api_base` is configured:
    ```python
    def normalize_model_id(model_id: str, api_base: str | None = None) -> str:
        if api_base and not model_id.startswith("openai/"):
            return f"openai/{model_id}"
        return model_id
    ```
- **Self-Judging Detection**:
  - If the candidate model being tested shares the same weights or endpoint as the judge model, flag a `WARNING: self-judging biases scores` in logs to maintain scientific integrity.

---

## 5. The 3% Empirical Audit Pattern

Never trust automated evaluation suites blindly. Periodically execute a statistical sample audit:

- **Audit Sample Size**:
  - Randomly draw 3% of all completed question items across every benchmark category (Coding, Reasoning, Science, Math, Instruction Following).
- **Three-Vector Validation**:
  1. **Sandbox Accuracy**: Re-execute sampled test cases to verify that assertions match the reported score (1.0 vs 0.0) with zero false positives.
  2. **Judge Schema & Reasoning**: Verify that the judge's extracted answer matches ground truth mathematically or semantically, and that the assigned score strictly reflects the rubric.
  3. **Error Categorization**: Separate legitimate model failures (wrong algorithm, syntax error) from harness/environment failures (missing libraries, timeout).

---

## 6. Non-Blocking Real-Time Observability

When running massive sweeps while the user works or games on the host PC:

- **Decoupled Web Server & Engine**:
  - Host a lightweight SSE (Server-Sent Events) HTTP server (`web_app.py`) on `127.0.0.1:8000`.
  - The benchmark engine dispatches event callbacks (`on_question_start`, `on_token`, `on_question_done`) to an in-memory queue.
  - Browser clients stream live token outputs and update charts via SSE without polling or disk thrashing.
- **Resource Footprint**:
  - Keep CPU utilization below 3% and GPU at 0% on the local host by offloading generation to the inference gateway and keeping local processing purely to orchestration, JSON serialization, and lightweight sandboxed checks.

---

## 7. Universal Max Reasoning & Resilient Token Extraction

When evaluating modern reasoning models (DeepSeek-R1, Qwen Thinking, Gemini Thinking, HY3):

- **Always Default to Max Reasoning**:
  - Send `thinking_effort: max` (or `reasoning_effort: high` on wire) across all models.
  - If a specific provider endpoint rejects `reasoning_effort` with a parameter error (400), gracefully step down through the effort ladder (`max` $\rightarrow$ `high` $\rightarrow$ `medium` $\rightarrow$ `low`) before dropping it.
- **The "0 Thinking Tokens" Bug & Resilient Extraction**:
  - Many gateways and provider wrappers do not standardize where reasoning tokens are reported:
    1. `usage.completion_tokens_details.reasoning_tokens` (OpenAI standard)
    2. `usage.completion_tokens_details.thinking_tokens` (Anthropic / LiteLLM)
    3. `usage.reasoning_tokens` or `usage.thinking_tokens` (top-level usage dicts)
    4. `usage.output_tokens_details.reasoning_tokens`
    5. **Implicit Total Tokens Difference**: Gateways often report `total_tokens` including thinking, but only report standard prompt and completion tokens. When `total_tokens > (prompt_tokens + completion_tokens)`, the difference is extracted as `thinking_tokens`.
    6. **Streaming & `<think>` Tags**: If usage objects omit reasoning tokens entirely, calculate thinking tokens from accumulated `delta.reasoning_content` stream chunks or text within `<think>...</think>` tags.

---

## 8. Hardware & Metadata Scoping: Local vs Online AI Invariants

- **The Problem**: Labeling remote or online models with local hardware tags (e.g. `⚡ FA: Off`, `quant: Q8_0`) confuses benchmarks because internal GPU kernel flags on remote servers are unknown.
- **Strict Separation**:
  - **Local Models** (`localhost`, `127.0.0.1`, local LM Studio / Ollama instances): Detect and display exact GGUF quantization (`Q4_K_M`, `Q8_0`), KV cache quant, and Flash Attention toggles.
  - **Online / Remote Models** (`192.168.50.57`, Endpoint 57, Cloud APIs): Suppress all quantization and Flash Attention metadata (`null`). Never fabricate or assume hardware settings for remote inference nodes.

---

## 9. HTTP Error Handling: The 5-Attempt Ladder & Non-Zero Scoring

- **The Flaw of Scoring Network Glitches**:
  - In earlier runs, transient HTTP errors (429 RateLimit, 502/503 Bad Gateway, timeouts) gave up after 2–3 attempts and recorded `[Error: ...]` with `score: 0.0`. This artificially penalized models (e.g., DeepSeek v4 dropped from 100% to 86% on HumanEval+ purely due to 7 rate limit drops).
- **The Invariant Policy**:
  - **Exact 5-Attempt Schedule**: Retry HTTP errors 5 times using the schedule: **1s $\rightarrow$ 16s $\rightarrow$ 30s $\rightarrow$ 60s**.
  - **Exempt from Fast Circuit Breakers**: The 3x consecutive-error circuit breaker only applies to permanent deterministic code/prompt failures, never to HTTP/transient errors.
  - **Never Given As A Scored Result**: If an HTTP error remains unresolved after 5 attempts, it is tagged as `status: "http_error"` with `score: None`.
  - **Queue Preservation & Partial Resumption**:
    - The failed question is removed from the active queue so the run can proceed to other questions.
    - It is marked in the checkpoint/summary as `partial: true`.
    - `_journal_replay()` ignores `http_error` entries, ensuring that on the next `--continue` execution, the question is automatically re-queued and retried without re-running finished questions.

