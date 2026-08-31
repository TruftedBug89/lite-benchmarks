"""The benchmark registry: every benchmark this studio can run, by name.

Responsibility
--------------
Map the benchmark ids used in ``config.yaml`` to their implementation class and
provide the single factory the engine goes through.

Invariants
----------
* The keys here are the **public benchmark ids** — they appear in
  ``config.yaml``, in stored results, and on the generated site. Renaming one
  silently orphans historical results, so treat this dict as an API.
* ``config.py`` validates configured names against this dict (via a lazy import
  to avoid an import cycle), so a name must exist here or the config is
  rejected at load time.
* Every registered class must keep ``uses_judge = False`` unless a review
  explicitly opts it in — see ``BenchmarkBase``.
"""

from __future__ import annotations

from ..config import BenchmarkConfig, Settings
from .base import BenchmarkBase
from .choice_bench import (
    ARCBenchmark,
    GPQABenchmark,
    MMLUProBenchmark,
    SuperGPQABenchmark,
)
from .code_bench import (
    BigCodeBenchBenchmark,
    BigCodeBenchHardBenchmark,
    HumanEvalBenchmark,
    HumanEvalPlusBenchmark,
    MBPPBenchmark,
    MBPPPlusBenchmark,
    SciCodeBenchmark,
)
from .math_scoring import (
    AIMEBenchmark,
    GSM8KBenchmark,
    MATH500Benchmark,
    SciBenchBenchmark,
)
from .qa_bench import IFEvalBenchmark, TauBenchBenchmark

__all__ = ["BENCHMARK_CLASSES", "create_benchmark"]

BENCHMARK_CLASSES: dict[str, type[BenchmarkBase]] = {
    "humaneval": HumanEvalBenchmark,
    "humanevalplus": HumanEvalPlusBenchmark,
    "mbpp": MBPPBenchmark,
    "mbppplus": MBPPPlusBenchmark,
    "bigcodebench": BigCodeBenchBenchmark,
    "bigcodebench_hard": BigCodeBenchHardBenchmark,
    "gpqa": GPQABenchmark,
    "scibench": SciBenchBenchmark,
    "arc": ARCBenchmark,
    "gsm8k": GSM8KBenchmark,
    "aime": AIMEBenchmark,
    "math_500": MATH500Benchmark,
    "mmlu_pro": MMLUProBenchmark,
    "ifeval": IFEvalBenchmark,
    "supergpqa": SuperGPQABenchmark,
    "scicode": SciCodeBenchmark,
    "tau_bench": TauBenchBenchmark,
}


def create_benchmark(name: str, config: BenchmarkConfig, settings: Settings) -> BenchmarkBase:
    """Instantiate the benchmark registered under ``name``.

    Raises ``ValueError`` for an unknown name — callers rely on that rather than
    a ``KeyError``, and ``config.py`` already rejects unknown names earlier.
    """
    cls = BENCHMARK_CLASSES.get(name)
    if cls is None:
        raise ValueError(f"Unknown benchmark: {name}")
    return cls(config, settings)
