from __future__ import annotations

from unittest.mock import MagicMock, patch

from lite_bench.config import BenchmarkConfig, Settings
from lite_bench.datasets import _filter_fingerprint, load_questions


def _mock_dataset(mock_load_ds, n_rows: int = 10) -> MagicMock:
    """A fake HF dataset whose rows are {"id": i} so filters are easy to see."""
    mock_ds = MagicMock()
    mock_ds.__len__.return_value = n_rows
    mock_ds.__getitem__.side_effect = lambda idx: {"id": idx, "question": f"Q{idx}"}
    mock_load_ds.return_value = mock_ds
    return mock_ds


@patch("lite_bench.datasets.load_dataset")
def test_seeded_sampling_determinism(mock_load_ds):
    mock_ds = MagicMock()
    mock_ds.__len__.return_value = 100
    mock_ds.__getitem__.side_effect = lambda idx: {"id": idx, "question": f"Q{idx}"}
    mock_load_ds.return_value = mock_ds

    bench = BenchmarkConfig(
        name="test_bench", enabled=True, dataset="test/ds", num_samples=10
    )

    settings1 = Settings(seed=42)
    qs1 = load_questions(bench, settings1)

    settings2 = Settings(seed=42)
    qs2 = load_questions(bench, settings2)

    assert qs1 == qs2
    assert len(qs1) == 10

    settings3 = Settings(seed=999)
    # Clear internal cache for test
    from lite_bench.datasets import _cache

    _cache.clear()
    qs3 = load_questions(bench, settings3)

    assert qs1 != qs3
    assert len(qs3) == 10

@patch("lite_bench.datasets.load_dataset")
def test_corrupted_row_skipping(mock_load_ds):
    mock_ds = MagicMock()
    mock_ds.__len__.return_value = 5
    
    def mock_getitem(idx):
        if idx == 2:
            raise ValueError("Corrupted row")
        return {"id": idx, "question": f"Q{idx}"}
        
    mock_ds.__getitem__.side_effect = mock_getitem
    mock_load_ds.return_value = mock_ds

    bench = BenchmarkConfig(
        name="test_bench_corrupt", enabled=True, dataset="test/ds", num_samples=5
    )
    
    from lite_bench.datasets import _cache
    _cache.clear()
    
    qs = load_questions(bench, Settings())
    assert len(qs) == 4
    assert all(q["id"] != 2 for q in qs)

@patch("lite_bench.datasets.load_dataset")
@patch("os.environ", new_callable=dict)
def test_offline_fallback(mock_environ, mock_load_ds):
    import urllib.error
    
    # First call fails with network error, second call (offline) succeeds
    mock_ds = MagicMock()
    mock_ds.__len__.return_value = 2
    mock_ds.__getitem__.side_effect = lambda idx: {"id": idx}
    
    mock_load_ds.side_effect = [urllib.error.URLError("Network unreachable"), mock_ds]
    
    bench = BenchmarkConfig(name="test_bench_offline", enabled=True, dataset="test/ds", num_samples=2)
    
    from lite_bench.datasets import _cache
    _cache.clear()
    
    qs = load_questions(bench, Settings())
    assert len(qs) == 2
    assert mock_load_ds.call_count == 2


# --- 4.1: the dataset cache key must distinguish distinct row filters -------

def test_filter_fingerprint_distinguishes_lookalike_filters():
    """Every lambda is named "<lambda>", so a qualname-based key collapses
    different predicates onto one cache entry. The fingerprint must not."""
    lambda_a = lambda row: row["id"] < 3  # noqa: E731
    lambda_b = lambda row: row["id"] >= 7  # noqa: E731
    lambda_c = lambda row: row["id"] < 3  # noqa: E731  (identical to lambda_a)

    assert _filter_fingerprint(lambda_a) != _filter_fingerprint(lambda_b)
    # Structurally identical filters keep a stable key and still share cache.
    assert _filter_fingerprint(lambda_a) == _filter_fingerprint(lambda_c)
    assert _filter_fingerprint(lambda_a) == _filter_fingerprint(lambda row: row["id"] < 3)

    # Same code, different closure -> different predicate -> different key.
    def make_filter(threshold: int):
        return lambda row: row["id"] < threshold

    assert _filter_fingerprint(make_filter(3)) != _filter_fingerprint(make_filter(9))


def test_filter_fingerprint_distinguishes_partials_and_callables():
    """functools.partial-bound arguments change which rows are selected."""
    import functools

    def below(row, limit):
        return row["id"] < limit

    class Selector:
        def __init__(self, limit: int):
            self.limit = limit

        def __call__(self, row):
            return row["id"] < self.limit

    base = _filter_fingerprint(functools.partial(below, limit=3))
    assert base != _filter_fingerprint(functools.partial(below, limit=8))
    assert base == _filter_fingerprint(functools.partial(below, limit=3))
    # Bound methods are keyed by instance state, not by id() (which is unstable
    # and reusable after garbage collection).
    assert _filter_fingerprint(Selector(3)) != _filter_fingerprint(Selector(8))
    assert _filter_fingerprint(Selector(3)) == _filter_fingerprint(Selector(3))


@patch("lite_bench.datasets.load_dataset")
def test_distinct_row_filters_do_not_collide_in_cache(mock_load_ds):
    """Two benchmarks that share dataset/split/seed/count but filter
    differently must not be served each other's sampled questions."""
    import lite_bench.datasets as datasets

    _mock_dataset(mock_load_ds, n_rows=10)
    datasets._cache.clear()

    kwargs = dict(name="shared_bench", enabled=True, dataset="test/ds", num_samples=3)
    low = load_questions(
        BenchmarkConfig(**kwargs), Settings(seed=42), row_filter=lambda row: row["id"] < 3
    )
    high = load_questions(
        BenchmarkConfig(**kwargs), Settings(seed=42), row_filter=lambda row: row["id"] >= 7
    )

    assert [q["id"] for q in low] == [0, 1, 2]
    assert [q["id"] for q in high] == [7, 8, 9]
    # Both filters really loaded the dataset (no false cache hit).
    assert mock_load_ds.call_count == 2


@patch("lite_bench.datasets.load_dataset")
def test_identical_row_filters_still_share_the_cache(mock_load_ds):
    """Distinguishing filters must not over-invalidate: an equivalent filter
    still hits the cached sample (avoids a second dataset download)."""
    import lite_bench.datasets as datasets

    _mock_dataset(mock_load_ds, n_rows=10)
    datasets._cache.clear()

    kwargs = dict(name="shared_bench", enabled=True, dataset="test/ds", num_samples=3)
    first = load_questions(
        BenchmarkConfig(**kwargs), Settings(seed=7), row_filter=lambda row: row["id"] < 3
    )
    second = load_questions(
        BenchmarkConfig(**kwargs), Settings(seed=7), row_filter=lambda row: row["id"] < 3
    )

    assert first == second
    assert mock_load_ds.call_count == 1
