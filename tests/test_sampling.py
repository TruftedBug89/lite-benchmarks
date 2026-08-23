from __future__ import annotations

from unittest.mock import MagicMock, patch

from lite_bench.config import BenchmarkConfig, Settings
from lite_bench.datasets import load_questions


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
