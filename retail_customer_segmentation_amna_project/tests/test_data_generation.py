import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_generation import _exact_invoice_line_counts

def test_invoice_line_counts_have_exact_total_and_valid_sizes():
    rng = np.random.default_rng(42)
    counts = _exact_invoice_line_counts(rng, invoice_count=5000, total_lines=15000)
    assert len(counts) == 5000
    assert int(counts.sum()) == 15000
    assert counts.min() >= 1
    assert counts.max() <= 5
