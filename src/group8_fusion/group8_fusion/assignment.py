"""One-to-one decoding of learned object association scores."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def assign_with_abstention(scores, null_scores, eligible, min_score):
    """Maximise total score across valid pairs and one private null per query."""
    rows, cols = scores.shape
    result = np.full(rows, -1, dtype=int)
    if not rows or not cols:
        return result
    finite_null = np.where(np.isfinite(null_scores), null_scores, np.inf)
    valid = (eligible & np.isfinite(scores) & (scores >= min_score)
             & (scores > finite_null[:, None]))
    # Subtract each query's abstention score so it competes on gain from matching.
    gains = np.full((rows, cols + rows), -1.0)
    np.subtract(scores, finite_null[:, None], out=gains[:, :cols], where=valid)
    gains[np.arange(rows), cols + np.arange(rows)] = 0
    matched_rows, matched_cols = linear_sum_assignment(gains, maximize=True)
    real = matched_cols < cols
    result[matched_rows[real]] = matched_cols[real]
    return result
