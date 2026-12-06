"""Formula plug-ins: one per member of each of the 11 families in the proposal.

Every generator plug-in is a function ``K -> np.ndarray[int64 or object]``
returning its first K outputs. The harness (``nprime.harness``) scores all of
them with the same four axes: coverage, purity, cost, first failure.
"""
from .generators import GENERATORS  # noqa: F401
from .counting import COUNTERS  # noqa: F401
