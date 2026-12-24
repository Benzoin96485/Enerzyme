"""Fixed-trace arithmetic analysis for Enerzyme models.

The optional Arb interpreter is imported only by enclosure requests.
Empirical replay and static inspection keep their normal dependencies.
"""

from .analysis import analyze_roundoff

__all__ = ["analyze_roundoff"]
