"""CPU-only audit of TCR-epitope benchmark files (checks D1-D6 and D8 of the accompanying paper)."""
from .checks import audit, auroc_midrank, null_band  # noqa: F401

__version__ = "0.1.0"
