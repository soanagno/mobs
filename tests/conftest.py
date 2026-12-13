"""Pytest configuration enforcing CPU execution and float64 runtime setup."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import mobs  # noqa: F401
