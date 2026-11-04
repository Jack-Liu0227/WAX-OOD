"""Shared pytest configuration for the repository test suite.

The ``tests`` directory is added to ``sys.path`` so that helper modules which are not
test modules themselves (for example ``ood_figure_fixture``) can be imported by name
from several test modules without turning ``tests`` into a package.
"""

from __future__ import annotations

import sys
from pathlib import Path

TESTS_ROOT = Path(__file__).resolve().parent
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))
