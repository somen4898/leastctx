"""Shared fixtures for all test areas. The only conftest.py in tests/."""

import os

# litellm must never fetch its remote price map during tests.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

pytest_plugins = ["pytester"]
