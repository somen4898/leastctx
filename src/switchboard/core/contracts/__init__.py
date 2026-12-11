"""Reusable pytest contract suites. Requires the ``testing`` extra.

Subclass a contract in a ``Test*`` class and override its fixtures::

    class TestMyRouter(RouterContract):
        @pytest.fixture
        def router(self) -> Router:
            return MyRouter()
"""

from switchboard.core.contracts.minimizer import MinimizerContract
from switchboard.core.contracts.router import RouterContract
from switchboard.core.contracts.tool_selector import ToolSelectorContract

__all__ = ["MinimizerContract", "RouterContract", "ToolSelectorContract"]
