"""Limit unqualified upstream imports to one parity test module at a time."""

from contextlib import contextmanager
import sys

import pytest


@contextmanager
def upstream_modules(root):
    """Expose one pinned implementation to a parity test or source audit."""
    # Both checkouts use bare names such as layer_norm and transformer_block.
    # Preserve any names already in use by other test modules, including eSCN.
    names = {file.stem for file in root.glob("*.py") if file.stem != "__init__"}
    saved = {key: sys.modules.pop(key) for key in names if key in sys.modules}
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(root)
        try:
            yield
        finally:
            for key in names:
                sys.modules.pop(key, None)
            sys.modules.update(saved)


def upstream_fixture(root):
    @pytest.fixture(autouse=True, scope="module")
    def upstream():
        with upstream_modules(root):
            yield

    return upstream
