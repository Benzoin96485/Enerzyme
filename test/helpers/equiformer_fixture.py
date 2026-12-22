"""Limit unqualified upstream imports to one parity test module at a time."""

import sys

import pytest


def upstream_fixture(root):
    @pytest.fixture(autouse=True, scope="module")
    def upstream():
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

    return upstream
