"""Coordinate model construction while e3nn changes its process-wide code generator."""
from contextlib import contextmanager
from threading import RLock

# Presets may temporarily change codegen even inside an ordinary registry build.
construction_lock = RLock()

# Scalar-seeded irreps stacks with a shared recipe adapter and validated
# joint coordinate derivatives on CPU and CUDA.
IRREPS_PRESETS = frozenset({"mace", "botnet", "nequip", "equflash", "eqnorm", "nequix", "mace_polar"})

# These presets have CPU Inductor checks in test/fixtures/e3nn_codegen_cpu.json
# or test/compiler/test_e3nn_codegen.py. Others can opt in to dual dispatch.
DEFAULT_DUAL_PRESETS = (IRREPS_PRESETS - {"equflash"}) | {"allegro", "equflashv2"}


@contextmanager
def traceable_e3nn_kernels():
    """Keep generated kernels as FX graphs during construction, then restore e3nn."""
    import e3nn

    with construction_lock:
        previous = e3nn.get_optimization_defaults()
        try:
            e3nn.set_optimization_defaults(jit_script_fx=False)
            yield
        finally:
            # e3nn 0.6 maps the legacy flag to jit_mode. Restore that mode last.
            e3nn.set_optimization_defaults(**{
                key: previous[key] for key in ("jit_script_fx", "jit_mode") if key in previous
            })
