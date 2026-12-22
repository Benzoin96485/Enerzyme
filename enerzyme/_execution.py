"""Scoped PyTorch settings for Enerzyme commands."""

from contextlib import contextmanager


def deterministic_argument(parser):
    parser.add_argument("--deterministic", action="store_true",
                        help="require PyTorch deterministic algorithms during this command")


@contextmanager
def execution(deterministic=False, *, threads=None):
    """Leave the caller's settings intact, even on failure or parser exit."""
    if not deterministic and threads is None:
        yield
        return

    import torch

    before = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    workers = torch.get_num_threads()
    try:
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=False)
        if threads is not None and workers != threads:
            torch.set_num_threads(threads)
        yield
    finally:
        if deterministic:
            torch.use_deterministic_algorithms(before, warn_only=warn_only)
        if threads is not None and workers != torch.get_num_threads():
            torch.set_num_threads(workers)
