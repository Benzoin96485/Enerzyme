"""Check CPU basis schedules alongside the source-level rewrite report."""

from hashlib import sha256

from enerzyme.models.mp.fusion_cost import DEFAULT_MAX_VARIANTS


def assert_basis_search(plan, source, blocks, *, reads=1, limit=DEFAULT_MAX_VARIANTS):
    """The two CPU alternatives follow up to two source choices and share their cap."""
    if isinstance(reads, int):
        reads = [reads] * len(blocks)
    sites = [
        f"block{block}.fn._project_or_read" + (f"_{read}" if read else "")
        for block, count in zip(blocks, reads, strict=True) for read in range(count)
    ]
    expected = source["candidates"].copy()
    if sites:
        root = source["reference"]["graph_id"]
        expected[2:2] = [
            dict(graph_id=sha256(f"{root}/{rule}/v1".encode()).hexdigest(),
                 operations=[rule], sites=[f"{site}:{rule}" for site in sites])
            for rule in ("cpu_basis_linear", "cpu_basis_layout")
        ]
    assert plan == dict(source, candidates=expected[:limit],
                        truncated=source["truncated"] or len(expected) > limit)
