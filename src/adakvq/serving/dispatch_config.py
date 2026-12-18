"""Keep launch specialization and CUDA Graph keys consistent."""


def cold_split_count(meta, pool):
    return max(1, (meta.max_seq_len // 32 + pool.split_pages - 1) // pool.split_pages)


def grouped_high_enabled(meta, pool):
    if pool.hot_capacity == 128 and meta.num_reqs == 32:
        return False
    return meta.cold_jobs is not None and meta.num_reqs >= 16 and meta.max_seq_len > 8192


def cold_mask_enabled(meta, pool, cold_splits):
    if meta.num_reqs < 16:
        return False
    # The fifth 1024-token split is the first beyond the default L2 budget.
    return meta.max_seq_len > 8192 or (
        pool.hot_capacity == 128 and meta.num_reqs <= 32 and cold_splits >= 5
    )
