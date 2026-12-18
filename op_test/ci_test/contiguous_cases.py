CASES = [
    # name     experts size_n size_k total_m
    ("contiguous_", 16, 2048, 3584, 128),
    ("contiguous_", 16, 2048, 3584, 512),
    ("contiguous_", 16, 2048, 3584, 1024),
    ("contiguous_", 16, 2048, 3584, 2048),
    ("contiguous_", 16, 2048, 3584, 4096),
    ("contiguous_", 16, 2048, 3584, 131072),
    ("contiguous_", 16, 2048, 3584, 262144),
    ("contiguous_", 16, 3072, 3584, 128),
    ("contiguous_", 16, 3072, 3584, 512),
    ("contiguous_", 16, 3072, 3584, 1024),
    ("contiguous_", 16, 3072, 3584, 2048),
    ("contiguous_", 16, 3072, 3584, 4096),
    ("contiguous_", 16, 3072, 3584, 131072),
    ("contiguous_", 16, 3072, 3584, 262144),
    ("contiguous_", 16, 4096, 6144, 128),
    ("contiguous_", 16, 4096, 6144, 512),
    ("contiguous_", 16, 4096, 6144, 1024),
    ("contiguous_", 16, 4096, 6144, 2048),
    ("contiguous_", 16, 4096, 6144, 4096),
    ("contiguous_", 16, 4096, 6144, 131072),
    ("contiguous_", 16, 4096, 6144, 262144),
    ("contiguous_", 16, 6144, 2048, 128),
    ("contiguous_", 16, 6144, 2048, 512),
    ("contiguous_", 16, 6144, 2048, 1024),
    ("contiguous_", 16, 6144, 2048, 2048),
    ("contiguous_", 16, 6144, 2048, 4096),
    ("contiguous_", 16, 6144, 2048, 131072),
    ("contiguous_", 16, 6144, 2048, 262144),


    
]

correctness_check = True


# W8A8 accuracy-only address-boundary regressions. Constant weights permit an
# analytic reference, avoiding a multi-GiB reference GEMM. Checks share buffers.
LARGE_BUFFER_CASES = [
    {
        "name": "a_4gib",
        "experts": 144, "capacity": 4864, "valid_rows": 4779,
        "size_n": 1536, "size_k": 6144,
        "sample_rows": (0, 1376, 1408, 1440, 2000, 4778),
        "checks": (
            ("below_4GiB", 0, 143),
            ("rebased_slice", 136, 144),
            ("above_4GiB", 0, 144),
        ),
    },
    {
        "name": "b_4gib",
        "experts": 512, "capacity": 256, "valid_rows": 86,
        "size_n": 1536, "size_k": 6144,
        "sample_rows": None,  # Check every valid row.
        "checks": (
            ("below_2GiB", 0, 227),
            ("rebased_slice_2GiB", 224, 240),
            ("rebased_slice_4GiB", 448, 464),
            ("above_2GiB", 0, 256),
            ("above_4GiB", 0, 512),
        ),
    },
]
