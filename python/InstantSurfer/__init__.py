"""InstantSurfer: multi-task MRI segmentation, reconstruction, and surface prediction."""

# PEP 440 distribution version (used by the packaging metadata).
__version__ = "0.1.0b0"

# Human-readable release tag, written into logs and output files.
RELEASE = "InstantSurferBeta-2026-08-06"


def configure_cuda_allocator():
    """Point the CUDA caching allocator at a fragmentation-resistant configuration.

    Must run before torch is imported: the allocator reads PYTORCH_CUDA_ALLOC_CONF
    from the environment, and setting it afterwards is at best version-dependent.
    This module deliberately imports nothing from torch so that both entry points can
    call it first thing.

    Every scan is resampled to 1 mm and padded to a multiple of 16, so scans of
    different sizes ask the allocator for differently sized blocks. Under the previous
    ``max_split_size_mb:32`` those large blocks were non-splittable, so a block cached
    for one scan could never serve the next and reserved memory climbed across a run
    until it hit the card's limit. ``expandable_segments:True`` (torch >= 2.1) backs
    the pool with one growable virtual segment instead, which removes that failure
    mode. An explicit setting in the environment always wins.
    """
    import os

    if os.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
        return os.environ["PYTORCH_CUDA_ALLOC_CONF"]

    try:  # read the version from the packaging metadata, without importing torch
        from importlib.metadata import version
        major, minor = (int(p) for p in version("torch").split("+")[0].split(".")[:2])
        expandable = (major, minor) >= (2, 1)
    except Exception:
        expandable = False

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (
        "expandable_segments:True" if expandable
        else "garbage_collection_threshold:0.5,max_split_size_mb:32")
    return os.environ["PYTORCH_CUDA_ALLOC_CONF"]
