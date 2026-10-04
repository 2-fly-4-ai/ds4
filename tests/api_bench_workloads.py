"""Pure fixture construction shared by API performance/control tests."""

REFERENCE_NOTE = "Reference note: the archive stores versioned documents with checksummed writes and recovery from committed transactions.\n"


def reference_background(lines, miss_key=None):
    """Preserve the original workload; optionally force an early prefix miss.

    The caller must use the same key on both A/B arms and a distinct key for
    each request. This is a negative control, not a new representative workload.
    """
    if lines < 0:
        raise ValueError("background line count must be nonnegative")
    if miss_key is not None and (not lines or not miss_key):
        raise ValueError("forced prefix miss requires a nonempty long background and key")
    prefix = "" if miss_key is None else f"Benchmark reference id: {miss_key}\n"
    return prefix + REFERENCE_NOTE * lines
