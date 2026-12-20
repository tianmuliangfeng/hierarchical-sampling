"""Exact enumeration of rooted trees on a fixed labeled leaf set."""
from functools import cache
from itertools import product


def submasks(mask):
    part = (mask - 1) & mask
    while part:
        yield part
        part = (part - 1) & mask


@cache
def partitions(mask):
    """Unordered partitions, each exactly once (the first block contains the lowest bit)."""
    if not mask:
        return ((),)
    first, rest = mask & -mask, mask & (mask - 1)
    blocks = [rest, *submasks(rest)] if rest else []
    blocks.append(0)
    return tuple((first | block,) + tail for block in blocks for tail in partitions(rest ^ block))


@cache
def splits(mask):
    return tuple(parts for parts in partitions(mask) if len(parts) >= 2)


@cache
def explicit_trees(mask):
    if mask.bit_count() == 1:
        return (mask,)
    return tuple(tuple(nodes) for part in splits(mask)
                 for nodes in product(*(explicit_trees(child) for child in part)))


@cache
def leaves(tree):
    if isinstance(tree, int):
        return tree
    return sum(leaves(child) for child in tree)
