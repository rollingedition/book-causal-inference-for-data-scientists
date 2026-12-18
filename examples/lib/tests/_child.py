"""Runs in a child process: prints a digest of every user-level scenario's observed columns, for the determinism test."""
import sys

import lib  # noqa: F401  (first, as every example does)
import hashlib

import numpy as np

from lib import world

chunks = []
for name in world.SCENARIOS:
    for key in sorted(world.scenario(name).observed):
        column = world.scenario(name).observed[key]
        if column.dtype == object:
            chunks.append("|".join(column.tolist()).encode())
        else:
            chunks.append(np.ascontiguousarray(column).tobytes())
chunks.append(np.ascontiguousarray(world.courier_penalty()).tobytes())
digest = hashlib.sha256(b"".join(chunks)).hexdigest()
sys.stdout.write(digest + "\n")
