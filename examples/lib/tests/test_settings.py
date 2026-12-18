"""The thread limits for numba, joblib and OpenMP's wait policy are set before the numeric libraries load."""
import os

import lib  # noqa: F401
import lib.settings  # noqa: F401


def test_thread_limits_are_set():
    assert os.environ["NUMBA_NUM_THREADS"] == str(lib.THREADS)
    assert os.environ["LOKY_MAX_CPU_COUNT"] == str(lib.THREADS)
    assert os.environ["OMP_WAIT_POLICY"] == "PASSIVE"
