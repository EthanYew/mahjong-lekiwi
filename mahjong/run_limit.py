"""One parallel test run at a time on this computer, on at most 8 workers (`tests/conftest.py` applies it).

2026-12-31: a session ran the fast tests as three 7-worker runs at once. A worker takes 1-1.6 GB, so they filled the 30 GB, and
Ubuntu's memory guard (systemd-oomd) killed the whole terminal, with every Claude session started from it, twice in 8 minutes. A rule in a doc
wouldn't hold: separate sessions, the commit hook and the merge queue don't know about each other. So the tests wait their turn themselves.
"""

import contextlib
import fcntl
import os
import time
from pathlib import Path

MAX_WORKERS = 8
WAIT_S = 900            # a few runs' worth (one is ~3 min); past it something is stuck, and saying so beats waiting for good
NO_TURN = 75            # pytest's exit code when its turn never came: nothing was tested, which isn't a failure (its own codes are 0-5)
LOCK = Path.home() / ".cache" / "mahjong-lekiwi" / "test_run.lock"     # one for every checkout; not /tmp, which a session may move
HELD = "MAHJONG_TEST_RUN_HELD"      # set by the run that holds the lock: a pytest one of its tests starts mustn't wait for it


def take(path=LOCK, wait_s=WAIT_S, say=print, poll_s=1.0):
    """The lock as an open file, once no other run has it; None if this process is part of the run that does. The system drops the lock when the
    process ends, however it ends, so a killed run never blocks the next. TimeoutError, naming the holder, after `wait_s`."""
    if os.environ.get(HELD):
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = open(path, "a+")
    give_up, told = time.monotonic() + wait_s, False
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            holder = path.read_text().strip() or "another run"
            if time.monotonic() >= give_up:
                lock.close()
                raise TimeoutError(f"waited {wait_s:.0f} s for another test run to end: {holder}. If it's stuck, stop it.") from None
            if not told:
                say(f"Waiting for another test run on this computer to end: {holder}")
                told = True
            time.sleep(poll_s)
    lock.truncate(0)
    lock.write(f"pid {os.getpid()} in {Path.cwd()}, started {time.strftime('%H:%M:%S')}\n")
    lock.flush()
    os.environ[HELD] = str(os.getpid())
    return lock


def release(lock):
    if lock is not None:
        os.environ.pop(HELD, None)
        lock.close()


@contextlib.contextmanager
def turn(**options):
    """This computer's turn to run tests, for a caller that times them: the wait comes first, so a timeout inside covers only the tests.
    A pytest started inside doesn't wait again. TimeoutError if the turn never came."""
    lock = take(**options)
    try:
        yield
    finally:
        release(lock)
