"""One parallel test run at a time, on at most 8 workers (mahjong/run_limit.py)."""

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from mahjong import run_limit

REPO = Path(__file__).resolve().parents[1]
HOLD = "import sys, time; from pathlib import Path; from mahjong import run_limit; lock = run_limit.take(Path(sys.argv[1])); print('held', flush=True); time.sleep(60)"


@pytest.fixture
def other_run(tmp_path, monkeypatch):
    """Another process that holds the lock, as another session's test run would."""
    monkeypatch.delenv(run_limit.HELD, raising=False)       # these tests may themselves run under the real lock
    path = tmp_path / "test_run.lock"
    process = subprocess.Popen([sys.executable, "-c", HOLD, str(path)], cwd=REPO, stdout=subprocess.PIPE, text=True)
    assert process.stdout.readline().strip() == "held"
    yield path, process
    process.kill()
    process.wait()


def test_a_second_run_waits_and_names_the_first(other_run):
    path, process = other_run
    said = []
    with pytest.raises(TimeoutError, match=f"pid {process.pid}"):
        run_limit.take(path, wait_s=0.2, say=said.append, poll_s=0.05)
    assert len(said) == 1 and str(REPO) in said[0]


def test_a_killed_run_lets_the_next_one_start(other_run):
    path, process = other_run
    process.send_signal(signal.SIGKILL)
    process.wait()
    lock = run_limit.take(path, wait_s=5, poll_s=0.05)
    assert f"pid {os.getpid()} " in path.read_text()
    run_limit.release(lock)
    assert run_limit.HELD not in os.environ


def test_a_run_started_by_the_one_holding_the_lock_doesnt_wait(other_run, monkeypatch):
    path, _ = other_run
    monkeypatch.setenv(run_limit.HELD, "1")
    assert run_limit.take(path, wait_s=0) is None


def test_a_turn_covers_the_runs_started_inside_it_and_ends(tmp_path, monkeypatch):
    monkeypatch.delenv(run_limit.HELD, raising=False)
    path = tmp_path / "test_run.lock"
    with run_limit.turn(path=path):
        assert run_limit.take(path, wait_s=0) is None
    run_limit.release(run_limit.take(path, wait_s=0))       # free again


def test_a_turn_that_never_comes_has_its_own_exit_code(monkeypatch, capsys):
    import conftest

    def never(**_):
        raise TimeoutError("waited 900 s")
    monkeypatch.setattr(run_limit, "take", never)
    config = type("C", (), {"option": type("O", (), {"numprocesses": 8, "maxprocesses": None})()})()
    with pytest.raises(SystemExit) as end:
        next(conftest.pytest_cmdline_main(config))
    assert end.value.code == run_limit.NO_TURN and "Not tested: waited 900 s" in capsys.readouterr().err
    assert f"-eq {run_limit.NO_TURN} ]" in (REPO / "scripts" / "hooks" / "pre-commit").read_text()


@pytest.mark.parametrize("asked, workers", [("16", 8), ("auto", None), ("2", 2)])
def test_pytest_is_held_to_eight_workers(asked, workers, tmp_path):
    """The real conftest and xdist, on a test file that says how many workers there are."""
    pytest.importorskip("xdist")
    probe = tmp_path / "test_probe.py"
    probe.write_text("import os\ndef test_n(): open(os.environ['PROBE'], 'w').write(os.environ['PYTEST_XDIST_WORKER_COUNT'])\n")
    # HOME: its own lock, so this waits for nobody; HELD off, so it takes that lock
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_") and k != run_limit.HELD}
    env |= {"PROBE": str(tmp_path / "n"), "HOME": str(tmp_path)}
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-c", str(REPO / "pytest.ini"), "--confcutdir", str(REPO),
                           "-n", asked, "-p", "conftest", str(probe)], cwd=REPO, env=env | {"PYTHONPATH": str(REPO / "tests")},
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    n = int((tmp_path / "n").read_text())
    assert n == workers if workers else n <= run_limit.MAX_WORKERS
    assert (tmp_path / ".cache" / "mahjong-lekiwi" / "test_run.lock").exists()
