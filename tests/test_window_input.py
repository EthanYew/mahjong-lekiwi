"""Questions answered in the window or the terminal (mahjong/window_input.py): a pseudo-terminal types, a fake OpenCV window presses."""
import os
import pty
import sys
import termios
import threading
import time

import cv2
import numpy as np
import pytest

from mahjong import face_down_play, face_down_rig, layout, window_input
from mahjong.terminal_keys import TerminalKeys, new_events


class Window:
    """OpenCV's windows, with no screen: what was drawn, and the keys a person presses in them (a list; -1 once it's empty)."""

    def __init__(self, monkeypatch):
        self.pressed, self.pictures, self.closed, self.mouse = [], {}, [], None
        monkeypatch.setattr(cv2, "imshow", lambda name, image: self.pictures.__setitem__(name, image))
        monkeypatch.setattr(cv2, "waitKeyEx", self.wait)
        monkeypatch.setattr(cv2, "waitKey", lambda ms=0: -1)
        monkeypatch.setattr(cv2, "destroyWindow", self.closed.append)
        monkeypatch.setattr(cv2, "setMouseCallback", lambda name, f: setattr(self, "mouse", f))

    def wait(self, ms):
        if ms == 1:                 # the one that drops what was pressed before the question
            return -1
        time.sleep(0.002)
        return self.pressed.pop(0) if self.pressed else -1


@pytest.fixture
def window(monkeypatch):
    return Window(monkeypatch)


@pytest.fixture
def terminal(monkeypatch):
    """A terminal as stdin; .type(text) types in it once the question is being read."""
    master, slave = pty.openpty()
    stream = os.fdopen(slave, "r")
    monkeypatch.setattr(sys, "stdin", stream)
    monkeypatch.setenv("DISPLAY", ":fake")
    before = termios.tcgetattr(slave)

    def typed(text, after=0.1):
        threading.Timer(after, lambda: os.write(master, text.encode())).start()
    yield typed
    time.sleep(0.02)
    assert termios.tcgetattr(slave) == before       # back to whole lines for the next input()
    stream.close()
    os.close(master)


def picture():
    return np.zeros((100, 848, 3), np.uint8)


def test_window_codes_become_the_keys_a_person_means():
    key = window_input.window_key
    assert [key(c) for c in (13, 10, 0xFF0D, 0xFF8D)] == [13] * 4
    assert (key(27), key(0xFF1B), key(8), key(0xFF08), key(32), key(ord("q"))) == (27, 27, 8, 8, 32, ord("q"))
    assert {key(c) for c in (-1, 0xFFE1, 0xFF51, 0xFF53)} == {window_input.NO_KEY}       # nothing, Shift, left, right


@pytest.mark.parametrize("place", ["window", "terminal", "both"])
def test_a_question_takes_its_line_from_the_window_or_the_terminal(window, terminal, capsys, place):
    if place == "window":
        window.pressed = [ord(c) for c in "S3=5X"] + [8, ord("C"), 13]
    elif place == "terminal":
        terminal("S3=5X\x7fC\n")
    else:
        window.pressed = [ord(c) for c in "S3="]
        terminal("5C\r")
    with window_input.showing(picture):
        assert window_input.ask("Right? ") == "S3=5C"
    assert capsys.readouterr().out.startswith("Right? S3=5")       # typed in the window, it still shows in the terminal
    assert window.pictures[window_input.WINDOW].shape[0] > 100      # the question is under the picture
    assert window.closed == [window_input.WINDOW]


def test_a_layout_is_placed_from_either_place(window, terminal):
    intrinsics, T = {"fx": 600.0, "fy": 600.0, "ppx": 424.0, "ppy": 240.0}, np.array([[0, -1, 0, 0.2], [-1, 0, 0, 0], [0, 0, -1, 0.6], [0, 0, 0, 1.0]])
    spots = [{"id": "S1", "xy": [0.2, 0.0], "yaw_deg": 0.0}]
    image = layout.render([], intrinsics, T)
    terminal("s")               # no Enter needed
    assert layout.place(lambda: image, spots, "S1", intrinsics, T)["action"] == "skip"
    window.pressed = [13]
    assert layout.place(lambda: image, spots, "S1", intrinsics, T)["action"] == "accept"
    mat = type("Mat", (), {"snapshot": lambda self: image, "intrinsics": intrinsics, "T_cam_to_base": T})()
    terminal("e")
    assert face_down_rig.guide(mat, {"tile": "", "laying": ""}, spots[0], None, text="Feed the wall", keys="e") == "e"
    seen = layout.live_view(mat, spots, by_eye=True, stacked=True)()
    assert seen.shape == image.shape and (seen != image).any()


def test_a_click_reaches_the_picture_and_not_the_question_under_it(window, terminal):
    clicks = []
    terminal("\n", after=0.3)
    threading.Timer(0.15, lambda: [window.mouse(cv2.EVENT_LBUTTONDOWN, 5, y, 0, None) for y in (40, 105)]).start()
    with window_input.showing(picture, window="wrist", on_click=lambda x, y: clicks.append((x, y)), keep=True):
        assert window_input.ask("On the tile? ") == ""
    assert clicks == [(5, 40)] and not window.closed
    assert window.pictures["wrist"].shape[0] == 100         # left up without the answered question


def test_ctrl_d_ends_it_as_input_does(window, terminal):
    terminal("\x04")
    with window_input.showing(picture), pytest.raises(EOFError):
        window_input.ask("? ")


def test_a_camera_with_no_picture_still_gets_the_question_asked(window, terminal, monkeypatch):
    def lost():
        raise RuntimeError("no frames")
    monkeypatch.setattr("builtins.input", lambda prompt: "typed")
    with window_input.showing(lost):
        assert window_input.ask("? ") == "typed"


def test_with_nothing_to_show_or_nowhere_to_show_it_it_is_input(window, terminal, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: "typed")
    assert window_input.ask("? ") == "typed"
    with window_input.showing(None):
        assert window_input.ask("? ") == "typed"
    monkeypatch.delenv("DISPLAY")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    with window_input.showing(picture):
        assert window_input.ask("? ") == "typed"
    assert not window.pictures


def test_a_script_reading_keys_already_gives_the_terminal_up_meanwhile(window, terminal):
    heard = []
    bench = TerminalKeys(new_events(), on_char=heard.append)
    bench.start()
    try:
        terminal("yes\n")
        with window_input.showing(picture):
            assert window_input.ask("? ") == "yes"
        assert not heard and bench.running.is_set()
    finally:
        bench.stop()


def test_esc_answers_only_where_the_question_says_so(window, terminal):
    window.pressed = [27]
    with window_input.showing(picture, esc="q"):
        assert window_input.ask("u or d? ") == "q"
    window.pressed = [27, ord("d"), 13]
    with window_input.showing(picture):
        assert window_input.ask("u or d? ") == "d"


def test_a_camera_lost_mid_question_is_tried_once_and_typing_goes_on(window, terminal):
    tries = []

    def view():
        tries.append(1)
        if len(tries) > 2:
            raise RuntimeError("no frames")
        return picture()
    terminal("ok\n")
    with window_input.showing(view):
        assert window_input.ask("? ") == "ok"
    assert len(tries) == 3


def test_the_drop_zone_and_the_wall_are_not_drawn_as_places_to_fill():
    intrinsics, T = {"fx": 600.0, "fy": 600.0, "ppx": 424.0, "ppy": 240.0}, np.array([[0, -1, 0, 0.2], [-1, 0, 0, 0], [0, 0, -1, 0.6], [0, 0, 0, 1.0]])
    out = np.zeros((480, 848, 3), np.uint8)
    face_down_play.mark_wall_and_zone(out, {"id": "L2", "xy": [0.2, 0.1]}, {"id": "zone", "xy": [0.2, -0.1]}, intrinsics, T)
    assert out.any() and not (out == layout.COLOURS["ok"]).all(axis=2).any()
