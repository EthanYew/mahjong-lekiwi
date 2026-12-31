"""Questions and keys answered in either place: the OpenCV window on screen, or the terminal the script runs in.

Until 2026-12-31 a window that showed where to lay tiles heard only keys typed in the window, and most other questions only the
terminal, so a person laying tiles had to keep moving the focus. Here both are read at once:

- `keys()`: for a loop that draws a window and acts on single keys (layout.place, face_down_rig.guide).
- `ask()`: stands in for input(). Inside `showing(view)` it draws `view()` live with the question under it, and takes the line
  typed in the window, the terminal, or part in each. Outside it, or where no window can open, it is input().

The terminal is read by terminal_keys.TerminalKeys, so prompts that need a whole line (terminal_keys.line_input) still get one.
OpenCV's windows only work from the main thread, and only answer while something pumps them: `ask` closes its window once
answered, because the arm usually moves next.
"""
import collections
import contextlib
import os
import sys
import threading

import cv2
import numpy as np

from .terminal_keys import TerminalKeys, line_input, new_events

WINDOW = "where the tiles go (RealSense view)"
NO_KEY, ENTER, ESC = 255, 13, 27
ERASE = (8, 127)
X11_KEYS = {0xFF0D: ENTER, 0xFF8D: ENTER, 0xFF1B: ESC, 0xFF08: 8, 0xFFFF: 127}      # Enter (the keypad's too), Esc, Backspace, Delete
HERSHEY = str.maketrans({"→": "->", "←": "<-", "—": "-", "–": "-", "°": " deg", "×": "x", "±": "+/-", "’": "'"})     # OpenCV's font is ASCII
_showing = []               # the views `showing` has open, innermost last: (view, window, on_click, keep, esc)


def window_key(code):
    """cv2.waitKeyEx's code as one key: its character code, ENTER, ESC, or NO_KEY for none and for keys nobody asks for."""
    if code < 0:
        return NO_KEY
    code = X11_KEYS.get(code & 0xFFFF, code & 0xFFFF)       # the low byte alone, as waitKey gives, would make Shift and the arrows into letters
    if code == 10:
        return ENTER
    return code if code in (*ERASE, ENTER, ESC) or 32 <= code < 127 else NO_KEY


class TypedKeys(TerminalKeys):
    """The terminal's keys, queued with the codes a window gives. Arrows mean nothing here."""

    def __init__(self, stream=None):
        super().__init__(new_events(), stream=stream)
        self.typed = collections.deque()

    def handle(self, key):
        if key == "esc":
            self.typed.append(ESC)
        elif len(key) == 1 and ord(key) < 128:
            self.typed.append(ENTER if key in "\r\n" else ord(key))

    def next(self):
        return self.typed.popleft() if self.typed else NO_KEY


@contextlib.contextmanager
def keys(wait_ms=30, wait_key=None, stream=None):
    """Yields wait_key() -> the next key pressed in the window or typed in the terminal, NO_KEY if none within wait_ms. It pumps the
    window. No Enter is needed in the terminal. wait_key: used as it is instead (tests)."""
    if wait_key is not None:
        yield wait_key
        return
    terminal = TypedKeys(stream)

    def either():
        key = window_key(cv2.waitKeyEx(wait_ms))
        return key if key != NO_KEY else terminal.next()
    with line_input():          # a bench's own key reader would take half of what's typed
        cv2.waitKeyEx(1)        # a key pressed in a window left open while the arm moved isn't an answer; start() drops the terminal's
        terminal.start()
        try:
            yield either
        finally:
            terminal.stop()


@contextlib.contextmanager
def showing(view, window=WINDOW, on_click=None, keep=False, esc=None):
    """Questions `ask` puts inside this show view() (a BGR frame, called again and again) in `window`. view None: nothing changes,
    so a caller needn't branch for --sim or --no-view. on_click(x, y): a left click on the picture. keep: leave the window open
    after the answer (whoever does keeps it pumped). esc: what Esc answers, at once (None: Esc does nothing, as in input())."""
    if view is None:
        yield
        return
    _showing.append((view, window, on_click, keep, esc))
    try:
        yield
    finally:
        _showing.pop()


def will_show():
    """Whether the next `ask` opens a window: something to show, a display, a terminal, and OpenCV's thread."""
    display = sys.platform != "linux" or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    try:
        terminal = sys.stdin.isatty()
    except (AttributeError, ValueError):
        terminal = False
    return bool(_showing and display and terminal and threading.current_thread() is threading.main_thread())


def with_question(image, prompt, typed):
    """The picture with the question and what's typed so far under it."""
    from .hand_view import text_bar
    rows = [(line.translate(HERSHEY), (255, 255, 255)) for line in prompt.strip().split("\n")] + [(f"> {typed}_", (0, 255, 255))]
    bar = text_bar(image.shape[1], rows, "Type here or in the terminal, then Enter")
    return np.vstack([image, bar])


def ask(prompt=""):
    """input(), answered in the window or the terminal while a view is `showing`."""
    if not will_show():
        return input(prompt)
    view, window, on_click, keep, esc = _showing[-1]
    try:
        image = view()
    except RuntimeError as exc:         # the camera gave no frames: the question still has to be asked
        print(f"  (No picture for the window: {exc})")
        return input(prompt)
    print(prompt, end="", flush=True)
    try:
        cv2.imshow(window, with_question(image, prompt, ""))
        if on_click is not None:
            cv2.setMouseCallback(window, lambda event, x, y, *_: on_click(x, y)
                                 if event == cv2.EVENT_LBUTTONDOWN and y < image.shape[0] else None)
        with keys() as wait_key:
            typed = _read_line(view, window, prompt, image, wait_key, esc)
    finally:
        print(flush=True)
        if keep:
            cv2.imshow(window, image)
            cv2.setMouseCallback(window, lambda *_: None)
        else:
            cv2.destroyWindow(window)
        cv2.waitKey(1)
    return typed


def _read_line(view, window, prompt, image, wait_key, esc=None):
    """The line typed, echoed in the terminal and the window. Ctrl-D on an empty line raises EOFError, as input() does."""
    typed = ""
    while True:
        try:
            image = view() if view else image
        except RuntimeError as exc:     # each try can block for 10 s with nothing typed showing: the last picture stays instead
            view = None
            print(f"\n  (The window's picture has stopped: {exc}. Your answer still counts.)\n> {typed}", end="", flush=True)
        cv2.imshow(window, with_question(image, prompt, typed))
        key = wait_key()
        while key != NO_KEY:            # all that's waiting, so a pasted line doesn't take a frame a letter
            if key == ENTER:
                return typed
            if key == ESC and esc is not None:
                return esc
            if key == 4 and not typed:
                raise EOFError
            if key in ERASE:
                if typed:
                    typed = typed[:-1]
                    print("\b \b", end="", flush=True)
            elif 32 <= key < 127:
                typed += chr(key)
                print(chr(key), end="", flush=True)
            key = wait_key()
