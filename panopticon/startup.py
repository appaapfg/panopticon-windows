"""Log capture and loading window.

This module must be imported before the heavy libraries (torch, transformers,
ultralytics), so it only depends on the standard library and PySide6.
"""

import io
import os
import re
import sys
import threading
from collections import deque

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication, QSplashScreen

_ANSI_CODES = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class LogBuffer:
    """Thread-safe store of the most recent console lines."""

    def __init__(self, max_lines=3000):
        self._lines = deque(maxlen=max_lines)
        self._current = ""
        self._lock = threading.Lock()
        self.revision = 0

    @staticmethod
    def _visible(line):
        return line.rstrip("\r").rsplit("\r", 1)[-1]

    def write(self, text):
        with self._lock:
            for index, part in enumerate(_ANSI_CODES.sub("", text).split("\n")):
                if index:
                    self._lines.append(self._visible(self._current))
                    self._current = ""
                self._current += part
                if "\r" in self._current.rstrip("\r"):
                    ending = "\r" if self._current.endswith("\r") else ""
                    self._current = self._visible(self._current) + ending
            self.revision += 1

    def text(self):
        with self._lock:
            lines = list(self._lines)
            if self._current:
                lines.append(self._visible(self._current))
        return "\n".join(lines)


LOG = LogBuffer()
_lock = threading.RLock()
_console = None


def set_console_stream(stream):
    """Copy all further output to stream, after writing the history to it."""
    global _console
    with _lock:
        if stream is not None:
            history = LOG.text()
            if history:
                stream.write(history + "\n")
            stream.flush()
        _console = stream


class _LogStream(io.TextIOBase):
    """Replacement for stdout/stderr that records everything written to it."""

    encoding = "utf-8"

    def __init__(self, original):
        super().__init__()
        self._original = original

    def writable(self):
        return True

    def write(self, text):
        with _lock:
            LOG.write(text)
            for target in (self._original, _console):
                if target is not None:
                    try:
                        target.write(text)
                    except (OSError, ValueError):
                        pass
        return len(text)

    def flush(self):
        with _lock:
            for target in (self._original, _console):
                if target is not None:
                    try:
                        target.flush()
                    except (OSError, ValueError):
                        pass


def install_log_capture():
    """Record stdout and stderr, also to PANOPTICON_LOG_FILE if it is set."""
    log_path = os.environ.get("PANOPTICON_LOG_FILE")
    log_file = open(log_path, "a", encoding="utf-8", buffering=1) if log_path else None
    sys.stdout = _LogStream(log_file or sys.stdout)
    sys.stderr = _LogStream(log_file or sys.stderr)


def _find_resource(relative_path):
    roots = [
        getattr(sys, "_MEIPASS", None),
        os.getcwd(),
        os.path.dirname(sys.executable),
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ]
    for root in roots:
        if root and os.path.isfile(os.path.join(root, relative_path)):
            return os.path.join(root, relative_path)
    return relative_path


class _LoadingScreen(QSplashScreen):
    def mousePressEvent(self, event):
        event.accept()


def show_loading_screen():
    """Create the application and show the loading window.

    Returns:
        tuple: The QApplication and the loading window.
    """
    app = QApplication.instance() or QApplication(sys.argv)
    pixmap = QPixmap(_find_resource("images/splash.png"))
    has_image = not pixmap.isNull()
    if not has_image:
        pixmap = QPixmap(420, 240)
        pixmap.fill(QColor("white"))
    screen = _LoadingScreen(pixmap)
    if not has_image:
        screen.showMessage("Loading…", Qt.AlignCenter, QColor("black"))
    screen.show()
    app.processEvents()

    try:
        import pyi_splash  # provided by PyInstaller when built with --splash

        pyi_splash.close()
    except ImportError:
        pass
    return app, screen
