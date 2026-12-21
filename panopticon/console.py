"""Show and hide the Windows console of a windowed build."""

import ctypes
import os
import sys
from ctypes import wintypes

from panopticon.startup import set_console_stream

_stream = None


def is_supported():
    return sys.platform == "win32"


def _kernel32():
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetConsoleWindow.restype = wintypes.HWND
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    return kernel32


def _disable_close_button(kernel32):
    """Closing the console would end the application, so remove its X button."""
    user32 = ctypes.WinDLL("user32")
    user32.GetSystemMenu.argtypes = [wintypes.HWND, wintypes.BOOL]
    user32.GetSystemMenu.restype = wintypes.HMENU
    user32.DeleteMenu.argtypes = [wintypes.HMENU, wintypes.UINT, wintypes.UINT]
    menu = user32.GetSystemMenu(kernel32.GetConsoleWindow(), False)
    if menu:
        user32.DeleteMenu(menu, 0xF060, 0)  # SC_CLOSE


def _disable_quick_edit(kernel32):
    """Stop a mouse selection in the console from pausing the application."""
    handle = kernel32.CreateFileW("CONIN$", 0xC0000000, 3, None, 3, 0, None)
    mode = wintypes.DWORD()
    if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        kernel32.SetConsoleMode(handle, (mode.value & ~0x0040) | 0x0080)
    kernel32.CloseHandle(handle)


def _point_native_output_at(path):
    """Redirect file descriptors 1 and 2, which compiled libraries write to."""
    try:
        descriptor = os.open(path, os.O_WRONLY)
        for target in (1, 2):
            if descriptor != target:
                os.dup2(descriptor, target)
        if descriptor > 2:
            os.close(descriptor)
    except OSError as e:
        print(f"Could not redirect native output: {e}")


def show_console(notice):
    """Open the console and fill it with the log so far.

    Returns:
        bool: False if no console could be opened.
    """
    global _stream
    if _stream is not None:
        return True
    kernel32 = _kernel32()
    if not kernel32.AllocConsole():
        return False
    kernel32.SetConsoleTitleW("Panopticon console")
    kernel32.SetConsoleCtrlHandler(None, True)  # ignore Ctrl+C
    _disable_close_button(kernel32)
    _disable_quick_edit(kernel32)
    _stream = open("CONOUT$", "w", encoding="utf-8", errors="replace", buffering=1)
    _stream.write(notice + "\n\n")
    set_console_stream(_stream)
    _point_native_output_at("CONOUT$")
    return True


def hide_console():
    global _stream
    if _stream is None:
        return
    set_console_stream(None)
    _point_native_output_at(os.devnull)
    _stream.close()
    _stream = None
    _kernel32().FreeConsole()
