"""Shared fixtures.

Creating many Tk interpreters in one Windows process intermittently fails with
"Can't find a usable tk.tcl", which made GUI tests skip at random. One interpreter is
created per session, and each test gets its own Toplevel window.
"""

import tkinter as tk

import pytest


@pytest.fixture(scope="session")
def tk_session():
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tkinter window unavailable: {error}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def tk_root(tk_session):
    window = tk.Toplevel(tk_session)
    window.withdraw()
    yield window
    if window.winfo_exists():
        window.destroy()
