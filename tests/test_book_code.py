import pathlib
import subprocess
import sys


def test_book_listings():
    folder = pathlib.Path(__file__).parent.parent / "book_code"
    run = subprocess.run([sys.executable, "-B", "check.py"], cwd=folder, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
