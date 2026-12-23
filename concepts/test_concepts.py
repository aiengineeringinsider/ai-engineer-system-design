"""Each sample checks its own result with assert. This file runs all of them."""
import importlib
import pathlib
import pytest

NAMES = sorted(p.stem for p in pathlib.Path(__file__).parent.glob("c[0-9][0-9]_*.py"))


@pytest.mark.parametrize("name", NAMES)
def test_sample(name):
    importlib.import_module(name).main()
