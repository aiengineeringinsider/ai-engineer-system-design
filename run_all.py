"""Run each lab in sequence: python run_all.py"""
import importlib
import pathlib

for path in sorted(pathlib.Path(__file__).parent.glob("lab[0-9]*")):
    print(f"\n{'=' * 78}\n{path.name}\n{'=' * 78}")
    importlib.import_module(f"{path.name}.lab").main()
