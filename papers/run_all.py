"""Run all 14 paper projects. Use `python run_all.py p05 p07` to run only some of them."""
import importlib
import pathlib
import sys
import time

wanted = sys.argv[1:]
for path in sorted(pathlib.Path(__file__).parent.glob("p[0-9][0-9]_*.py")):
    if wanted and not path.stem.startswith(tuple(wanted)):
        continue
    module = importlib.import_module(path.stem)
    print(f"\n{module.__doc__.strip()}")
    start = time.time()
    module.main()
    print(f"({time.time() - start:.0f} s)")
