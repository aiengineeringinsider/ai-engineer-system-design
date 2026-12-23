"""Run the 32 concept samples. Use `python run_all.py c10 c19` to run only some of them."""
import importlib
import pathlib
import sys

for path in sorted(pathlib.Path(__file__).parent.glob("c[0-9][0-9]_*.py")):
    if sys.argv[1:] and not path.stem.startswith(tuple(sys.argv[1:])):
        continue
    module = importlib.import_module(path.stem)
    print(f"\n{module.__doc__.strip()}")
    module.main()
