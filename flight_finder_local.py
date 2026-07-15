"""Compatibility launcher — the code now lives in src/flight_finder/core.py.

Keeps `python flight_finder_local.py` working from a repo checkout even
without `pip install -e .`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from flight_finder.core import main

if __name__ == "__main__":
    main()
