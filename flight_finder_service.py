"""Compatibility launcher — the code now lives in src/flight_finder/service.py.

Keeps `python flight_finder_service.py '{...}'` working from a repo checkout
even without `pip install -e .` (the canonical ways: the `flight-finder`
console script after installing, or `python -m flight_finder`).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from flight_finder.service import main

if __name__ == "__main__":
    sys.exit(main())
