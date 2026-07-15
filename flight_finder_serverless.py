"""Compatibility launcher — the code now lives in src/flight_finder/serverless.py.

Keeps `python flight_finder_serverless.py` working from a repo checkout even
without `pip install -e .` (the canonical ways: `flight-finder-chat` after
installing, or `python -m flight_finder.serverless`).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from flight_finder.serverless import main

if __name__ == "__main__":
    main()
