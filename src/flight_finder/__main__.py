"""`python -m flight_finder` — same as the `flight-finder` console script."""

import sys

from flight_finder.service import main

if __name__ == "__main__":
    sys.exit(main())
