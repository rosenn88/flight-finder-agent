"""Importing the package must have no side effects: no keys required, no
network, no stream redirection, no servers."""

import sys


def test_import_and_public_surface():
    import flight_finder

    assert callable(flight_finder.run)
    assert flight_finder.__version__
    for name in ("FlightRequest", "FlightResult", "Settings", "BadRequest"):
        assert hasattr(flight_finder, name)


def test_import_does_not_redirect_stdout():
    import flight_finder  # noqa: F401

    # The CLI redirects stdout->stderr for JSON purity; the library must not.
    assert sys.stdout is not sys.stderr
