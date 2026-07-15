"""Test stand-in for the Nebius CLI: logs every invocation and succeeds.
On `... endpoint start ...` it launches fake_endpoint_server.py so the
'endpoint' becomes reachable, like a real start would."""
import subprocess
import sys
from pathlib import Path

with Path(__file__).with_name("fake_cli_calls.log").open("a") as f:
    f.write(" ".join(sys.argv[1:]) + "\n")

if "start" in sys.argv:
    subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name("fake_endpoint_server.py"))],
        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
    )
