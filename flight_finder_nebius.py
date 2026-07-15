"""Flight Finder Agent — Nebius VM edition (self-hosted LLM, no API key).

The LLM runs on YOUR OWN machine rented in Nebius Console (their compute
cloud — not the AI Studio token service), served by Ollama. No LLM API key
exists anywhere: access is controlled by SSH / firewall rules instead.

One-time server setup — SSH into the VM and run:
    bash nebius_vm_setup.sh                # llama3.2:3b, private (tunnel mode)
    bash nebius_vm_setup.sh qwen2.5:7b --expose   # bigger model, open port

Then pick ONE connection mode in your local .env:
  A) SSH tunnel (recommended — the model stays private to you):
         NEBIUS_VM_SSH=ubuntu@<vm-public-ip>
     This script opens the tunnel automatically and closes it on exit.
  B) Direct (only if you ran --expose and firewalled port 11434 to your IP):
         NEBIUS_LLM_URL=http://<vm-public-ip>:11434

All flight-search logic (city/IATA resolution, Travelpayouts pricing, the
agent loop) is reused from flight_finder_local.py — this file only redirects
the LLM traffic from localhost to the Nebius VM.
"""

import atexit
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

# Emoji-safe stdout on consoles whose default encoding isn't UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from dotenv import load_dotenv

load_dotenv()

NEBIUS_VM_SSH = os.environ.get("NEBIUS_VM_SSH", "").strip()
NEBIUS_LLM_URL = os.environ.get("NEBIUS_LLM_URL", "").strip()
# Local end of the SSH tunnel. 11435 by default so it never collides with a
# local Ollama that may already own 11434.
TUNNEL_PORT = int(os.environ.get("NEBIUS_TUNNEL_PORT", "11435"))
MODEL = (os.environ.get("NEBIUS_LLM_MODEL")
         or os.environ.get("OLLAMA_MODEL", "llama3.2:3b"))


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def open_ssh_tunnel() -> None:
    """Starts `ssh -N -L` to the VM and waits until the tunnel is usable.

    stdin/stderr stay attached to the terminal so host-key confirmations and
    key passphrases still work. The tunnel is closed automatically on exit.
    """
    print(f"🔐 Opening SSH tunnel to {NEBIUS_VM_SSH} "
          f"(localhost:{TUNNEL_PORT} -> VM:11434)...")
    proc = subprocess.Popen(
        ["ssh", "-N",
         "-o", "ExitOnForwardFailure=yes",
         "-o", "ServerAliveInterval=30",
         "-L", f"{TUNNEL_PORT}:localhost:11434",
         NEBIUS_VM_SSH],
    )
    atexit.register(proc.terminate)

    for _ in range(60):  # up to ~30s: first connect may prompt for a passphrase
        if proc.poll() is not None:
            print(f"❌ SSH exited with code {proc.returncode}. Check that "
                  f"NEBIUS_VM_SSH ('{NEBIUS_VM_SSH}') is reachable and your "
                  "key is authorized on the VM.")
            sys.exit(1)
        if _port_open(TUNNEL_PORT):
            print("🔐 Tunnel is up.\n")
            return
        time.sleep(0.5)

    proc.terminate()
    print("❌ Tunnel never came up — is Ollama running on the VM? "
          "(bash nebius_vm_setup.sh)")
    sys.exit(1)


def main() -> None:
    if NEBIUS_VM_SSH:
        open_ssh_tunnel()
        llm_url = f"http://localhost:{TUNNEL_PORT}"
    elif NEBIUS_LLM_URL:
        llm_url = NEBIUS_LLM_URL.rstrip("/")
    else:
        print("❌ No Nebius VM configured. Add ONE of these to your .env:")
        print("     NEBIUS_VM_SSH=ubuntu@<vm-public-ip>      (SSH tunnel, recommended)")
        print("     NEBIUS_LLM_URL=http://<vm-public-ip>:11434  (direct, needs --expose)")
        print("   Server side: SSH into the VM and run  bash nebius_vm_setup.sh")
        sys.exit(1)

    print(f"🌐 LLM server: {llm_url} (Nebius VM, model {MODEL}, no API key)")

    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from flight_finder import core as base

    # Point the shared agent logic at the VM instead of local Ollama.
    base.OLLAMA_HOST = llm_url
    base.OLLAMA_MODEL = MODEL
    base.main()


if __name__ == "__main__":
    main()
