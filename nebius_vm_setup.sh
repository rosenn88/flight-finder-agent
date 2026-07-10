#!/usr/bin/env bash
# One-time LLM server setup for a Nebius Console VM.
#
# Run this ON the VM (Ubuntu/Debian image) after you SSH in:
#     bash nebius_vm_setup.sh [model] [--expose]
#
#   model     Ollama model to serve (default: llama3.2:3b).
#             On a bigger VM try qwen2.5:7b or llama3.1:8b.
#   --expose  Also listen on 0.0.0.0:11434 so clients can connect directly
#             without an SSH tunnel. Only use this if you restrict port
#             11434 to YOUR OWN IP in the VM's Nebius security group —
#             otherwise anyone on the internet can use your model.
#
# Default (no --expose): Ollama listens on localhost only, and clients
# connect through an SSH tunnel (flight_finder_nebius.py opens one
# automatically when NEBIUS_VM_SSH is set). No API key, nothing public.
set -euo pipefail

MODEL="llama3.2:3b"
EXPOSE=false
for arg in "$@"; do
  case "$arg" in
    --expose) EXPOSE=true ;;
    *) MODEL="$arg" ;;
  esac
done

echo "==> Installing Ollama (skipped if already installed)..."
if ! command -v ollama >/dev/null 2>&1; then
  curl -fsSL https://ollama.com/install.sh | sh
fi

if $EXPOSE; then
  echo "==> Exposing Ollama on 0.0.0.0:11434 (systemd override)..."
  sudo mkdir -p /etc/systemd/system/ollama.service.d
  sudo tee /etc/systemd/system/ollama.service.d/expose.conf >/dev/null <<'EOF'
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
EOF
  sudo systemctl daemon-reload
fi

echo "==> Starting the Ollama service..."
if command -v systemctl >/dev/null 2>&1; then
  sudo systemctl enable --now ollama
  $EXPOSE && sudo systemctl restart ollama
else
  # No systemd (e.g. container image): run it in the background instead.
  pgrep -x ollama >/dev/null || (nohup ollama serve >/tmp/ollama.log 2>&1 &)
fi

# Give the server a moment to come up before pulling.
for _ in $(seq 1 20); do
  curl -sf http://localhost:11434/api/tags >/dev/null && break
  sleep 1
done

echo "==> Pulling model '$MODEL' (a few GB on first run)..."
ollama pull "$MODEL"

echo
echo "✅ Done. The VM now serves '$MODEL' via Ollama."
if $EXPOSE; then
  echo "   Exposed on port 11434 — in the Nebius Console, restrict that port"
  echo "   to your own IP, then set in your local .env:"
  echo "       NEBIUS_LLM_URL=http://<this-vm-public-ip>:11434"
else
  echo "   Listening on localhost only (private). On your local machine set:"
  echo "       NEBIUS_VM_SSH=<ssh-user>@<this-vm-public-ip>"
  echo "   and flight_finder_nebius.py will open the SSH tunnel for you."
fi
