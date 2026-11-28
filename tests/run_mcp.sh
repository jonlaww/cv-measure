#!/usr/bin/env bash
# One command: a real MCP client connects to the server of this repository,
# lists the tools and calls each one. Two ways to connect are tested:
#   1. stdio: the client starts the server program
#   2. HTTP API on 127.0.0.1 (the way that an SSH tunnel to a VM uses)
#
#   tests/run_mcp.sh                         CPU (NumPy)
#   tests/run_mcp.sh --backend jax           CAD inspection with JAX on the device that JAX finds
#   tests/run_mcp.sh --backend torch         CAD inspection with PyTorch / TorchTPU on the device PyTorch finds
#   tests/run_mcp.sh --backend torch --require-accelerator   fail if no operation ran on a TPU, GPU or MPS
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
python3 -c "import mcp" 2>/dev/null || { echo "MCP SERVER: NOT RUN (python3 -m pip install -r requirements-mcp.txt)"; exit 4; }
echo "== 1. stdio =="
python3 mcp_server/client_check.py "$@" | tee results/mcp_stdio.txt
[ "${PIPESTATUS[0]}" = 0 ] || { echo "MCP SERVER: FAIL (stdio)"; exit 1; }
echo "== 2. HTTP API on 127.0.0.1 =="
if [ -n "${CV_MEASURE_MCP_PORT:-}" ]; then
  PORT="$CV_MEASURE_MCP_PORT"
else
  PORT="$(python3 - <<'PY'
import socket
with socket.socket() as s:
    try:
        s.bind(("127.0.0.1", 8765))
        print(8765)
    except OSError:
        s.bind(("127.0.0.1", 0))
        print(s.getsockname()[1])
PY
)"
fi
python3 mcp_server/server.py --http --port "$PORT" > results/mcp_http_server.log 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null || true' EXIT
READY=0
for _ in $(seq 1 50); do
  kill -0 "$SERVER" 2>/dev/null || { echo "MCP SERVER: FAIL (HTTP server exited early)"; cat results/mcp_http_server.log; exit 1; }
  if python3 -c "import socket; socket.create_connection(('127.0.0.1', $PORT), 0.2).close()" 2>/dev/null; then
    READY=1
    break
  fi
  sleep 0.2
done
[ "$READY" = 1 ] || { echo "MCP SERVER: FAIL (HTTP server did not listen on port $PORT)"; tail -20 results/mcp_http_server.log; exit 1; }
python3 mcp_server/client_check.py --url "http://127.0.0.1:$PORT/mcp" --quick | tee results/mcp_http.txt
[ "${PIPESTATUS[0]}" = 0 ] || { echo "MCP SERVER: FAIL (HTTP)"; tail -20 results/mcp_http_server.log; exit 1; }
echo "MCP SERVER: PASS (stdio and HTTP)"
