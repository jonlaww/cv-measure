#!/usr/bin/env bash
# One command: a real MCP client connects to the server of this repository,
# lists the tools and calls each one. Two ways to connect are tested:
#   1. stdio: the client starts the server program
#   2. HTTP API on 127.0.0.1 (the way that an SSH tunnel to a VM uses)
#
#   tests/run_mcp.sh                         CPU
#   tests/run_mcp.sh --backend jax           CAD inspection with JAX on the device that JAX finds
#   tests/run_mcp.sh --backend jax --require-accelerator     fail if no operation ran on a TPU or GPU
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
python3 -c "import mcp" 2>/dev/null || { echo "MCP SERVER: NOT RUN (python3 -m pip install -r requirements-mcp.txt)"; exit 4; }
echo "== 1. stdio =="
python3 mcp_server/client_check.py "$@" | tee results/mcp_stdio.txt
[ "${PIPESTATUS[0]}" = 0 ] || { echo "MCP SERVER: FAIL (stdio)"; exit 1; }
echo "== 2. HTTP API on 127.0.0.1 =="
PORT="${CV_MEASURE_MCP_PORT:-8765}"
python3 mcp_server/server.py --http --port "$PORT" > results/mcp_http_server.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
for _ in $(seq 1 50); do
  python3 -c "import socket; socket.create_connection(('127.0.0.1', $PORT), 0.2)" 2>/dev/null && break
  sleep 0.2
done
python3 mcp_server/client_check.py --url "http://127.0.0.1:$PORT/mcp" --quick | tee results/mcp_http.txt
[ "${PIPESTATUS[0]}" = 0 ] || { echo "MCP SERVER: FAIL (HTTP)"; tail -20 results/mcp_http_server.log; exit 1; }
echo "MCP SERVER: PASS (stdio and HTTP)"
