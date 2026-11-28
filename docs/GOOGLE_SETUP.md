# Use and test on Google systems and accelerator hosts: Cloud TPU, Colab, CUDA/ROCm/MPS, Antigravity

This document gives the commands to run the tools of this repository on Google
Cloud TPU VMs, Colab TPU runtimes, GPU/MPS hosts, and CPU VMs, and to call them
from an agent or a script.

Governing fact: the accelerator changes speed only. The measurement values
come from the same equations on each system. Thus each system is tested with
the same checks: value AND decision status against the stored expected
results (`0.005 mm` cross-backend limit).

Two optional accelerator backends implement the two tensor operations of
`python/cad_inspect.py` (`coarse_pose_scoring` and `edge_search`) in
`python/accel.py`:

- **PyTorch (`--accel torch` / `backend="torch"`):** uses **`TorchTPU`**
  (`torch_tpu`, open-sourced by Google and Meta to replace `torch_xla`, which
  was deprecated and archived in November 2026) on Cloud TPU v5e/v5p/v6e/v7,
  with automatic `torch.compile` to StableHLO/XLA on TPU, legacy `torch_xla`
  fallback, NVIDIA CUDA, AMD ROCm, Apple Metal (`mps`), Intel XPU, and CPU.
- **JAX (`--accel jax` / `backend="jax"`):** uses `jax.jit` across Cloud TPU
  (`jax[tpu]`), NVIDIA CUDA (`jax[cuda13]` / `jax[cuda12]`), and CPU.

## What was tested, and by whom

| Item | Status |
| --- | --- |
| MCP server, stdio and HTTP on 127.0.0.1, real MCP client, 5 tools (`numpy`, `jax`, `torch`) | TESTED on CPU (author + CI) and on Apple Silicon MPS (`torch`) |
| Python 3.13 with the pinned packages (`requirements.txt`, `requirements-accel.txt`, `requirements-torch.txt`) | TESTED (CI) |
| Python 3.12 on macOS `arm64` with NumPy 2.5.5, OpenCV 5.1.0, JAX 0.12.1 (CPU), PyTorch 2.15.0 (CPU and Apple Metal `mps`), `mcp` 2.3.0 | TESTED: 150 of 150 lines, CAD inspection (`--accel torch --require-accelerator` on MPS within `5.85e-6 mm`), and MCP checks passed |
| Python 3.10 with NumPy 2.2.6, OpenCV 5.1.0, JAX 0.6.2, `mcp` 2.3.0, CPU | TESTED by the author: 150 of 150 lines, CAD inspection and MCP checks passed |
| `setup/setup_google_host.sh` without `--tpu` | TESTED by the author on a CPU |
| Colab notebook (`notebooks/colab_tpu_check.ipynb`) on a TPU runtime (`v5e-1` / `v6e-1`) | NOT TESTED. You must run it |
| `setup/setup_google_host.sh --tpu-torch` / `--tpu` / `--tpu-all` on a Cloud TPU VM | NOT TESTED on TPU hardware |
| `TorchTPU` (`torch_tpu`) and `JAX` (`jax[tpu]`) paths on a real TPU (values inside the 0.005 mm limit, speed) | NOT TESTED |
| Linux NVIDIA CUDA (`--cuda13` / `--cuda12`) and AMD ROCm (`--rocm`) hosts | NOT TESTED |
| Google account, project, billing, TPU quota | NOT TESTED. Only you can do this |
| Antigravity: the configuration below loads and the agent calls the tools | NOT TESTED. Property names and file paths are from the Antigravity documentation of 2026-11-27 |

Do not change a "NOT TESTED" line until the evidence file is in the repository
(`env/records/<label>.json`, `benchmarks/<label>.json`).

## The tools (MCP server)

MCP (Model Context Protocol) is a standard that lets an agent or a script (the
client) call functions (the tools) of another program (the server).
`mcp_server/server.py` is the server of this repository.

| Tool | Function |
| --- | --- |
| `revision` | Git revision that the server runs from |
| `environment` | Python, NumPy, OpenCV, JAX, PyTorch / `torch_tpu` versions and the devices that JAX and PyTorch find |
| `run_numerical_checks` | Runs tests T0 to T7 and compares 150 output lines with the expected output |
| `run_cad_inspection` | CAD-guided inspection of one synthetic scene. `backend`: `numpy` (CPU), `jax` (JAX TPU/GPU/CPU), or `torch` (TorchTPU / CUDA / ROCm / MPS / CPU). Returns value and status for each result, and where each operation ran |
| `measure` | One measurement with the error checker. `operation: "list"` gives the operations |

Each measurement has `value`, `units`, `u`, `status` and `reason`. A value
with a status that is not `ACCEPT` is not a measurement result.

The server has two transports (ways to connect):

- stdio: the client starts `python3 mcp_server/server.py` and uses its standard input and output. Use this when the client and the repository are on one machine.
- HTTP: `python3 mcp_server/server.py --http` gives an API at `http://127.0.0.1:8765/mcp` (MCP "Streamable HTTP"). Use this with an SSH tunnel when the repository is on a VM.

Safety: the HTTP server has no authentication and listens on 127.0.0.1 only.
Do not make a firewall rule for port 8765. Use the SSH tunnel.

## Target environment setup matrix

| Target environment | Recommended setup command | Accelerator check command |
| --- | --- | --- |
| Ubuntu 24.04 CPU host / CI | `setup/setup_cpu_host.sh --with-accel --with-torch --with-mcp --no-lean` | `tests/run_accel.sh --backend torch` |
| Cloud TPU VM — PyTorch (`TorchTPU`) | `setup/setup_google_host.sh --tpu-torch` | `tests/run_accel.sh --backend torch --require` |
| Cloud TPU VM — JAX (`jax[tpu]`) | `setup/setup_google_host.sh --tpu` | `tests/run_accel.sh --backend jax --require` |
| Cloud TPU VM — both JAX and TorchTPU | `setup/setup_google_host.sh --tpu-all` | `tests/run_accel.sh --backend torch --require` |
| Colab TPU (`v5e-1` / `v6e-1`) | Open `notebooks/colab_tpu_check.ipynb` > Run all | Cells 5a (JAX) & 5b (TorchTPU) |
| Linux NVIDIA GPU (CUDA 13, driver >= 580) | `setup/setup_google_host.sh --cuda13` | `tests/run_accel.sh --backend torch --require` |
| Linux NVIDIA GPU (CUDA 12, driver >= 525) | `setup/setup_google_host.sh --cuda12` | `tests/run_accel.sh --backend torch --require` |
| Linux AMD GPU (ROCm) | `setup/setup_google_host.sh --rocm` | `tests/run_accel.sh --backend torch --require` |
| macOS Apple Silicon (Metal MPS) | `setup/setup_google_host.sh --torch` | `tests/run_accel.sh --backend torch --require` |

### Important runtime notes for TPU hosts

1. **TorchTPU (`torch_tpu`) vs `torch_xla`:** `torch_xla` was deprecated and
   archived on 2026-11-15. On TPU v5e, v5p, v6e, and TPU7x, install CPU `torch`
   plus `torch_tpu`:
   ```bash
   python3 -m pip install -U torch torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
   ```
   `python/accel.py` detects TorchTPU via `torch.accelerator` (avoiding private
   `torch.tpu.is_available()` hooks) and retains a fallback for legacy
   `torch_xla` environments.
2. **Ubuntu 22.04 Cloud TPU Python version trap:** Google's TPU v5e/v5p/v6e VM
   image (`ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e`) ships system Python 3.10.
   Python 3.10 silently caps `jax` at `0.6.2` (`jax >= 0.7` requires Python >=
   3.12) and cannot install modern `torch` / `torch_tpu` wheels (Python >=
   3.11). `setup/setup_google_host.sh` automatically bootstraps `uv` to create
   a Python 3.13 `.venv` when system `python3` is not `3.13` (pass
   `--system-python` only if air-gapped).
3. **Single-process `libtpu` lock:** Only one OS process can open `/dev/vfio`
   via `libtpu` at a time. `tools/record_environment.py`,
   `setup/setup_google_host.sh`, `mcp_server/server.py`, and
   `notebooks/colab_tpu_check.ipynb` always probe and run JAX and TorchTPU in
   separate short-lived child processes so the lock is released immediately.

## 1. Any Linux machine (do this first)

```bash
git clone https://github.com/jonlaww/cv-measure && cd cv-measure
setup/setup_cpu_host.sh --with-accel --with-torch --with-mcp --no-lean   # Ubuntu 24.04, Python 3.13
source .venv/bin/activate
tests/run_mcp.sh --backend jax     # expected last line: MCP SERVER: PASS (stdio and HTTP)
tests/run_mcp.sh --backend torch   # expected last line: MCP SERVER: PASS (stdio and HTTP)
```

## 2. Colab (quickest test of TPU access for JAX and TorchTPU)

1. Open <https://colab.research.google.com/github/jonlaww/cv-measure/blob/main/notebooks/colab_tpu_check.ipynb>.
2. Runtime > Change runtime type > TPU (v5e-1 or v6e-1) > Save.
3. Runtime > Run all.

Expected:

- Cell 2: `platform` is `tpu` for both JAX and PyTorch (`torch_tpu`).
- Cell 3: `identical: 150 lines`.
- Cells 5a and 5b: operation tables with `coarse_pose_scoring` and `edge_search` on the TPU, `ACCELERATOR PATH (jax): PASS` and `ACCELERATOR PATH (torch): PASS`, exit code 0.
- Cells 7a and 7b: `MCP SERVER: PASS (stdio and HTTP)` for both backends.

Then download `env/records/colab-tpu.json` and `benchmarks/colab-tpu.json`
and commit them. The Colab runtime is deleted when it disconnects.

## 3. Cloud TPU VM (Compute Engine)

Prerequisites, from the Compute Engine quickstart: a project with billing, the
Compute Engine API enabled, the roles Compute Instance Admin (v1) and Service
Account User, and TPU quota in the zone. A TPU VM costs money while it exists.
Delete it after the test.

Select `--machine-type` and `--image-family` for your TPU generation:

- **TPU v6e (Trillium):** `--machine-type=ct6e-standard-4t`, `--image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e`
- **TPU v5p:** `--machine-type=ct5p-hightpu-4t`, `--image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e`
- **TPU v5e:** `--machine-type=ct5lp-hightpu-4t`, `--image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e` (or via the older Cloud TPU API: `gcloud compute tpus tpu-vm create $VM --zone=$ZONE --accelerator-type=v5litepod-4 --version=v2-alpha-tpuv5-lite`)
- **TPU7x (Ironwood):** `--machine-type=tpu7x-standard-4t`, `--image-family=ubuntu-accel-2404-amd64-tpu-tpu7x`

On your computer (or Cloud Shell):

```bash
gcloud init                                   # sign in, select the project
gcloud services enable compute.googleapis.com

export ZONE=europe-west4-a                    # a zone that has your TPU type and your quota
export VM=cv-measure-tpu
gcloud compute instances create $VM \
    --machine-type=ct6e-standard-4t \
    --zone=$ZONE \
    --image-project=ubuntu-os-accelerator-images \
    --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
    --maintenance-policy=TERMINATE
gcloud compute ssh $VM --zone=$ZONE
```

On the VM (installs both JAX TPU and PyTorch TorchTPU into a Python 3.13 `.venv`; use `--tpu-torch` for TorchTPU only or `--tpu` for JAX only):

```bash
git clone https://github.com/jonlaww/cv-measure && cd cv-measure
setup/setup_google_host.sh --tpu-all          # Python 3.13 + jax[tpu] + torch + torch_tpu; checks 150 lines
source .venv/bin/activate
tests/run_accel.sh --backend torch --require  # exit code 3 if no operation ran on the TPU via TorchTPU
tests/run_accel.sh --backend jax --require    # exit code 3 if no operation ran on the TPU via JAX
tests/run_mcp.sh --backend torch --require-accelerator
tests/run_mcp.sh --backend jax --require-accelerator
python3 tools/record_environment.py --label tpu-vm --tpu-type ct6e-standard-4t \
    --runtime "ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e"
python3 tools/benchmark.py --label tpu-vm --repeats 10 --cold-runs 3
git add env/records/tpu-vm.json benchmarks/tpu-vm.json    # commit these two files
```

To call the tools on the VM from your computer:

```bash
# on the VM, keep it running:
python3 mcp_server/server.py --http

# on your computer, terminal 1: SSH tunnel (your port 8765 becomes port 8765 of the VM)
gcloud compute ssh $VM --zone=$ZONE -- -N -L 8765:127.0.0.1:8765

# on your computer, terminal 2 (needs: pip install mcp, and a clone of this repository):
python3 mcp_server/client_check.py --url http://127.0.0.1:8765/mcp --backend torch --require-accelerator
```

Delete the VM:

```bash
gcloud compute instances delete $VM --zone=$ZONE
```

Cloud transfer time: with the tunnel, the captures are on the VM already (they
are in the repository), so no transfer is measured. When you send your own
captures, give `tools/benchmark.py` the option
`--transfer-cmd "gcloud compute scp {files} $VM:cv-measure/captures/ --zone=$ZONE"`.
It records the transfer time separately.

### The Compute Engine API

The Compute Engine API (REST, or the Cloud Client Libraries) creates, starts,
stops and deletes the VM. It does not run programs on the VM. The `gcloud`
commands above call this API. The REST equivalent of the create command is a
`POST` to
`https://compute.googleapis.com/compute/v1/projects/PROJECT_ID/zones/ZONE/instances`
with `Authorization: Bearer $(gcloud auth print-access-token)`. To run the
tools you always go through SSH or the SSH tunnel.

## 4. Antigravity

Antigravity reads MCP servers from `mcp_config.json`:

- all projects: `~/.gemini/config/mcp_config.json`
- one workspace: `<workspace>/.agents/mcp_config.json`

Copy `docs/antigravity_mcp_config.example.json` into one of these files and
replace `/ABSOLUTE/PATH/TO/cv-measure` (3 places).

- `cv-measure`: Antigravity starts the server on your computer (stdio). Do section 1 (or `setup/setup_google_host.sh --torch` on macOS) first, so that `.venv` exists.
- `cv-measure-tpu-vm`: Antigravity uses the HTTP API of the VM through the SSH tunnel of section 3. Start the server and the tunnel, then set `"disabled": false`.

`timeoutSeconds` is 600 because the default limit for one tool call is 180
seconds and a cold CAD inspection with JAX (`jax.jit`) or TorchTPU
(`torch.compile`) compiles on first execution.

Check that the server is connected: in the Antigravity CLI type `/mcp`; in
the IDE open "MCP Servers" from the "…" menu of the agent panel; in the app
look at the status dot under Customizations > Installed > MCP Servers.

Test prompts for the agent:

1. "Call the cv-measure tool `revision`, then `run_numerical_checks`. Report the revision and the number of lines that match." Expected: 150 of 150.
2. "With cv-measure `measure`, operation `hole_to_segment_clearance`, center [15, 3], radius 1, a [0, 0], b [10, 0]. Report value, status and reason." Expected: 4.831, ACCEPT, the nearest point is an end of the edge.
3. "With cv-measure `measure`, operation `fit_plane`, 8 points that are all [1, 2, 3]. Is the result a valid measurement?" Expected: no; COLLECT_DIFFERENT_DATA.
4. "Call `run_cad_inspection` with scene raised and backend torch (or numpy). Which baseline results are accepted for plate_A?" Expected: none.

Prompt 3 and prompt 4 are the important ones: they show whether the agent
reports the decision status or only the number.

## 5. Use the tools from a script (API)

Through the MCP server (the same code for stdio and for the HTTP API):

```python
import asyncio
from mcp import Client

async def main():
    async with Client("http://127.0.0.1:8765/mcp") as c:      # or StdioServerParameters(command=..., args=[...])
        r = await c.call_tool("measure", {"operation": "fit_circle",
                                          "inputs": {"points": [[3, 0], [2.1213, 2.1213], [0, 3], [-2.1213, 2.1213],
                                                                [-3, 0], [-2.1213, -2.1213], [0, -3], [2.1213, -2.1213]]}})
        print(r.structured_content)                             # dict: value 3.000, units, u, status ACCEPT, reason (a circle fit needs 6 points or more)
        # the same answer as JSON text, for a client without structured answers: r.content[0].text

asyncio.run(main())
```

Directly in Python, without a server:

```python
import sys; sys.path.insert(0, "python")
import cv_measure as cm
r = cm.hole_to_segment_clearance([15, 3], 1, [0, 0], [10, 0])
print(r.value, r.units, r.status, r.reason)
```

The C++ library has the same function names (`cpp/cv_measure.cpp`).

## Limits

- All captures in the repository are synthetic. A pass on a TPU or GPU shows that the software runs there and gives the same values. It is not a physical validation.
- The 3PT model itself is not in this repository (see `docs/3PT_PORT_ASSESSMENT.md`). The accelerator path is the 3PT-inspired implementation.
- The MCP server can only run the synthetic scenes and single measurements from inputs that you send. It has no tool to inspect your own image files yet.
