# 3PT port: access check and execution plan

Checked on 2026-11-27. Result: **the original 3PT model is not available to
this project.** The repository continues with the OpenCV baseline and with a
classical implementation that is labelled **3PT-inspired**. No 3PT port was
started.

## 1. Access check

| Item | Result | Evidence |
| --- | --- | --- |
| Inference code | Not found | The project page links to the paper and a supplementary archive only. No repository link. |
| Pretrained weights | Not found | No download on the project page. The paper names no release. |
| License | None stated for code or weights | Without a license there is no permission to use the model, even if a copy of the weights appears. |
| Product access | Not public | Intrinsic presents the "Intrinsic Vision Model" as a product model. Its blog says that participants of its "AI for Industry Challenge" get access to it. |

Sources:
- Project page: https://www.intrinsic.ai/publications/3pt-cvpr2026
- Paper (CVF open access): https://openaccess.thecvf.com/content/CVPR2026/html/Kalra_3D-Object_Perception_Transformer_3PT_CVPR_2026_paper.html
- Intrinsic Vision Model: https://intrinsic.ai/intrinsic-vision-model
- Challenge announcement: https://www.intrinsic.ai/blog/posts/enabling-the-next-generation-developer-ecosystem-for-intelligent-robotics

Not checked: the contents of the supplementary archive on the project page
(this workspace could not download it), and private channels. To get access,
ask Intrinsic directly (developer community or "request a demo" on their
site). Repeat this check before a port is planned again.

## 2. Where the operations of a real 3PT would run

This table is a plan derived from the method section of the paper. It was not
executed, because the model is not available. "TPU" means a tensor program
(neural network forward pass or matrix product). "CPU host" means the machine
with OpenCV.

| Operation (paper section) | Kind | Runs on |
| --- | --- | --- |
| Object encoder: 12 prior renders and 5140 template renders of the CAD model through a ViT; the embeddings are cached (3.1) | Network forward pass | TPU, once for each CAD model |
| Rendering of those CAD views, and of each pose hypothesis in each view in each refinement iteration (3.1, 3.3) | Rasterisation | CPU host. A TPU has no rasteriser. A rasteriser written as a tensor program is possible, but it is new work. |
| Image encoder on 512 x 512 tiles, conditioned on the prior embeddings (3.1) | Network forward pass | TPU |
| Orientation: cosine similarity of hypothesis embeddings with the 5140 template embeddings (3.1) | One matrix product | TPU |
| Non-maximum suppression, epipolar matching, triangulation, kernel density estimate over rotations (3.1, 3.2) | Small geometry | CPU host |
| Refinement network: DINOv2 encoder on image crops and renders, cross-attention, DPT decoder; gives features, masks, scores (3.3) | Network forward pass | TPU |
| Reciprocal matching of features on the rendered edges (3.3) | Nearest neighbour in feature space | TPU |
| Multi-view PnP pose update (3.3) | Small non-linear least squares | CPU host |
| Hypothesis selection: keep the better half (3.3) | Sort | CPU host |

Consequence: each refinement iteration is render on the CPU, send to the TPU,
forward pass, send back, solve on the CPU. The paper uses 3 iterations and up
to 8 hypotheses. If the TPU is in the cloud, these round trips are part of the
latency. Measure them before any other optimisation.

## 3. What runs on the accelerator in this repository

The 3PT-inspired mode (`python/cad_inspect.py`) has two tensor operations.
With `--accel jax` or `--accel torch` they run through JAX or PyTorch
(`TorchTPU` / CUDA / ROCm / MPS / CPU) on the device that the backend finds:

| Operation | Runs on |
| --- | --- |
| `coarse_pose_scoring`: all rotation hypotheses, chamfer distance | JAX or PyTorch device (TPU, GPU, MPS or CPU) |
| `edge_search`: grey profiles along all edge normals, gradient peak | JAX or PyTorch device (TPU, GPU, MPS or CPU) |
| `cad_edge_projection` (the "render" step: CAD edge samples to pixels) | CPU host |
| `pose_solve_gauss_newton` (6 x 6 system) | CPU host |
| Image decoding, blob detection, Canny, distance transform, triangulation, plane refinement, fits | CPU host |

One command confirms where each operation ran on your host:

    tests/run_accel.sh --backend jax              # JAX report
    tests/run_accel.sh --backend torch            # PyTorch / TorchTPU report
    tests/run_accel.sh --backend torch --require  # exit code 3 unless an operation ran on a TPU, GPU or MPS

In the development sandbox and in CI, neither JAX nor PyTorch finds an
accelerator, so both tensor operations run on the CPU and the report says so.
Execution on a real TPU has not been tested yet: this project has had no TPU
session yet.

Known risks on a TPU, not yet measured:
- The code uses fixed array shapes (`PAD = 256`), explicit float32 coordinate
  combinations (avoiding bfloat16/TF32 matrix-unit truncation), and automatic
  compilation (`jax.jit` / `torch.compile`), which a TPU needs.
- Both operations are index (gather) operations with little arithmetic. That
  is not the workload a TPU is built for.
- One inspection makes about 800 small `edge_search` calls. Each call has a
  fixed dispatch cost. To gain from an accelerator, the calls must first be
  merged into a few large ones.

## 4. Is an accelerator worth it for the 3PT-inspired mode? No, on current numbers

Order-of-magnitude estimate from the measurements in `benchmarks/dev-sandbox.json`:

- The complete C++ inspection on 2 CPU cores takes about 0.4 s for 4 views.
- The 4 captures are 2.9 MB. At 100 Mbit/s the upload alone is about 0.23 s,
  before any computation and without the return trip.

A remote accelerator cannot make this pipeline faster than the local C++
program. The accelerator path exists so that a learned model can be added
later, and so that the placement of operations can be verified. It is not a
speed-up today.

## 5. Training from scratch

This is a separate project decision and was not attempted. For scale, the
paper reports about 900,000 synthetic training images, more than 100,000
mesh files, about 1 billion image-render pairs for the detector, and a
detector trained on 76.8 million images with 110,000 object models.
