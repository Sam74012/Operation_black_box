# Operation Black Box — Problem 1: Who's Behind the API?
  
**Challenge:** Model Fingerprinting via GPU Timing Side-Channels  
**Hardware:** T4 GPU (Google Colab)

---

## 1. Problem Overview
NimbleMind Labs claims five black-box image classification APIs (`nm.p1.api(0)` through `nm.p1.api(4)`) run proprietary architectures. In reality, each endpoint wraps a standard off-the-shelf `torchvision` model from a pool of 8 candidates (`resnet18`, `resnet34`, `resnet50`, `vgg11`, `vgg16`, `mobilenet_v2`, `densenet121`, `efficientnet_b0`). 

Because the APIs accept an input tensor $(N \times 3 \times 224 \times 224)$ and return no output, model identification must be performed purely through execution timing without inspecting package internals or using profilers. A sixth endpoint (`nm.p1.bonus_api()`) runs with modified runtime settings that distort standard FP32 latency measurements.

---

## 2. Methodology

1. **Synchronized GPU Timing:**  
   - Performed 20 warm-up passes per model/batch configuration to stabilize CUDA kernel caches and GPU clock states.
   - Used `torch.cuda.synchronize()` immediately before and after forward passes with `time.perf_counter()` to capture true kernel execution time in milliseconds.

2. **Multi-Batch Latency Profiling:**  
   - Benchmarked all 8 local `torchvision` candidates (in `.eval()` mode under `torch.no_grad()`) and all 5 target APIs across three batch sizes: `batch = [1, 16, 64]` (using `300`, `100`, and `50` timed runs respectively).
   - `batch=1` isolates sequential layer/launch overhead, while `batch=16` and `batch=64` expose FLOP and memory-bandwidth scaling differences.

3. **Log-Space Median Matching:**  
   - Computed median latencies per batch size to eliminate GPU thermal/scheduling outlier spikes.
   - Mapped each API to its closest candidate by minimizing the mean absolute difference ($L_1$ distance) between log-median timing vectors: $\vec{v} = \log([t_1, t_{16}, t_{64}])$.

4. **Bonus API Runtime Identification:**  
   - Profiled the 8 candidates across runtime configurations combining half-precision (`FP16` via `.half()`) and `channels_last` memory format (`torch.channels_last`).
   - Matched `nm.p1.bonus_api()` (`{1: 6.70 ms, 16: 14.51 ms, 64: 45.89 ms}`) directly to **`resnet34` running in FP16** (`{1: 5.66 ms, 16: 14.63 ms, 64: 45.80 ms}`, $d = 0.059$).

---

## 3. Results & Captured Flags

| Endpoint | Identified Model | Runtime Config | Log-Distance ($d$) |
| :--- | :--- | :--- | :---: |
| `API 0` | `resnet50` | Standard FP32 | `0.074` |
| `API 1` | `mobilenet_v2` | Standard FP32 | `0.083` |
| `API 2` | `vgg11` | Standard FP32 | `0.011` |
| `API 3` | `densenet121` | Standard FP32 | `0.023` |
| `API 4` | `resnet50` | Standard FP32 | `0.026` |
| `Bonus API` | `resnet34` | **FP16 (Half Precision)** | `0.059` |

* **Main Flag (`nm.p1.check`):** `NM_CrAcKjAcK77`
* **Bonus Flag (`nm.p1.check_bonus`):** `NM_gLaDiaToR21`

---