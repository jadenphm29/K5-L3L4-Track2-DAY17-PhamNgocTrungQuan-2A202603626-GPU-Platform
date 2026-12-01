# Tối ưu hóa Pipeline Một GPU · S1 (`lab/s1/pipeline.py`)

Môi trường đo: `NVIDIA GeForce RTX 3050 Laptop GPU` (4096 MiB VRAM, `sm_86`, Driver `591.86`, CUDA `12.6`, PyTorch `2.14.1+cu126`, Windows 10/11, 16 logical CPUs).  
Seed học viên: `2A202603626` (`submission/student.txt`).

---

## 1. Profile Baseline & Chẩn đoán Nút thắt Ban đầu

Trước khi sửa bất kỳ dòng nào trong `lab/s1/pipeline.py`, chạy:

```bash
python run.py s1 profile --tag baseline
python run.py s1 bench --tag baseline
```

Kết quả từ `results/s1/profile_baseline_summary.json` và bảng PyTorch Profiler:
- `waiting for data`: **4.1 ms / step** (median) — DataLoader chạy trên CPU với `NUM_WORKERS=0`, gọi `PIL.Image.fromarray().resize((64, 64), BILINEAR)` + `ToTensor()` + `Normalize()` cho từng ảnh đơn lẻ và chuyển `float32` qua PCIe.
- `move+compute`: **16.7 ms / step** (median).
- Trên bảng Profiler (`35` active steps):
  - `ProfilerStep*` tốn **21.886 ms/step trên CPU** nhưng chỉ **6.725 ms/step trên CUDA** → CPU bị nghẽn bởi `625` step nhỏ (`BATCH_SIZE=16`), gọi `loss.item()` đồng bộ GPU–CPU ở **mỗi step**, và Python loop DataLoader.
  - `_ZN5cudnn19engines_precompiled16nchwToNhwcKernel`: **53.623 ms** (**15.07% Self CUDA time**, `3,115` calls) — cuDNN mất 15% thời gian GPU chỉ để chuyển tensor `NCHW` sang `NHWC`.
  - `SGD.step`: **94.087 ms** (**26.44% Self CUDA time**) do cập nhật trọng số tới 625 lần/epoch ở batch 16.
- Benchmark baseline (`results/s1/bench_baseline.json`):
  - **Train:** `1027.4 img/s` (`9.73 s/epoch`, `loss_tail_mean = 1.8422`, ngưỡng guard `1.15× = 2.1185`).
  - **Infer:** `2486.9 img/s` (`p50 = 2.87 ms`, `p95 = 4.90 ms`, `cold = 0.151 s`, `agreement = 1.000`).

---

## 2. Nhật ký từng lượt thay đổi (Mỗi lượt 1 yếu tố)

### Bảng tổng hợp các tag đã đo

| Tag | Thay đổi chính | Train (img/s) | Speed-up Train | Loss tail | Infer (img/s) | Speed-up Infer | p95 (ms) | Cold (s) | Agreement | Hợp lệ? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline` | Starter giữ nguyên (`bs=16`, `nw=0`, CPU PIL, FP32) | 1027.4 | 1.00× | 1.8422 | 2486.9 | 1.00× | 4.90 | 0.151 | 1.000 | ✓ |
| `workers4` | Chỉ đổi `NUM_WORKERS=4` (**không giúp — chậm đi**) | 458.4 | 0.45× | 1.8551 | 151.4 | 0.06× | 34.90 | 11.996 | 1.000 | ✓ |
| `batch128` | `NUM_WORKERS=0`, `BATCH_SIZE=128`, `INFER_BATCH=256` | 1956.1 | 1.90× | 1.6836 | 3832.5 | 1.54× | 22.45 | 0.217 | 1.000 | ✓ |
| `gpu_preproc` | Chuyển resize+normalize lên GPU trên `uint8` (`pin_memory=True`) | 1039.4 | 1.01× | 1.7010 | 10715.3 | 4.31× | 23.00 | 0.161 | 0.996 | ✓ |
| `no_pin` | Tắt `pin_memory=False` trên DataLoader Windows | 1050.2 | 1.02× | 1.7611 | 10679.8 | 4.29× | 23.01 | 0.161 | 0.998 | ✓ |
| `amp` | `autocast(fp16)` + `GradScaler` + bỏ `.item()` mỗi step; `model.half()` infer | 3373.8 | 3.28× | 1.8476 | 15566.0 | 6.26× | 15.65 | 0.172 | 0.999 | ✓ |
| `amp_nhwc` | Thử `channels_last` + `cudnn.benchmark=True` (**không giúp trên run ngắn**) | 397.0 | 0.39× | 1.7434 | 6552.1 | 2.63× | 101.14 | 3.708 | 0.996 | ✓ |
| `nhwc_nobench` | Giữ `channels_last` + FP16 nhưng tắt `cudnn.benchmark` | 1293.8 | 1.26× | 1.7446 | 21383.8 | 8.60× | 11.13 | 0.150 | 0.997 | ✓ |
| **`final`** | **Train: NCHW+AMP · Infer: `channels_last`+FP16** | **3997.9** | **3.89×** | **1.8476** | **21627.8** | **8.70×** | **11.09** | **0.178** | **0.999** | **✓ (Export)** |

---

### Chi tiết từng lượt

#### 1. `workers4` — Thay đổi KHÔNG giúp ích (làm chậm nặng hơn)
- **Nút thắt thấy được:** `profile_baseline` cho thấy `waiting for data = 4.1 ms/step` (~20% thời gian step) với `NUM_WORKERS=0`.
- **Thay đổi:** Đổi duy nhất `NUM_WORKERS = 4`.
- **Số trước → sau:**
  - Train: `1027.4 → 458.4 img/s` (**0.45×**, chậm hơn 2.24×; epoch từ `9.73 s` lên `21.81 s`).
  - Infer: `2486.9 → 151.4 img/s` (**0.06×**, chậm hơn 16.4×; `cold_start_s` nhảy từ `0.151 s` lên **`11.996 s`**; `p95` từ `4.90 ms` lên `34.90 ms`).
- **Vì sao thất bại:** Trên Windows dùng `spawn`, mỗi worker phải khởi động một tiến trình Python mới, import lại `torch`/`torchvision`/`numpy`, mở lại `cifar10k.npz` (34 MB) trong `__init__`, rồi pickle/IPC `625` batch nhỏ (`bs=16`) qua pipe. Hơn nữa `bench.py` lặp `infer_loader` 2 lần (pass 1 cold + pass 2 timed), làm chi phí spawn 4 worker lặp lại hai lần, nuốt trọn thời gian tính toán ngắn ngủi của GPU.

#### 2. `batch128` — Tăng kích thước batch để giảm launch overhead & tăng độ bão hòa GPU
- **Nút thắt thấy được:** `ProfilerStep*` tốn `21.89 ms` CPU vs `6.73 ms` CUDA cho batch 16; RTX 3050 (2048 CUDA cores) bị đói việc và `SGD.step` chạy 625 lần/epoch.
- **Thay đổi:** Trả `NUM_WORKERS = 0`, tăng `BATCH_SIZE = 128` và `INFER_BATCH = 256`.
- **Số trước → sau:**
  - Train: `1027.4 → 1956.1 img/s` (**1.90×**, epoch `9.73 → 5.11 s`, `loss_tail_mean = 1.6836`).
  - Infer: `2486.9 → 3832.5 img/s` (**1.54×**, `p95 = 22.45 ms` cho batch 256).
- **Profile sau `batch128` (`profile_batch128_summary.json`):** Lúc này `waiting for data` vọt lên **`30.7 ms/step`** (43.5% tổng thời gian step) so với `move+compute = 39.8 ms/step`. Nút thắt đã dịch chuyển rõ rệt sang tiền xử lý ảnh trên CPU!

#### 3. `gpu_preproc` — Đưa resize & normalize lên GPU bằng tensor `uint8`
- **Nút thắt thấy được:** `profile_batch128` chỉ ra 43.5% thời gian là CPU chạy `PIL.Image.fromarray().resize().ToTensor().Normalize()` cho 128–256 ảnh mỗi batch và chuyển `float32` qua PCIe.
- **Thay đổi:** `ParcelImages` giữ nguyên `uint8` `(N, 32, 32, 3)` từ `.npz` và dùng `__getitems__` lấy nguyên batch một lần; chuyển `uint8` lên GPU (nhỏ hơn `float32` **4×** qua PCIe), rồi dùng `F.interpolate(..., mode="bilinear")` và chuẩn hóa `(x - mean) / std` trên GPU.
- **Số trước → sau:**
  - Infer: `3832.5 → 10715.3 img/s` (**2.80×** so với `batch128`, **4.31×** so với baseline, `agreement = 0.996 ≥ 0.98`).
  - Train: `1956.1 → 1039.4 img/s` (chậm đi!).
- **Vì sao Train chậm đi:** Hai nguyên nhân đã được đo tách bạch trực tiếp:
  1. `pin_memory=True` trên Windows WDDM gọi `cudaHostAlloc` mỗi batch khiến thời gian lặp DataLoader tăng từ **13.8 ms** lên **1,332 ms/epoch** (đo trực tiếp bằng script benchmark DataLoader).
  2. `x.permute(0, 3, 1, 2)` từ `(B, H, W, C)` tạo tensor có stride kiểu `NHWC` `(12288, 1, 192, 3)` (`is_contiguous() == False`), trong khi `model` vẫn ở `NCHW` FP32 → cuDNN phải chuyển layout mỗi lớp conv trong forward + backward.

#### 4. `no_pin` — Tắt `pin_memory` trên DataLoader Windows
- **Nút thắt thấy được:** Chi phí `cudaHostAlloc` per-batch trên Windows WDDM cho payload `uint8` nhỏ (`393 KB/batch`).
- **Thay đổi:** Đổi `pin_memory=False` trong `train_loader()` và `infer_loader()`.
- **Số trước → sau:** Giảm `dl` wall time xuống `0.023 s/epoch`, giữ nguyên `infer = 10679.8 img/s`, nhưng xác nhận qua đo breakdown rằng `fwd + bwd` vẫn là `9.52 s` do lệch layout `NHWC` input vs `NCHW` model FP32.

#### 5. `amp` — Contiguous NCHW + FP16 Mixed Precision (`autocast` + `GradScaler`) + bỏ sync `.item()` mỗi step
- **Nút thắt thấy được:** GPU đang chạy FP32 trên `sm_86` (chưa dùng Tensor Cores FP16), input `NHWC` lệch với model `NCHW`, và `loss.item()` đồng bộ GPU–CPU ở mọi step.
- **Thay đổi:** Ép `_preprocess_gpu` ra `NCHW` contiguous; dùng `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` + `zero_grad(set_to_none=True)` + hoãn `.item()` ra cuối epoch khi train; dùng `model.half()` khi infer.
- **Số trước → sau:**
  - Train: `1050.2 → 3373.8 img/s` (**3.28×** vs baseline, `2.96 s/epoch`, `loss_tail_mean = 1.8476`).
  - Infer: `10679.8 → 15566.0 img/s` (**6.26×** vs baseline, `p95 = 15.65 ms`, `agreement = 0.9985`).

#### 6. `amp_nhwc` — Thử `channels_last` + `cudnn.benchmark=True` (KHÔNG giúp trên benchmark ngắn)
- **Nút thắt thấy được:** `profile_baseline` và `profile_batch128` cho thấy `nchwToNhwcKernel` chiếm 11.6–15.1% CUDA time.
- **Thay đổi:** Chuyển model & input sang `torch.channels_last` và bật `torch.backends.cudnn.benchmark = True`.
- **Số trước → sau:**
  - Train tụt từ `3373.8 → 397.0 img/s` (`25.19 s/epoch`).
  - Infer tụt từ `15566.0 → 6552.1 img/s` (`cold = 3.708 s`, `p95 = 101.14 ms`).
- **Vì sao thất bại:** Với một epoch train ngắn (`79` steps) và `2000` ảnh infer (`8` batches, gồm cả batch lẻ cuối cùng `208` ảnh), `cudnn.benchmark=True` phải chạy đo thử hàng loạt thuật toán conv cho cả shape chính (`128`/`256`) lẫn shape đuôi (`16`/`208`), tốn hơn 22 giây autotune!

#### 7. `nhwc_nobench` & `final` — `channels_last` không bật autotune cho Infer; giữ NCHW cho Train
- **Nút thắt thấy được:** Đo vi mô 10 step xác nhận trên PyTorch 2.14 + cuDNN 9.10 (`cudnn.benchmark=False`):
  - **Train AMP:** `NCHW` = `267.9 ms / 10 steps` nhanh hơn **3.5×** so với `NHWC` = `939.8 ms / 10 steps` (backward `NHWC` mặc định chưa được autotune).
  - **Infer FP16:** `NHWC` (`channels_last`) bỏ được hoàn toàn `nchwToNhwcKernel`, đẩy infer từ `15566 → 21383.8 img/s`.
- **Thay đổi (`final`):** Tắt `cudnn.benchmark`, giữ train dùng `NCHW + FP16 autocast`, và dùng `channels_last + model.half()` cho infer.
- **Kết quả cuối (`final`, export sang `results/s1.json`):**
  - **Train:** **`3997.9 img/s`** (`2.50 s/epoch`, **3.89×** so với baseline, `loss_tail_mean = 1.8476`).
  - **Infer:** **`21627.8 img/s`** (**8.70×** so với baseline, `batch = 256`, `p50 = 10.96 ms`, `p95 = 11.09 ms`, `cold_start_s = 0.178 s`, `agreement = 0.999`).

---

## 3. Trả lời câu hỏi tự kiểm (Section 1)

1. **Nếu chỉ được sửa một thứ duy nhất, chọn thứ gì và profile nào cho biết?**
   - Trong toàn pipeline, sửa **`BATCH_SIZE` / `INFER_BATCH`** từ `16` lên `128`/`256` (kết hợp ngay khi thấy CPU overhead) hoặc **GPU preprocessing (`gpu_preproc`)** dựa trên `profile_batch128` (`waiting for data = 30.7 ms` vs `39.8 ms`). `gpu_preproc` một mình tăng inference từ `3,832` lên `10,715 img/s` (+180%). Với pipeline tổng thể trên GPU có Tensor Cores (`sm_86`), kết hợp batch lớn + chuyển tiền xử lý lên GPU + FP16 mở khóa toàn bộ 8.70× speed-up.
2. **Throughput tăng thì p95 latency tăng hay giảm? Chọn batch nào cho SLO 200 ms ở Phần ③?**
   - Khi tăng `INFER_BATCH` từ `16` lên `256`: **throughput tăng 8.7×** (`2,487 → 21,628 img/s`), nhưng **per-batch p95 latency cũng tăng** từ `4.90 ms` lên `11.09 ms` (và ở FP32 là `22.45 ms`), đồng thời nếu lưu lượng thực tế thấp thì phải chờ gom đủ batch lớn. Với dịch vụ có **SLO p95 = 200 ms**, chọn **`max_batch_size = 32`–`64`** với dynamic batching (`max_wait = 15–20 ms`): thời gian chạy batch trên GPU chỉ ~`3–5 ms`, tổng thời gian cả mạng + tiền xử lý + chờ gom batch giữ ở `35–40 ms` (còn dư >150 ms biên an toàn so với SLO 200 ms).
3. **Cold start của bạn là bao nhiêu giây, gồm những phần nào?**
   - Trong `bench_final.json`: **`T_cold_s = 0.178 s`** (`178 ms`), gồm: (1) khởi tạo model & nạp `state_dict` ResNet-18 (~44 MB) vào CPU/GPU, (2) chuyển trọng số sang `channels_last` + `fp16` (`.half()`), và (3) cấp phát CUDA caching allocator + chạy batch đầu tiên (`256` ảnh). Lưu ý trong production container (K8s/InferenceService), cold start thực tế còn cộng thêm thời gian kéo/khởi động container, import PyTorch/CUDA runtime và load model từ storage (~`10–20 s`, được phân tích ở S2/S3).
