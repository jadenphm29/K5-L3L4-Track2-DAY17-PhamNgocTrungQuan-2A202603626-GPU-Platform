# Báo cáo cá nhân · Lab 17 — Từ một GPU đến một cụm

## 1. Thông tin học viên

- **Họ và tên:** Phạm Ngọc Trung Quân
- **MSSV:** `2A202603626` (đã khai báo tại [submission/student.txt](../../submission/student.txt))
- **Lớp / Track:** K5 · L3/L4 · Track 2 · Day 17
- **Email:** `trungquana123@gmail.com`
- **Link repo bài nộp:** https://github.com/jadenphm29/K5-L3L4-Track2-DAY17-PhamNgocTrungQuan-2A202603626-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** Day 17 (01/12/2026)
- **Môi trường S1 và laptop S2:**
  - GPU local (S1): `NVIDIA GeForce RTX 3050 Laptop GPU` (4096 MiB VRAM, `sm_86`, Driver `591.86`, CUDA `12.6`, cuDNN `91002`, PyTorch `2.14.1+cu126`), OS Windows 10/11 AMD64, Python `3.11.9` ([env.json](../../results/env.json)).
  - Laptop (S2 & S3): 16 logical CPUs, start method `spawn`, `suggested_n_workers = 8` ([local.json](../../results/local.json)).
- **Nguồn S1:** Toàn bộ số đo đều chạy trực tiếp trên GPU local thật (`valid: true`), **không** dùng fixture dự phòng.

---

## 2. Tóm tắt cách làm

Từ trạng thái baseline chậm có chủ đích, bài làm đi theo vòng lặp đo–chẩn đoán–sửa từng yếu tố:
1. **CP1 (Chuẩn bị môi trường):** Khai báo MSSV `2A202603626`, dựng môi trường Python `3.11.9` + PyTorch CUDA `cu126` trên RTX 3050 local với verification ladder 4 tầng, tải và đóng gói `data/cifar10k.npz` (10,000 train + 2,000 test).
2. **CP2 (S1 — Một GPU):** Profile baseline (`waiting for data = 4.1 ms`, `compute = 16.7 ms`, `nchwToNhwcKernel = 15.07%` CUDA), thử và đo 8 lượt thay đổi (gồm cả các lượt không giúp ích như `workers4` trên Windows `spawn` và `amp_nhwc` bật `cudnn.benchmark=True` trên run ngắn), đạt **3,997.9 img/s train (`3.89×`)** và **21,627.8 img/s infer (`8.70×`, `p95 = 11.09 ms`, `T_cold = 0.178 s`, `agreement = 0.999`)** ở tag `final`.
3. **CP3–CP4 (S2 — Cụm worker):** Lưu dự đoán cho `n_workers = 8` trước khi đo matrix; sửa lỗi `spawn` trong [demo_spawn.py](../../lab/s2/demo_spawn.py), pickle/async trong [executors.py](../../lab/s2/executors.py); đo ma trận 12/12 ô và đường cong scaling W1 (fit Amdahl `s = 0.3114`); sửa hai lỗi sharding trong [shard.py](../../lab/s2/shard.py) (`imbalance = 1.03×`, `0` trùng, `0` mất); viết `policy_queue` trong [policy.py](../../lab/s2/policy.py) giảm p95 wait từ `106.0 s` xuống `1.0 s` (cost `15,134.8 → 420.0`) và thắng mọi reference cost trên public seeds (`0.74×–1.00×`).
4. **CP5 (S3 — Thiết kế scale 100×):** Thiết kế kiến trúc 3 tầng cho hệ thống **LogiX-VN Parcel Vision & Routing Platform** phục vụ `500 req/s` peak (`SLO p95 ≤ 200 ms`), tính Little's Law `L = λW`, headroom `λ·T_cold`, chi phí GPU `$0.0037 / 1,000 requests`, 4 kịch bản sự cố và 3 file Kubernetes manifest.

**Trạng thái checkpoint:** Đạt đầy đủ CP1–CP5 (`14/14` mục trên `python run.py status`, `22/22` trên `python run.py s3 check`, `67/67` điểm ước tính phần script trên `python run.py grade`).

---

## 3. Kết quả và bằng chứng

### S1 — GPU

- Phân tích stack & verification ladder: [submission/s1/STACK.md](../../submission/s1/STACK.md)
- Nhật ký tối ưu & chẩn đoán nút thắt: [submission/s1/OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- Code pipeline đã sửa: [lab/s1/pipeline.py](../../lab/s1/pipeline.py)
- Số liệu export (`final`): [results/s1.json](../../results/s1.json)
- Bằng chứng đo thô & profile:
  - Baseline: [bench_baseline.json](../../results/s1/bench_baseline.json), [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)
  - Các lượt tối ưu chính: `workers4` ([bench_workers4.json](../../results/s1/bench_workers4.json) — chậm đi 2.2× train / 16.4× infer), `batch128` ([bench_batch128.json](../../results/s1/bench_batch128.json), [profile_batch128_summary.json](../../results/s1/profile_batch128_summary.json)), `gpu_preproc` ([bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json)), `no_pin` ([bench_no_pin.json](../../results/s1/bench_no_pin.json)), `amp` ([bench_amp.json](../../results/s1/bench_amp.json)), `amp_nhwc` ([bench_amp_nhwc.json](../../results/s1/bench_amp_nhwc.json) — chậm đi do `cudnn.benchmark` autotune), `nhwc_nobench` ([bench_nhwc_nobench.json](../../results/s1/bench_nhwc_nobench.json)), và **`final`** ([bench_final.json](../../results/s1/bench_final.json)).

### S2 — Cụm worker

- Dự đoán ban đầu (lưu trước khi đo matrix): [submission/s2/predictions.yaml](../../submission/s2/predictions.yaml) (`predictions_sha: 842f3da4e2325aca`)
- Phân tích chi tiết (matrix, Amdahl `s = 0.3114`, shard, policy A vs B, bonus `gloo`): [submission/s2/FINDINGS.md](../../submission/s2/FINDINGS.md)
- Code đã sửa: [demo_spawn.py](../../lab/s2/demo_spawn.py), [executors.py](../../lab/s2/executors.py), [shard.py](../../lab/s2/shard.py), [policy.py](../../lab/s2/policy.py)
- Kết quả export & thô: [results/s2.json](../../results/s2.json), [matrix.json](../../results/s2/matrix.json), [scale_w1_processes.json](../../results/s2/scale_w1_processes.json), [shard.json](../../results/s2/shard.json), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json)
- Bonus stretch (`gloo` all-reduce): [gloo_allreduce.py](../../submission/s2/gloo_allreduce.py), [gloo_allreduce.json](../../results/s2/gloo_allreduce.json)

### S3 — Thiết kế scale

- Thiết kế máy đọc được: [submission/s3/design.yaml](../../submission/s3/design.yaml)
- Tài liệu trả lời đủ 8 câu hỏi: [submission/s3/DESIGN.md](../../submission/s3/DESIGN.md)
- Kubernetes manifests (3 file):
  - [01-ingest-gateway.yaml](../../submission/s3/manifests/01-ingest-gateway.yaml)
  - [02-gpu-classifier.yaml](../../submission/s3/manifests/02-gpu-classifier.yaml)
  - [03-routing-worker-and-quota.yaml](../../submission/s3/manifests/03-routing-worker-and-quota.yaml)

---

## 4. Quyết định kỹ thuật & Con số bảo vệ vấn đáp

- **Quyết định tách layout giữa Train (`NCHW`) và Infer (`channels_last` + `fp16`) trong S1:** Qua đo vi mô trên RTX 3050 (`PyTorch 2.14.1+cu126`, `cudnn.benchmark=False`), backward của `channels_last` chậm hơn `NCHW` 3.5× (`939.8 ms` vs `267.9 ms` / 10 steps), nhưng forward inference với `channels_last + fp16` lại loại bỏ hoàn toàn kernel chuyển đổi `nchwToNhwcKernel` (15.1% CUDA time) và đẩy tốc độ từ `15,566 → 21,628 img/s`.
- **Con số chọn để bảo vệ trong vấn đáp:** **`X_gpu_img_s = 21,627.8 img/s`** (hay `21,628 img/s`) tại [results/s1.json](../../results/s1.json).
  - **Nguồn & đơn vị:** Đo từ pass 2 (`run_infer`) trong `lab/s1/bench.py` (`bench_final.json`), đơn vị **ảnh/giây (`images/second`)**, trên `2,000` ảnh test 64×64 với `INFER_BATCH = 256`, `torch.cuda.synchronize()` trước và sau mỗi batch trên `NVIDIA GeForce RTX 3050 Laptop GPU`.
  - **Tác động khi điều kiện đầu vào đổi:** Nếu kích thước ảnh tăng từ `64×64` lên `224×224` (`12.25×` số pixel) và giảm batch xuống `32` để đảm bảo SLO `200 ms` trong S3, năng lực thực tế mỗi T4 GPU pod giảm từ `~21,628 img/s` xuống khoảng **`350 req/s`** (sau khi tính cả chờ dynamic batch + serialize mạng), từ đó quyết định số replica peak là $\lceil 500 / (350 \times 0.70) \rceil = 3$ GPU pods thay vì 1 pod.

---

## 5. Khó khăn và cách xử lý

1. **Tải `cifar-10-python.tar.gz` từ `cs.toronto.edu` bị timeout 600s:** Kết nối trực tiếp đạt tốc độ thấp (~160 KB/s) nên bị ngắt ở 49.2%. Đã xử lý bằng `curl.exe -C -` resume tải hoàn tất file gốc, kiểm MD5 và sinh `data/cifar10k.npz` (34.0 MB).
2. **`pin_memory=True` trên Windows WDDM gây chậm DataLoader:** Khi chuyển sang batch `uint8`, `pin_memory=True` gọi `cudaHostAlloc` mỗi batch làm thời gian lặp DataLoader tăng từ `13.8 ms` lên `1,332 ms` (gấp 96×). Tắt `pin_memory=False` cho payload `uint8` nhỏ (`393 KB/batch`) khắc phục triệt để độ trễ này.
3. **`x.permute(0, 3, 1, 2)` ngầm tạo tensor `NHWC` khi model vẫn `NCHW`:** Làm train FP32 chậm đi 2× trong lượt `gpu_preproc` trước khi phát hiện stride `(12288, 1, 192, 3)` và ép `.contiguous()` cho nhánh train.
4. **S2 `gloo` all-reduce trên Windows cần `USE_LIBUV=0` và file `.py` thực cho `spawn`:** Đóng gói sạch vào [gloo_allreduce.py](../../submission/s2/gloo_allreduce.py) chạy hoàn chỉnh cho `N = 2, 3, 4`.

---

## 6. Tự đánh giá

| Hạng mục | Trạng thái tự kiểm | Ghi chú |
|---|---|---|
| `python run.py status` | **14 / 14** hoàn thành | Đủ file S1, S2, S3 và env/local |
| `python run.py s3 check` | **22 / 22** checks pass | Khớp công thức sizing, Little's Law, S1/S2 và manifests |
| `python run.py grade` | **67 / 67** điểm script ước tính | S1 `25/25`, S2 `30/30`, S3 `12/12` (lưu ý ngưỡng GPU trong `thresholds.py` chưa hiệu chuẩn chính thức; còn 33 điểm TA chấm & vấn đáp) |
| Kiểm tra `FROZEN.sha256` & `unittest` | **0 file vi phạm**, **11/11 tests pass** | Không chỉnh sửa file frozen |
| Bonus đã thực hiện | `+1` cài đặt CUDA local + verification ladder; `+2` `gloo` all-reduce vs ring formula | Kết quả lưu tại `STACK.md` và `results/s2/gloo_allreduce.json` |

- **Khai báo sử dụng công cụ AI:** Có sử dụng trợ lý lập trình AI để hỗ trợ cài đặt môi trường `.venv` CUDA local, gợi ý cấu trúc code tối ưu (`pipeline.py`, `executors.py`, `shard.py`, `policy.py`), rà soát lỗi Windows `spawn`/`pin_memory`/`channels_last`, và kiểm tra tính nhất quán YAML/JSON. Toàn bộ phép đo đều được thực thi và kiểm chứng trực tiếp trên máy thật của học viên (`RTX 3050 Laptop GPU` và CPU local).

---

## 7. Tài liệu tham khảo

- Hướng dẫn chính thức trong repo: [README.md](../../README.md), [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md), [RUBRIC.md](../../RUBRIC.md).
- PyTorch AMP & Memory Format documentation: `torch.amp.autocast`, `torch.channels_last`, `torch.distributed` Gloo backend (`pytorch.org/docs`).
- Kubernetes KEDA `ScaledObject` & `ResourceQuota` specifications (`keda.sh/docs`).
