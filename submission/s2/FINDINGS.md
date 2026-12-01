# Phân tích Cụm Worker & Autoscaler · S2

Môi trường đo: `Windows 10/11 AMD64`, Python `3.11.9`, `16` logical CPUs (`suggested_n_workers = 8`), start method bắt buộc `spawn`.  
Seed học viên: `2A202603626` → `autoscale` trace seed `1912`, `T_cold_s = 0.178 s` (export từ `results/s1.json`).

---

## 1. Dự đoán ban đầu vs Số đo (`matrix.json`, `n_workers = 8`)

Dự đoán được lưu và giữ nguyên trước khi chạy matrix tại [predictions.yaml](predictions.yaml) (`predictions_sha: 842f3da4e2325aca`, `predictions_mtime < matrix time`).

| Workload | Mode | Dự đoán (×) | Đo được (×) | Thời gian đo (s) | Sai số | Giải thích |
|---|---|---:|---:|---:|---|---|
| **W1** (Python thuần, giữ GIL) | `sequential` | 1.00 | 1.00 | 1.950 | — | Baseline 16 tác vụ tuần tự. |
| **W1** | `threads` | 1.0 | **1.05** | 1.857 | Khớp (~1×) | Vòng lặp số nguyên thuần Python giữ GIL suốt thời gian chạy; 8 thread chạy luân phiên trên 1 core tại một thời điểm nên không tăng tốc. |
| **W1** | `processes` | 6.5 | **2.29** | 0.853 | **Đoán cao hơn nhiều** | Mỗi process có GIL riêng nhưng trên Windows dùng `spawn`: khởi động 8 interpreter Python mới, import lại module và pickle 16 task tốn ~`0.55–0.60 s` cố định, quá lớn so với tổng thời gian tính chỉ `1.95 s`. |
| **W1** | `async` | 1.0 | **0.94** | 2.064 | Khớp (~1×) | Coroutine CPU đồng bộ không `await`, chặn hoàn toàn event loop. |
| **W2** (`sha256` C-ext, nhả GIL) | `sequential` | 1.00 | 1.00 | 1.661 | — | Baseline 16 × 160 MB `sha256`. |
| **W2** | `threads` | 6.0 | **5.12** | 0.324 | Khớp sát | `hashlib.sha256` viết bằng C và **nhả GIL** khi băm từng block 1 MB, nên 8 thread chạy thật sự song song trên nhiều core mà không chịu chi phí `spawn`. |
| **W2** | `processes` | 5.5 | **2.55** | 0.652 | **Đoán cao hơn** | Giống W1: phần tính thuần túy mất ~`0.2–0.3 s` nhưng chi phí `spawn` 8 process mất ~`0.4 s`, nên chậm hơn `threads` gần 2× dù cả hai đều chạy song song trên 8 core. |
| **W2** | `async` | 1.0 | **1.04** | 1.604 | Khớp (~1×) | Chạy hàm C đồng bộ trực tiếp trên event loop, không tạo song song. |
| **W3** (IO-bound 60 ms × 96 req) | `sequential` | 1.00 | 1.00 | 7.295 | — | 96 request nối tiếp (~`76 ms`/req gồm TCP handshake + 60 ms server). |
| **W3** | `threads` | 7.8 | **8.84** | 0.825 | **Hơi cao hơn n=8** | Sequential chịu thêm biến động OS sleep/TCP đầu tiên (~`7.29 s` thay vì `96 × 0.06 = 5.76 s`), trong khi 8 thread giữ 8 kết nối đồng thời chạy gọn trong ~`0.825 s`. |
| **W3** | `processes` | 6.5 | **6.81** | 1.072 | Khớp sát | Song song tốt nhưng chậm hơn `threads` (`0.825 s`) và `async` (`0.922 s`) đúng phần overhead `spawn` ~`0.25 s`. |
| **W3** | `async` | 7.9 | **7.92** | 0.922 | Khớp chính xác | `asyncio.Semaphore(8)` giới hạn đúng 8 request in-flight, gần chạm giới hạn lý thuyết `8.0×` với chỉ 1 thread. |

---

## 2. Đường cong Scaling W1 & Định luật Amdahl (`scale_w1_processes.json`)

| Số process `n` | Thời gian đo (s) | Speed-up `S(n)` | Hiệu suất `S(n)/n` | `s` suy ra tại điểm `n` |
|---:|---:|---:|---:|---:|
| 1 | 2.079 | 1.00× | 100% | — |
| 2 | 1.318 | 1.58× | 79% | 0.268 |
| 4 | 0.950 | 2.19× | 55% | 0.276 |
| 8 | 0.854 | 2.43× | 30% | 0.327 |

Fit theo phương pháp bình phương tối thiểu cho công thức Amdahl $S(n) = \frac{1}{s + (1-s)/n}$:
- **Hệ số phần tuần tự:** **`s = 0.3114`** (**31.1%** tổng thời gian là không thể song song hóa).
- **Trần speed-up lý thuyết khi $n \to \infty$:** $S(\infty) = 1 / 0.3114 \approx \mathbf{3.21\times}$.
- **Ý nghĩa:** Với workload ngắn (~`2 s`), gần 1/3 thời gian nằm ở phần nối tiếp ngoài worker (khởi tạo `ProcessPoolExecutor`, spawn interpreter mới trên Windows, import lại `lab.s2.workloads`, pickle/unpickle 16 task và thu kết quả). Vì hiệu suất từ `n=4` (55%) sang `n=8` (30%) chỉ cải thiện từ `2.19×` lên `2.43×` (+11%), chạy `n > 4` trên tác vụ ngắn không hiệu quả; muốn vượt trần `3.21×` phải dùng **worker pool sống lâu (persistent workers)** hoặc gom nhiều việc hơn cho mỗi lần spawn.

---

## 3. Chia dữ liệu (`shard.py` & `results/s2/shard.json`)

Starter ban đầu có **2 lỗi độc lập**:
1. **Lỗi không đồng nhất giữa các process (`hash(key)`):** Python bật `PYTHONHASHSEED` ngẫu nhiên cho mỗi process mới khi `spawn`. Do đó 4 process tính `hash(key) % 4` ra 4 kết quả khác nhau → kiện hàng bị xử lý trùng hoặc bị bỏ sót hoàn toàn. **Cách sửa:** dùng `hashlib.blake2b(key.encode("utf-8"), digest_size=8)` để hash tất định giống hệt nhau trên mọi process.
2. **Lỗi lệch khóa (`shard_key` lấy theo depot `parcel_id.split("-")[0]`):** Dữ liệu thực tế lệch nặng về `HCM` (9/20 = 45%) và `HN` (5/20 = 25%). Chia theo depot khiến 1 worker gánh ít nhất 45% tải (imbalance $\ge 1.80\times$). **Cách sửa:** dùng toàn bộ `parcel_id` duy nhất (`"HCM-0042-0000137"`) làm khóa chia.

**Kết quả sau khi sửa (`results/s2/shard.json`):** `6000` kiện hàng qua 4 process: `processed_once = 6000`, `duplicates = 0`, `missing = 0`, phân bổ `[1525, 1447, 1481, 1547]`, **`imbalance = 1.03×`** (rất gần lý tưởng `1.00×`, đạt xa ngưỡng `≤ 1.25×`).

---

## 4. So sánh Autoscaler: `policy_cpu` (A) vs `policy_queue` (B)

### 4.1. Kết quả trên seed cá nhân (`seed = 1912`, `T_cold_s = 0.178 s` từ `results/s1.json`)

| Chỉ số | Policy A (`cpu`, kiểu HPA) | Policy B (`queue`, `lab/s2/policy.py`) | So sánh B vs A |
|---|---:|---:|---|
| `p95_wait_s` | **106.0 s** | **1.0 s** | Giảm **106×** (đạt SLO 2.0 s) |
| `slo_violation_rate` | **93.04%** | **0.00%** | Không còn vi phạm SLO |
| `worker_seconds` | 187 | 420 | Tăng +233 s để mua đủ công suất phục vụ kịp |
| `late_task_seconds` | 74,739.0 | **0.0** | Triệt tiêu hoàn toàn hàng đợi trễ hạn |
| **`cost` (`worker_s + 0.2 × late`)** | **15,134.8** | **420.0** | **Rẻ hơn 36.0×** |
| `scale_changes` | 0 (kẹt ở 1 worker) | 8 | Tự scale lên 7 worker khi burst và hạ về 4 khi idle |

- **Vì sao Policy A (`cpu`) thất bại:** Worker IO-bound chỉ dùng ~15% CPU ngay cả khi bận 100% (`CPU_PER_BUSY = 0.15` trong `sim.py`), thấp hơn rất nhiều so với ngưỡng mục tiêu `0.60` của HPA. Do đó `policy_cpu` **không bao giờ scale up** (`scale_changes = 0`), để hàng đợi dồn lên >850 request và p95 wait vọt lên `106 s`.
- **Cách `policy_queue` hoạt động:**
  1. Ước lượng tốc độ đến tức thời `inst_arrival = served_rate + Δwaiting / dt` (kết hợp EMA bất đối xứng: tăng nhanh khi surge `α=0.6`, giảm êm `α=0.35`).
  2. Tính số worker mục tiêu từ tốc độ đến ổn định (`ema_rate / (0.85 * capacity)`) cộng số worker cần để xả backlog hiện tại trong `drain_horizon` (`[5s, 10s]` tỉ lệ theo `cold_s`).
  3. Bảo vệ khi scale-down: không giảm worker khi `waiting > 0`, giữ mức đỉnh khuyến nghị trong cửa sổ ổn định `min(35s, max(15s, 0.85 * cold_s))` để tránh thrashing lặp lại cold start, nhưng cho phép hủy sớm `starting` worker dư nếu hàng đợi đã cạn sạch.

### 4.2. Kiểm chứng tổng quát hóa trên các public seeds (`cold_s = 10 s` và `40 s`)

| Seed / `T_cold` | `policy_cpu` cost | `policy_queue` cost | Reference (`reference_costs.json`) | Tỉ lệ `queue / ref` |
|---|---:|---:|---:|---:|
| `11 / 10s` | 33,202.2 | **882.4** | 886.6 | **1.00×** |
| `11 / 40s` | 33,202.2 | **7,693.4** | 9,108.2 | **0.84×** |
| `12 / 10s` | 36,410.8 | **909.8** | 1,223.6 | **0.74×** |
| `12 / 40s` | 36,410.8 | **8,505.4** | 9,578.2 | **0.89×** |
| `13 / 10s` | 19,536.8 | **598.0** | 776.8 | **0.77×** |
| `13 / 40s` | 19,536.8 | **5,488.2** | 6,558.6 | **0.84×** |

Khi `T_cold` tăng từ `10 s` lên `40 s`, chi phí tăng ~`8.7×–9.3×` vì worker mới spawn phải chờ 40 s mới xử lý được hàng đợi; tuy nhiên `policy_queue` vẫn đạt chi phí thấp hơn mốc tham chiếu ở cả 6 kịch bản (`0.74×–1.00×`).

---

## 5. Bonus Stretch: `torch.distributed` (`gloo` all-reduce trên CPU) vs công thức Ring

Chạy script [gloo_allreduce.py](gloo_allreduce.py) với tensor `S = 64 MB` (`float32`, 10 lần đo sau 5 warmup, `USE_LIBUV=0`, lưu tại `results/s2/gloo_allreduce.json`):

| Số process `N` | Hệ số Ring $\frac{2(N-1)}{N}$ | Median đo được (ms) | Min (ms) | Băng thông suy ra $B = \frac{2(N-1)}{N}\cdot \frac{S}{T}$ |
|---:|---:|---:|---:|---:|
| 2 | 1.000 | 317.43 ms | — | 201.6 MB/s (1.58 Gbps) |
| 3 | 1.333 | 122.66 ms | — | 695.7 MB/s (5.43 Gbps) |
| 4 | 1.500 | 134.44 ms | — | 714.1 MB/s (5.58 Gbps) |

- **Đối chiếu công thức Ring $T = \frac{2(N-1)}{N}\cdot \frac{S}{B}$:** Từ `N=3` sang `N=4`, tỉ lệ hệ số ring là `1.500 / 1.333 = 1.125`, rất khớp với tỉ lệ thời gian đo thực tế `134.44 / 122.66 = 1.096` (băng thông hiệu dụng ổn định ở mức ~`700 MB/s` trên loopback Windows). Tại `N=2`, `gloo` không pipeline ring đa đoạn hoặc vướng độ trễ TCP loopback điểm-điểm của Windows khiến thời gian cao hơn (~`317 ms`).
