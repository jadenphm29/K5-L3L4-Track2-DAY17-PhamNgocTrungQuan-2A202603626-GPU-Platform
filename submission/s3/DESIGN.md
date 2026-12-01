# LogiX-VN Parcel Vision & Routing Platform (Scale 100×)

> Thiết kế mở rộng từ hệ thống chạy đơn lẻ trên 1 máy (1 băng chuyền, 5 req/s peak) lên **100× quy mô (100 băng chuyền vùng, 500 req/s peak)** với SLO `p95 ≤ 200 ms`, dẫn số trực tiếp từ kết quả đo **S1** (`results/s1.json`) và **S2** (`results/s2.json`).

---

## 1. Ứng dụng và Tải

- **Người dùng & luồng xử lý 1 request:** Camera công nghiệp tại 100 băng chuyền phân loại chụp ảnh kiện hàng (`uint8`) kèm metadata `parcel_id` (dạng `HCM-0042-0000137`) → (1) **Ingest & Preprocess Gateway** nhận HTTP/gRPC, kiểm tra payload và xếp hàng đợi bất đồng bộ → (2) **GPU Parcel Classifier** chạy model ResNet-18 (`fp16`, `channels_last`, tiền xử lý `uint8 → float16` trực tiếp trên GPU như S1) → (3) **Routing Decision Worker** tính chi phí tuyến đường và gọi API điều khiển cần gạt PLC / cập nhật WMS.
- **Giả định tải & cơ sở:**
  - **Tải 1× (1 băng chuyền):** trung bình `1.25 req/s`, giờ cao điểm `5 req/s`.
  - **Tải 100× (100 băng chuyền vùng):** **`peak_rps (λ_peak) = 500 req/s`**, **`peak_to_avg = 4.0`** (`λ_avg = 125 req/s` ngoài giờ cao điểm, cao điểm 18:00–22:00 hàng ngày).
  - **SLO `p95 ≤ 200 ms`:** Kiện hàng trôi trên băng chuyền từ camera tới cần gạt mất `250 ms`; chừa `50 ms` cho phản ứng cơ khí của PLC nên toàn bộ pipeline AI + định tuyến phải xong trong `200 ms` ở phân vị 95%.
  - **Kịch bản dự phòng nếu giả định tải sai:** Nếu một băng chuyền nâng tốc độ lên `10 req/s` (`λ_peak = 1,000 req/s`), tầng Gateway & Routing scale ngang tuyến tính trên CPU; tầng GPU nâng `maxReplicas` từ `3` lên `5` và chuyển `max_batch_size` từ `32` lên `64` (tăng thêm ~`10 ms` batch wait nhưng tăng gần 2× throughput mỗi GPU).

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào?

| Bước trong pipeline | Bản chất nút thắt | Bằng chứng từ S1 & S2 |
|---|---|---|
| **1. Nhận ảnh & gửi model (`ingest-preprocess-gateway`)** | **IO-bound** (+ tránh CPU PIL) | Từ **S1 (`profile_batch128`, `gpu_preproc`)**: resize/normalize bằng PIL trên CPU chiếm tới **43.5% thời gian step** (`30.7 ms`); đưa `uint8` thẳng qua mạng/PCIe và xử lý trên GPU giúp throughput infer tăng từ `3,832 → 10,715 img/s`. Từ **S2 (`w3/async`)**: `asyncio` với `Semaphore` đạt **`7.92×` với `n=8`** trên tác vụ IO 60 ms chỉ bằng 1 thread. |
| **2. Suy luận ResNet-18 (`gpu-parcel-classifier`)** | **GPU-bound** | Từ **S1 (`bench_final.json`)**: dùng batch + `uint8` GPU preproc + `fp16` + `channels_last` trên RTX 3050 đạt **`X_gpu = 21,627.8 img/s`** (**`8.70×`** baseline), `p95 = 11.09 ms` (ở `batch=256`), `T_cold_s = 0.178 s` (nạp trọng số ấm). Nếu không dùng FP16 + `channels_last`, cuDNN tốn 15.1% thời gian chuyển layout `nchwToNhwcKernel`. |
| **3. Tính tuyến & lưu WMS (`routing-decision-worker`)** | **CPU Python (GIL) + IO-bound** | Từ **S2 (`scale_w1_processes.json`)**: code Python thuần (`w1`) không tăng tốc với threads (`1.05×`), cần nhiều process và tuân theo Amdahl với **`s = 0.3114`** (trần `3.21×` nếu spawn ngắn, hiệu suất giảm từ `79%` ở `n=2` xuống `30%` ở `n=8` → dùng pool process **persistent** `4` worker/pod). Với sharding (`shard.json`), khóa phải là full `parcel_id` + `blake2b` để giữ imbalance **`1.03×`** thay vì lệch `≥1.80×` theo depot `HCM`. |

---

## 3. Sizing (Công thức + Little's Law + Headroom)

Mỗi tầng dùng chung thông số đỉnh `λ_peak = 500 req/s`, `load_share = 1.0`.

| Tầng | `X` (req/s/pod) | Giải thích nguồn `X` | $\rho$ | `replicas_peak` $=\lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \rceil$ | `replicas_min` | `W` (s) | `L = λ·W` | `T_cold` (s) | Headroom $\lambda \cdot T_{cold}$ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`ingest-preprocess-gateway`** | 200 | AsyncIO 4 vCPU, chỉ validate + đẩy `uint8` vào queue (S2 `w3/async`) | 0.70 | $\lceil 500 / 140 \rceil = \mathbf{4}$ | 2 | 0.015 | **7.5** | 3.0 | 1,500 req |
| **`gpu-parcel-classifier`** | 350 | S1 đo `21,627.8 img/s` @ 64×64, batch 256. Đổi sang ảnh thực tế 224×224 (`12.25×` pixel) + `max_batch=32` để giữ SLO 200 ms + gRPC overhead → 350 req/s/T4 | 0.70 | $\lceil 500 / 245 \rceil = \mathbf{3}$ | 2 | 0.040 | **20.0** | 12.0 | **6,000 req** |
| **`routing-decision-worker`** | 120 | Pod 4 vCPU chạy 4 persistent worker processes (S2 `w1` Amdahl `S(4)=2.19×` + async WMS write) | 0.75 | $\lceil 500 / 90 \rceil = \mathbf{6}$ | 2 | 0.025 | **12.5** | 4.0 | 2,000 req |

- **Tổng độ trễ End-to-End dự kiến ở peak:** `15 ms (Gateway) + 40 ms (GPU batch+infer) + 25 ms (Routing+WMS) + ~20 ms (network/queue jitter) ≈ 100 ms` (`p95 ≈ 110–140 ms ≤ 200 ms SLO`).
- **Xử lý Headroom `λ · T_cold = 6,000 req` cho tầng GPU:** Nếu từ `1` GPU pod (`350 req/s`) mà tải nhảy vọt lên `500 req/s`, pod thứ 2 cần `T_cold = 12 s` (container init + CUDA + nạp model; phần nạp model + warmup chỉ `0.178 s` theo S1) mới Ready → hàng đợi dồn `(500 - 350) × 12 = 1,800 req` (`p95 wait` vọt lên nhiều giây, giống hiện tượng S2). Vì vậy thiết lập **`replicas_min = 2`** (tổng capacity thô `700 req/s > 500 req/s`) để hai pod luôn Ready gánh trọn burst ban đầu trong lúc pod thứ 3 khởi động giữ biên $\rho = 0.70$.
- *(Ứng dụng dùng ResNet-18 ~44 MB FP16 + batch 32 activation ~180 MB = ~224 MB VRAM, không dùng LLM nên không phát sinh KV cache; vừa khít cả trên GPU 4–16 GB).*

---

## 4. Kiến trúc hệ thống

```mermaid
flowchart LR
  CAM["100 Camera Lanes<br/>(500 req/s peak, uint8)"] --> LB["Ingress / Load Balancer"]
  LB --> GW["Tier 1: ingest-preprocess-gateway<br/>(Deployment · 2..4 pods · AsyncIO)"]
  GW -->|"NATS / Redis Stream<br/>(queue_depth metric)"| GPU["Tier 2: gpu-parcel-classifier<br/>(Deployment · 2..3 NVIDIA T4 pods · FP16 NHWC)"]
  GPU -->|"Kafka / Partitioned Queue<br/>key = blake2b(parcel_id)"| RT["Tier 3: routing-decision-worker<br/>(Deployment · 2..6 pods × 4 proc)"]
  RT --> PLC["Conveyor PLC & WMS DB"]
  KEDA["KEDA / Queue Autoscaler<br/>(policy_queue: scale on queue_depth)"] -.-> GW & GPU & RT
```

- **Tín hiệu scale & vì sao KHÔNG dùng CPU:** Trong **S2 (`autoscale_cpu_sim.json` vs `autoscale_queue_sim.json`)**, khi worker chờ IO/GPU, mức sử dụng CPU chỉ dao động `0–15%` dù hàng đợi chất đống >850 request: `policy_cpu` kẹt ở `1` worker khiến `p95_wait_s = 106.0 s` (vi phạm SLO `93.04%`, cost `15,134.8`), trong khi `policy_queue` giảm `p95_wait_s` xuống **`1.0 s`** (`0.00%` vi phạm, cost **`420.0`**). Vì vậy **cả 3 tầng đều scale theo `queue_depth` (KEDA)** kết hợp **hysteresis scale-down (`60 s`)** để không trả lại cold start.

---

## 5. GPU: Loại nào, bao nhiêu, chia sẻ thế nào

- **Loại & số lượng:** **NVIDIA T4 16 GB** (hoặc NVIDIA L4 24 GB ở cluster mới), **`1` GPU nguyên (`nvidia.com/gpu: 1`) mỗi pod**, tối thiểu **2 GPU** (`replicas_min = 2`), cao điểm **3 GPU** (`replicas_peak = 3`).
- **Lý do chọn `dedicated` (1 GPU/pod) thay vì time-slicing / MPS / MIG:**
  - Dịch vụ có **SLO cứng `p95 ≤ 200 ms`** trên băng chuyền vật lý; **time-slicing** chia sẻ theo lát thời gian gây nhiễu tail latency (khi một pod khác chạy batch nặng, pod kia phải chờ cả lát cắt → dễ vọt `p95 > 200 ms`).
  - **MIG** chỉ hỗ trợ từ Ampere A100/H100 (không có trên T4 Turing), và chi phí 1 node A100 đắt gấp nhiều lần nhu cầu chỉ 2–3 T4.
  - **MPS** dùng chung context CUDA tiềm ẩn rủi ro một pod crash/OOM làm ảnh hưởng các pod dùng chung GPU.
  - Vì 1 ResNet-18 chỉ tốn ~0.3 GB VRAM (rất dư trên T4 16 GB), nếu sau này có **nhiều team dùng chung cluster** (ví dụ team Train offline ban đêm + team Serving ban ngày), áp dụng **Kueue (`ClusterQueue` / `LocalQueue`)**: cấp **Guaranteed quota = 3 T4 GPU** cho namespace `logix-serving` (mức `NominalQuota`), cho phép team Training mượn GPU nhàn rỗi (`borrowing`) với **Preemption** thu hồi ngay khi Serving scale từ 2 lên 3 GPU vào giờ cao điểm 18:00.

---

## 6. Manifest (`submission/s3/manifests/`)

3 file manifest Kubernetes đặt tại `submission/s3/manifests/`:
1. [01-ingest-gateway.yaml](manifests/01-ingest-gateway.yaml): `Deployment` + `Service` + `ScaledObject` (KEDA theo queue depth) cho `ingest-preprocess-gateway`.
2. [02-gpu-classifier.yaml](manifests/02-gpu-classifier.yaml): `Deployment` (yêu cầu `nvidia.com/gpu: 1` nguyên, `startupProbe` + `readinessProbe` HTTP `/health/ready` chỉ trả `200` sau khi load xong weights FP16 + chạy warmup batch đầu tiên) + `Service` + `ScaledObject` (hysteresis cooldown 60s).
3. [03-routing-worker-and-quota.yaml](manifests/03-routing-worker-and-quota.yaml): `Deployment` cho `routing-decision-worker` (env `SHARD_HASH=blake2b`, `WORKERS_PER_POD=4`) + `ScaledObject` + `ResourceQuota` cho namespace `logix-serving`.

---

## 7. Khi hệ thống hỏng (4 kịch bản đặc thù của LogiX-VN)

1. **Dynamic batcher nghẽn độ trễ lúc vắng tải ban đêm:** Khi lưu lượng giảm xuống ~5 req/s (đầu ca đêm), nếu `max_batch=32` chờ đủ batch mới chạy GPU thì độ trễ chờ gom batch lên tới >1–2 s → vỡ SLO `200 ms`.
   - **Phát hiện:** Prometheus metric `gpu_batch_wait_ms_p95 > 25 ms` hoặc `batch_fill_ratio < 0.3` kéo dài >10 s.
   - **Phản ứng:** Đặt cứng `max_batch_wait_ms = 15 ms` để flush batch nhỏ (`batch=1..8`), chấp nhận giảm nhẹ GPU util lúc vắng tải nhưng giữ chặt `p95 < 100 ms`.
2. **Ảnh camera hỏng / độ phân giải bất thường gây CUDA OOM trên `gpu-parcel-classifier`:** Một camera hỏng gửi ảnh 4K hoặc payload rác khiến tensor resize trên GPU phình VRAM làm pod OOMKilled.
   - **Phát hiện:** Alert `kube_pod_container_status_terminated_reason{reason="OOMKilled"}`, metric `http_4xx_invalid_image_total` tăng đột biến, và `readinessProbe` `/health/ready` fail.
   - **Phản ứng:** `ingest-preprocess-gateway` kiểm tra magic bytes & kích thước tối đa (`≤ 1 MB`, `≤ 1024×1024`) trước khi đẩy queue; `replicas_min = 2` kèm `PodDisruptionBudget` đảm bảo pod còn lại gánh tải trong khi pod lỗi tự restart.
3. **Lệch tải shard theo kho (`HCM` chiếm 45% kien hàng) gây nghẽn `routing-decision-worker`:** Nếu có deploy nhầm rule định tuyến chia theo mã kho đầu chuỗi (`HCM`), 1 worker bị dồn backlog trong khi 5 worker kia rảnh.
   - **Phát hiện:** Metric `queue_consumer_lag_max / queue_consumer_lag_avg > 1.5` hoặc độ lệch số message giữa các partition >25%.
   - **Phản ứng:** Áp dụng khóa chia toàn bộ `parcel_id` băm tất định bằng `blake2b` (đã đo ở S2 đạt imbalance `1.03×`); tự động alert nếu ratio >1.3 để kiểm tra cấu hình producer key.
4. **Sóng tải tăng đột biến vượt headroom `λ · T_cold` (`6,000 req` trong 12 s cold start GPU):** Xe tải về kho đồng loạt làm tải nhảy từ `125 → 600 req/s` trong <5 s.
   - **Phát hiện:** `queue_depth_classifier > 300` và `rate(queue_depth_classifier[10s]) > 0`.
   - **Phản ứng:** KEDA trigger scale tức thì lên `3` GPU pods (không chờ CPU như `policy_cpu`); `replicas_min = 2` (`700 req/s`) gánh toàn bộ sóng đầu trong khi pod thứ 3 khởi động (`12 s`); nếu queue vượt ngưỡng khẩn cấp `> 2,000`, Gateway tạm chuyển sang kích hoạt resize nhẹ hoặc drop frame dư thừa cùng `parcel_id` (lưu ảnh thô xuống object storage để xử lý bù).

---

## 8. Chi phí và Phương án Rẻ hơn

- **Đơn giá tham chiếu:** `NVIDIA T4` (`g4dn.xlarge` on-demand AWS) = **`$0.526 / GPU-giờ`**.
- **Nhu cầu GPU-giờ/ngày:**
  - Mức tối thiểu (`2` GPU × `24 h`): **`48.0 GPU-giờ/ngày`** (`$25.25/ngày`).
  - Mức peak liên tục (`3` GPU × `24 h`): **`72.0 GPU-giờ/ngày`** (`$37.87/ngày`).
  - Kịch bản vận hành thực tế theo tải (18 h ngoài cao điểm chạy 2 GPU + 6 h cao điểm chạy 3 GPU): **`54.0 GPU-giờ/ngày`** (`$28.40/ngày` cho GPU + `~$11.60/ngày` cho Gateway & Routing CPU pods = **`$40.00/ngày`**).
- **Tổng lượng request/ngày:** `λ_avg = 125 req/s × 86,400 s = 10,800,000 requests/ngày` (`10,800k` req).
- **Chi phí trên mỗi 1,000 request:** `$40.00 / 10,800 =` **`$0.0037 / 1,000 requests`** (riêng GPU là `$0.00263 / 1,000 requests`).

### Phương án rẻ hơn & Cái giá phải trả
- **Phương án rẻ hơn (~giảm 55–65% tiền GPU):** Chuyển tầng `gpu-parcel-classifier` sang **1 GPU dedicated On-Demand (`replicas_min = 1`) + 2 GPU Spot/Preemptible** (giá Spot T4 ~$0.16/h thay vì $0.526/h) **HOẶC** chuyển sang **CPU ONNX Runtime INT8** trên node `c7i.4xlarge` (`~$0.71/h`, không dùng GPU) khi model chỉ là ResNet-18 nhỏ.
  - Với Spot hybrid (1 On-Demand + 1–2 Spot): chi phí giảm xuống còn **`~$0.0021 / 1,000 requests`** (~`$22.7/ngày`).
- **Cái giá phải trả (Đánh đổi):**
  1. **Rủi ro thu hồi Spot (`Spot Interruption`):** Khi nhà cung cấp thu hồi node Spot (thông báo trước 2 phút hoặc 30 giây), pod mới cần `T_cold = 12 s` để lên lại; nếu tải đang ở peak `500 req/s` mà chỉ còn 1 On-Demand (`350 req/s`), hàng đợi sẽ dồn `150 × 12 = 1,800 req` và làm **vỡ SLO 200 ms** trong suốt thời gian chuyển node.
  2. **Điểm hòa vốn:** Chỉ cần dùng `1` On-Demand + `1` Spot đã gánh đủ `700 req/s` nếu chấp nhận `~15 s` vi phạm SLO vài lần/tháng khi bị reclaim; ngược lại nếu mỗi lần sai phân loại/trễ cần gạt làm hàng rơi sai làn tốn `$5` chi phí xử lý thủ công thì chỉ 4 sự cố/ngày đã đắt hơn tiền tiết kiệm `$17/ngày` của phương án Spot.
