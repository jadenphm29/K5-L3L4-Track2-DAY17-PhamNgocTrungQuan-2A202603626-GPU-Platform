# GPU Stack & Verification Ladder · Máy Local

Thông số ghi nhận từ `results/env.json` (chạy `python run.py check env` sau khi khai báo MSSV `2A202603626` trong `submission/student.txt`):

## 1. Chuỗi ngăn xếp (Hardware → Driver → Runtime → Library → Framework)

```text
[Phần cứng GPU]
  NVIDIA GeForce RTX 3050 Laptop GPU · 4096 MiB VRAM · Kiến trúc Ampere · Compute Capability 8.6 (sm_86)
        │  PCIe · WDDM (Windows 10/11 AMD64, 16 logical CPUs)
        ▼
[Kernel / User-mode Driver]
  NVIDIA Driver 591.86 (hỗ trợ CUDA Driver API tối đa CUDA 13.1 theo nvidia-smi)
        │  libcuda / nvcuda.dll (CUDA Driver API)
        ▼
[CUDA Runtime & Thư viện tăng tốc]
  CUDA Runtime 12.6 (đóng gói trong wheel cu126) · cuDNN 9.10.2 (91002) · Tensor Cores (FP16/BF16/TF32 trên sm_86)
        │
        ▼
[Framework & Ứng dụng]
  PyTorch 2.14.1+cu126 · torchvision 0.29.1+cu126 · Python 3.11.9 (.venv)
        │
        ▼
[Pipeline S1]
  lab/s1/pipeline.py (ResNet-18 trên 10k ảnh 64×64)
```

## 2. Verification Ladder (Cài đặt & kiểm chứng PyTorch CUDA local)

1. **Tầng phần cứng & driver (`nvidia-smi`):** nhận `NVIDIA GeForce RTX 3050 Laptop GPU`, Driver `591.86`, CUDA Version `13.1`, VRAM `4096 MiB`.
2. **Tầng Python environment:** tạo môi trường ảo Python `3.11.9` bằng `uv venv .venv --python 3.11`, cài `numpy`, `PyYAML`, `pillow`, và `torch==2.14.1+cu126` + `torchvision==0.29.1+cu126` từ wheel index `cu126`.
3. **Tầng Framework (`python run.py check env`):** `cuda_available: true`, `gpu: "NVIDIA GeForce RTX 3050 Laptop GPU"`, `capability: [8, 6]`, `cudnn: 91002`, xuất `results/env.json`.
4. **Tầng Workload (`python run.py s1 bench --tag baseline`):** train & infer ResNet-18 chạy trực tiếp trên `cuda`, `valid: true`, kiểm tra agreement với bản tham chiếu fp32.

## 3. Trả lời hai câu hỏi kiến trúc

### Câu 1: Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và ở tầng nào?
- **Tầng xảy ra lỗi:** ranh giới giữa **CUDA Runtime (`libcudart` / `cudart64_*.dll` đi kèm wheel PyTorch)** và **NVIDIA GPU Driver (`libcuda` / `nvcuda.dll`)** — cụ thể là khi runtime gọi driver API để khởi tạo context.
- **Lỗi báo ra:** PyTorch ném `RuntimeError: The NVIDIA driver on your system is too old (found version ...)...` hoặc CUDA error `cudaErrorInsufficientDriver` (`CUDA driver version is insufficient for CUDA runtime version`), hoặc `torch.cuda.is_available()` trả `False` kèm cảnh báo driver quá cũ.
- **Lý do:** CUDA tuân theo tương thích ngược (driver mới chạy được runtime cũ hơn, như driver 591.86 / CUDA 13.1 chạy tốt wheel `cu126`), nhưng không tương thích xuôi khi vượt quá phiên bản driver hỗ trợ (trừ trường hợp có forward-compatibility package trên Linux datacenter, không áp dụng mặc định cho laptop/Windows).

### Câu 2: Một image/binary chỉ build cho `sm_90` chạy trên GPU của máy này sẽ ra sao?
- **GPU của máy này** là RTX 3050 Laptop GPU với compute capability **`8.6` (`sm_86`, Ampere)**, thấp hơn `sm_90` (Hopper).
- **Khi chạy binary chỉ compile SASS cho `sm_90` (không nhúng PTX tương thích ngược):**
  - Kernel GPU sẽ thất bại ngay lúc launch với lỗi **`CUDA error: no kernel image is available for execution on the device`** (`cudaErrorNoKernelImageForDevice`), trong PyTorch thường kèm thông báo GPU `sm_86` không tương thích với binary được build cho `sm_90`.
  - **Lý do:** mã máy SASS của `sm_90` (Hopper) chứa các tập lệnh/tính năng phần cứng mà nhân SM Ampere (`sm_86`) không hiểu và driver không thể JIT-compile ngược từ SASS đời cao về kiến trúc đời thấp hơn (ngay cả khi có PTX cho `compute_90`, driver cũng không hạ cấp lệnh mới về `sm_86`). Để chạy đa thế hệ, cần compile fatbinary kèm `sm_86` hoặc PTX của kiến trúc thấp hơn (ví dụ `compute_80`/`compute_86`).
