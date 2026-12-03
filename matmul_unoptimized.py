"""
============================================================================
Perkalian Matriks GPU (C = A x B) - VERSI BELUM OPTIMAL (NAIVE)
Mata Kuliah: Komputasi GPU
============================================================================

Kelemahan utama pada versi ini (belum optimal):
1. Setiap thread membaca 2*N elemen langsung dari Global Memory yang
   memiliki latensi tinggi (~400-800 siklus clock).
2. Tidak memanfaatkan Shared Memory (on-chip), sehingga elemen yang sama
   dibaca berulang kali dari Global Memory oleh thread berbeda dalam block.
3. Tidak ada teknik tiling maupun data reuse di on-chip memory.

Cara menjalankan (default N = 1024, atau masukkan ukuran N lain):
  uv run matmul_unoptimized.py
  uv run matmul_unoptimized.py 2048
============================================================================
"""

import sys
import numpy as np
from numba import cuda, float32

BLOCK_SIZE = 32


@cuda.jit
def matmul_naive_kernel(A, B, C):
    """Kernel Naive: langsung membaca dari Global Memory di setiap iterasi."""
    row = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    col = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    N = A.shape[0]

    if row < N and col < N:
        acc = float32(0.0)
        # Bottleneck: 2 akses Global Memory per iterasi tanpa data reuse
        for k in range(N):
            acc += A[row, k] * B[k, col]
        C[row, col] = acc


def init_matrix(N: int, seed_offset: int) -> np.ndarray:
    """Inisialisasi matriks deterministik agar konsisten saat dibandingkan."""
    i = np.arange(N, dtype=np.int32)[:, None]
    j = np.arange(N, dtype=np.int32)[None, :]
    M = ((i * 13 + j * 7 + seed_offset) % 100).astype(np.float32) / np.float32(100.0)
    return np.ascontiguousarray(M)


def verify_sample(A: np.ndarray, B: np.ndarray, C_gpu: np.ndarray, N: int) -> bool:
    """Verifikasi cepat (spot-check 64 titik sampel terhadap perhitungan CPU)."""
    SAMPLES = 64
    step = (N // 8) if N > 8 else 1
    max_err = 0.0
    checked = 0

    for r in range(0, N, step):
        if checked >= SAMPLES:
            break
        for c in range(0, N, step):
            if checked >= SAMPLES:
                break
            ref = float(np.dot(A[r, :].astype(np.float64), B[:, c].astype(np.float64)))
            err = abs(np.float32(ref) - C_gpu[r, c])
            if err > max_err:
                max_err = float(err)
            checked += 1

    passed = max_err < 1e-2
    print(
        f"Verifikasi CPU ({checked} sampel): max_abs_error = {max_err:.6f} -> "
        f"{'LULUS' if passed else 'GAGAL'}"
    )
    return passed


def main() -> int:
    N = 1024
    if len(sys.argv) > 1:
        try:
            parsed = int(sys.argv[1])
            if parsed > 0:
                N = parsed
        except ValueError:
            pass

    if not cuda.is_available():
        print("Error: GPU CUDA tidak terdeteksi.", file=sys.stderr)
        return 1

    device = cuda.get_current_device()
    dev_name = device.name.decode("utf-8") if isinstance(device.name, bytes) else str(device.name)
    cc_major, cc_minor = device.compute_capability
    sm_count = getattr(device, "MULTIPROCESSOR_COUNT", "N/A")

    print("=== GPU MatMul: VERSI BELUM OPTIMAL (NAIVE - Numba CUDA) ===")
    print(f"Device GPU    : {dev_name} (Compute {cc_major}.{cc_minor}, {sm_count} SMs)")
    print(f"Ukuran Matriks: {N} x {N} (FP32)")

    # Alokasi & inisialisasi memori Host (CPU)
    h_A = init_matrix(N, 1)
    h_B = init_matrix(N, 2)

    # Salin data ke memori Device (GPU)
    d_A = cuda.to_device(h_A)
    d_B = cuda.to_device(h_B)
    d_C = cuda.device_array((N, N), dtype=np.float32)

    # Konfigurasi Grid & Block 2D
    threads_per_block = (BLOCK_SIZE, BLOCK_SIZE)
    blocks_per_grid = (
        (N + BLOCK_SIZE - 1) // BLOCK_SIZE,
        (N + BLOCK_SIZE - 1) // BLOCK_SIZE,
    )

    # Warm-up run agar overhead kompilasi JIT & inisialisasi CUDA tidak masuk pengukuran
    matmul_naive_kernel[blocks_per_grid, threads_per_block](d_A, d_B, d_C)
    cuda.synchronize()

    # Pengukuran waktu eksekusi kernel menggunakan CUDA Events
    RUNS = 5
    start = cuda.event()
    stop = cuda.event()

    start.record()
    for _ in range(RUNS):
        matmul_naive_kernel[blocks_per_grid, threads_per_block](d_A, d_B, d_C)
    stop.record()
    stop.synchronize()

    total_ms = cuda.event_elapsed_time(start, stop)
    avg_ms = total_ms / RUNS

    # Hitung performa dalam GFLOPS (2 * N^3 operasi floating-point)
    flops = 2.0 * float(N) * float(N) * float(N)
    gflops = (flops / (avg_ms / 1000.0)) / 1e9

    print(f"Waktu Rata-rata ({RUNS} run): {avg_ms:.3f} ms")
    print(f"Performa                : {gflops:.2f} GFLOPS")

    # Salin hasil kembali ke Host untuk verifikasi
    h_C = d_C.copy_to_host()
    verify_sample(h_A, h_B, h_C, N)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
