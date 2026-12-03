"""
============================================================================
Perkalian Matriks GPU (C = A x B) - VERSI SUDAH DIOPTIMALKAN (TILED SHARED MEMORY)
Mata Kuliah: Komputasi GPU (Python + Numba CUDA)
============================================================================

Teknik optimasi GPU yang diterapkan pada versi ini:
1. Shared Memory Tiling (cuda.shared.array): Matriks dibagi menjadi blok/tile
   berukuran TILE_SIZE x TILE_SIZE dan dimuat ke Shared Memory (on-chip).
   Setiap elemen dipakai ulang oleh TILE_SIZE thread, sehingga akses ke
   Global Memory berkurang hingga 32x lipat.
2. Memory Coalescing: Thread dalam satu warp (threadIdx.x berurutan) membaca
   alamat memori yang bersebelahan saat memuat tile dari Global Memory.
3. Penghindaran Bank Conflict: Padding (+1) pada kolom Shared Memory
   (TILE_SIZE, TILE_SIZE + 1) untuk mencegah shared memory bank conflict.
4. Register Accumulation: Hasil sementara diakumulasikan di register lokal
   sebelum ditulis satu kali ke Global Memory.

Cara menjalankan (default N = 1024, atau masukkan ukuran N lain):
  uv run matmul_optimized.py
  uv run matmul_optimized.py 2048
============================================================================
"""

import sys
import numpy as np
from numba import cuda, float32

TILE_SIZE = 32
TILE_SIZE_PADDED = TILE_SIZE + 1


@cuda.jit
def matmul_tiled_kernel(A, B, C):
    """Kernel Optimal: Tiled Shared Memory + Coalescing + Bank-Conflict Padding."""
    # Shared Memory on-chip dengan padding +1 untuk menghindari bank conflict
    As = cuda.shared.array(shape=(TILE_SIZE, TILE_SIZE_PADDED), dtype=float32)
    Bs = cuda.shared.array(shape=(TILE_SIZE, TILE_SIZE_PADDED), dtype=float32)

    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    row = cuda.blockIdx.y * TILE_SIZE + ty
    col = cuda.blockIdx.x * TILE_SIZE + tx

    N = A.shape[0]
    acc = float32(0.0)
    num_tiles = (N + TILE_SIZE - 1) // TILE_SIZE

    for t in range(num_tiles):
        tiled_col = t * TILE_SIZE + tx
        tiled_row = t * TILE_SIZE + ty

        # Muat 1 tile dari matriks A & B secara coalesced ke Shared Memory
        if row < N and tiled_col < N:
            As[ty, tx] = A[row, tiled_col]
        else:
            As[ty, tx] = float32(0.0)

        if tiled_row < N and col < N:
            Bs[ty, tx] = B[tiled_row, col]
        else:
            Bs[ty, tx] = float32(0.0)

        # Sinkronisasi: pastikan seluruh tile selesai dimuat sebelum dihitung
        cuda.syncthreads()

        # Hitung dot-product parsial langsung dari Shared Memory berkecepatan tinggi
        for k in range(TILE_SIZE):
            acc += As[ty, k] * Bs[k, tx]

        # Sinkronisasi: pastikan semua thread selesai membaca sebelum tile berikutnya dimuat
        cuda.syncthreads()

    if row < N and col < N:
        C[row, col] = acc


def init_matrix(N: int, seed_offset: int) -> np.ndarray:
    """Inisialisasi matriks deterministik (identik dengan versi belum optimal)."""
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

    print("=== GPU MatMul: VERSI OPTIMAL (TILED SHARED MEMORY - Numba CUDA) ===")
    print(f"Device GPU    : {dev_name} (Compute {cc_major}.{cc_minor}, {sm_count} SMs)")
    print(f"Ukuran Matriks: {N} x {N} (FP32, Tile {TILE_SIZE}x{TILE_SIZE})")

    # Alokasi & inisialisasi memori Host (CPU)
    h_A = init_matrix(N, 1)
    h_B = init_matrix(N, 2)

    # Salin data ke memori Device (GPU)
    d_A = cuda.to_device(h_A)
    d_B = cuda.to_device(h_B)
    d_C = cuda.device_array((N, N), dtype=np.float32)

    # Konfigurasi Grid & Block 2D sesuai TILE_SIZE
    threads_per_block = (TILE_SIZE, TILE_SIZE)
    blocks_per_grid = (
        (N + TILE_SIZE - 1) // TILE_SIZE,
        (N + TILE_SIZE - 1) // TILE_SIZE,
    )

    # Warm-up run agar overhead kompilasi JIT & inisialisasi CUDA tidak masuk pengukuran
    matmul_tiled_kernel[blocks_per_grid, threads_per_block](d_A, d_B, d_C)
    cuda.synchronize()

    # Pengukuran waktu eksekusi kernel menggunakan CUDA Events
    RUNS = 5
    start = cuda.event()
    stop = cuda.event()

    start.record()
    for _ in range(RUNS):
        matmul_tiled_kernel[blocks_per_grid, threads_per_block](d_A, d_B, d_C)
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
