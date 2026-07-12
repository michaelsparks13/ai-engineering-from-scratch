"""CPU vs GPU matmul benchmark — Phase 0, Lesson 3, adapted for Apple Silicon (MPS).

The course version uses torch.cuda; on a Mac the GPU backend is MPS
(Metal Performance Shaders). Same idea, different device string and
synchronize call.
"""

import time

import torch

SIZE = 5000

a_cpu = torch.randn(SIZE, SIZE)
b_cpu = torch.randn(SIZE, SIZE)

start = time.time()
c_cpu = a_cpu @ b_cpu
cpu_time = time.time() - start
print(f"CPU: {cpu_time:.3f}s")

if torch.backends.mps.is_available():
    a_gpu = a_cpu.to("mps")
    b_gpu = b_cpu.to("mps")

    # Warmup: the first MPS op includes one-time shader compilation,
    # which would unfairly inflate the timed run.
    _ = a_gpu @ b_gpu
    torch.mps.synchronize()

    # GPU ops run async; synchronize before/after so we time the work,
    # not just the kernel launch.
    start = time.time()
    c_gpu = a_gpu @ b_gpu
    torch.mps.synchronize()
    gpu_time = time.time() - start
    print(f"GPU (MPS): {gpu_time:.3f}s")
    print(f"Speedup: {cpu_time / gpu_time:.1f}x")

    # Sanity check: same math on both devices (fp accumulation differs
    # slightly between backends, hence the loose tolerance).
    max_diff = (c_gpu.cpu() - c_cpu).abs().max().item()
    print(f"Max CPU/GPU difference: {max_diff:.4f}")
else:
    print("MPS not available — CPU only.")
