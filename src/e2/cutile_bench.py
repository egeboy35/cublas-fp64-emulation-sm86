# E2: cuTile Python on sm_86 (RTX 3070 Laptop). FP16 GEMM vs cuBLAS (cupy.matmul), row softmax vs CuPy.
# The tileiras compiler is taken from CUDA_HOME, so the same script is run once with CUDA 13.3 and once with 13.5.
import os, sys, time, shutil, subprocess
import numpy as np
import cupy as cp
import cuda.tile as ct

CI = ct.Constant[int]
TAG = sys.argv[1] if len(sys.argv) > 1 else "?"

@ct.kernel
def matmul(A, B, C, tm: CI, tn: CI, tk: CI):
    bm = ct.bid(0)
    bn = ct.bid(1)
    nk = ct.num_tiles(A, axis=1, shape=(tm, tk))
    acc = ct.full((tm, tn), 0.0, dtype=ct.float32)
    for k in range(nk):
        a = ct.load(A, index=(bm, k), shape=(tm, tk))
        b = ct.load(B, index=(k, bn), shape=(tk, tn))
        acc = ct.mma(a, b, acc)
    ct.store(C, index=(bm, bn), tile=ct.astype(acc, C.dtype))

@ct.kernel
def softmax(X, Y, tn: CI):
    r = ct.bid(0)
    x = ct.astype(ct.load(X, index=(r, 0), shape=(1, tn)), ct.float32)
    m = ct.max(x, axis=1, keepdims=True)
    e = ct.exp(x - m)
    s = ct.sum(e, axis=1, keepdims=True)
    ct.store(Y, index=(r, 0), tile=ct.astype(e / s, Y.dtype))

HOST_US = {}

def bench(fn, reps=20, rounds=7):
    # GPU time per call from `reps` back-to-back launches between two events (host launch cost overlaps
    # with GPU work); median over `rounds`. Host-side launch cost is measured separately.
    for _ in range(3):
        fn()
    cp.cuda.Device().synchronize()
    s, e, ts = cp.cuda.Event(), cp.cuda.Event(), []
    for _ in range(rounds):
        s.record()
        for _ in range(reps):
            fn()
        e.record(); e.synchronize()
        ts.append(cp.cuda.get_elapsed_time(s, e) / reps)
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    HOST_US["last"] = (time.perf_counter() - t0) / reps * 1e6
    cp.cuda.Device().synchronize()
    ts.sort()
    return ts[len(ts) // 2]

def main():
    tileiras = shutil.which("tileiras")
    ver = subprocess.run([tileiras, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1] if tileiras else "none"
    dev = cp.cuda.Device()
    print(f"# tag={TAG} tileiras={tileiras} ({ver}) cc={dev.compute_capability} CUDA_HOME={os.environ.get('CUDA_HOME')}")
    stream = cp.cuda.get_current_stream()
    print("kernel,n,config,first_call_s,median_ms,tflops_or_gbps,vs_baseline,max_rel_err,host_launch_us")
    for n in (2048, 4096):
        rng = cp.random.default_rng(0)
        A = rng.standard_normal((n, n), dtype=cp.float32).astype(cp.float16)
        B = rng.standard_normal((n, n), dtype=cp.float32).astype(cp.float16)
        ref = cp.matmul(A.astype(cp.float32), B.astype(cp.float32))
        t_cublas = bench(lambda: cp.matmul(A, B))
        tf = 2 * n ** 3 / (t_cublas * 1e9)
        print(f"gemm_fp16,{n},cublas(cupy.matmul),,{t_cublas:.3f},{tf:.2f},1.00,,{HOST_US['last']:.0f}")
        for (tm, tn, tk) in [(64, 64, 32), (128, 64, 32), (128, 128, 32), (128, 128, 64), (128, 256, 64)]:
            C = cp.empty((n, n), dtype=cp.float16)
            grid = (n // tm, n // tn, 1)
            go = lambda: ct.launch(stream, grid, matmul, (A, B, C, tm, tn, tk))
            try:
                t0 = time.time(); go(); cp.cuda.Device().synchronize(); first = time.time() - t0
                t = bench(go)
                err = float(cp.max(cp.abs(C.astype(cp.float32) - ref)) / cp.max(cp.abs(ref)))
                print(f"gemm_fp16,{n},cutile {tm}x{tn}x{tk},{first:.2f},{t:.3f},{2 * n ** 3 / (t * 1e9):.2f},{t_cublas / t:.2f},{err:.2e},{HOST_US['last']:.0f}")
            except Exception as ex:
                print(f"gemm_fp16,{n},cutile {tm}x{tn}x{tk},FAIL,{type(ex).__name__}: {str(ex)[:160]}")
            sys.stdout.flush()
    for (rows, cols) in [(16384, 1024), (4096, 4096)]:
        X = cp.random.default_rng(1).standard_normal((rows, cols), dtype=cp.float32).astype(cp.float16)
        def cupy_softmax():
            x = X.astype(cp.float32); e = cp.exp(x - x.max(axis=1, keepdims=True)); return (e / e.sum(axis=1, keepdims=True)).astype(cp.float16)
        t_cp = bench(cupy_softmax)
        refs = cupy_softmax().astype(cp.float32)
        gb = 2 * rows * cols * 2 / 1e9
        print(f"softmax_fp16,{rows}x{cols},cupy (multi-kernel),,{t_cp:.3f},{gb / (t_cp / 1e3):.1f},1.00,,{HOST_US['last']:.0f}")
        Y = cp.empty_like(X)
        go = lambda: ct.launch(stream, (rows, 1, 1), softmax, (X, Y, cols))
        try:
            t0 = time.time(); go(); cp.cuda.Device().synchronize(); first = time.time() - t0
            t = bench(go)
            err = float(cp.max(cp.abs(Y.astype(cp.float32) - refs)))
            print(f"softmax_fp16,{rows}x{cols},cutile row-per-block,{first:.2f},{t:.3f},{gb / (t / 1e3):.1f},{t_cp / t:.2f},{err:.2e},{HOST_US['last']:.0f}")
        except Exception as ex:
            print(f"softmax_fp16,{rows}x{cols},cutile,FAIL,{type(ex).__name__}: {str(ex)[:160]}")
        sys.stdout.flush()

main()
