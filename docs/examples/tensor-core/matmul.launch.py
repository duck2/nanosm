"""C = A x B on the tensor core: A 32 x 16 fp16, B 16 x 64 fp16, C 32 x 64 fp32.

Run from emu2: python -B -m nanosm docs/examples/tensor-core/matmul.launch.py
"""

import argparse
import random
import struct
from pathlib import Path

from nanosm import Launch, tma_desc

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--trace", type=Path, help="Perfetto output (default: no trace)")
args = parser.parse_args()

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
M, N, K = 32, 64, 16
A, B, C = 0, 4096, 8192

# Multiples of 1/8 in [-2, 2): every product and every sum is exact in fp32, so the answer
# must equal plain arithmetic bit for bit.
rng = random.Random(1)
a = [[rng.randrange(-16, 16) / 8 for _ in range(K)] for _ in range(M)]
b = [[rng.randrange(-16, 16) / 8 for _ in range(N)] for _ in range(K)]
halves = lambda rows: struct.pack(f"<{sum(map(len, rows))}e", *(x for row in rows for x in row))

# B is K rows of N in global memory. The tensor core wants it as N rows of K, so the
# descriptor is transposed: dimension 0 (n, 64 long) becomes the stored rows, and each
# stored row holds the 16 k values, 32 bytes.
bdesc = tma_desc(base=B, dimensions=(N, K), tile=(N, K), element_bytes=2,
                 layout="swizzle64", transposed=True)

launch = Launch(kernel=HERE / "matmul.qtx", profile=ROOT / "profiles" / "nanosm-v0.json",
                args={"BDESC": bdesc, "A": A, "C": C})
launch.gmem.write(A, halves(a))
launch.gmem.write(B, halves(b))
launch.gmem.f32(C, [float("nan")] * (M * N))     # nothing unwritten passes

with launch.run(trace=args.trace) as result:
    got = result.gmem_f32(C, M * N)
    want = [sum(a[m][k] * b[k][n] for k in range(K)) for m in range(M) for n in range(N)]
    wrong = [(i // N, i % N, g, w) for i, (g, w) in enumerate(zip(got, want)) if g != w]
    assert not wrong, wrong[:8]
    print(f"matmul ok in {result.cycle} cycles")
    print(result.summary, end="")
