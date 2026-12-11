# The tensor core, tensor memory and the TMA

*Written by models from the code, and checked against it by other models. The pages a person wrote are `README.md` and `design.md`.*

The tensor core multiplies two tiles of fp16 in shared memory and adds the product into an
fp32 accumulator in tensor memory. The TMA copies tiles from global memory into shared
memory, in the layout the tensor core reads. The warps read and write accumulators with
`acc.ld` and `acc.st`, a row per lane. Sizes and delays are the profile's (`docs/profile.md`,
"Tensor core, tensor memory, TMA"). The code is `src/machine/tensor_core.cpp`,
`mma_numeric.cpp`, `tma.cpp`, and `src/layout.hpp` and `src/tma_descriptor.hpp`.

```
 global memory --tma.load--> shared memory --mma.async--> tensor memory --acc.ld--> registers
        |                        ^   (A, B: fp16)           (fp32)    <--acc.st--
        +--ldg--> registers --sts+
```

## One matmul

```
        mma.async.m32n64k8      [%acc], [%a, ABUF.row_bytes], [%b, BBUF.row_bytes]   ; acc += A B
        mma.async.init.m32n64k8 [%acc], [%a, ABUF.row_bytes], [%b, BBUF.row_bytes]   ; acc  = A B
```

`%acc`, `%a` and `%b` are uniform registers: a tensor-memory word address and two
shared-memory byte addresses. The two constants are row spacings. The shapes are the
profile's `mma.shapes` (the last two columns: "How long a matmul takes" below):

| shape | A | B, as stored | result | steps | port-B cycles |
|---|---|---|---|---:|---:|
| `m32n64k8` | 32 rows of 8 fp16 | 64 rows of 8 fp16 | 32 rows of 64 fp32 (2,048 words) | 128 | 136 |
| `m64n64k8` | 64 rows of 8 fp16 | 64 rows of 8 fp16 | 64 rows of 64 fp32 (4,096 words) | 256 | 272 |

**The operands.** A and B are both rows of k, the only element type is fp16, and one row
of a k = 8 command is one 16-byte piece. Row m of A holds A[m][0..7]. Row n of B holds
column n of the B in C = A x B: B[0..7][n]. So in shared memory B is stored the other way
round from the usual row-major matrix. The TMA can turn it ("By the TMA" below). The
matmul computes

```
 acc[m][n] (+)= sum over k of A_row_m[k] x B_row_n[k]
```

- **The address** names the operand's 16-byte piece in its row 0. Element (row, k) is at
  that address + row x spacing + 2k, then shuffled by the layout ("The swizzle64 layout"
  below). A command reads 8 of k. For a tile with more, issue one command per 8. Each
  command's operands are 16 bytes after the last one's: `uaddi %a, %a, 16`.
- **The spacing** is the bytes from one stored row to the next: the tile's row bytes. It is
  an instruction constant, a power of two from 16 to 1024. If you leave it out, as in
  `[%a]`, it is 16.
- **Alignment.** The address must be a multiple of 16, and every byte read must be in shared
  memory, or the machine stops with `PANIC ... MMA operand alignment or footprint is
  outside shmem`. The sanitizer also wants row 0 to start (the address rounded down to the
  spacing) on a multiple of the spacing and of 64, with the piece inside the row.
- **The spacing must be the writer's.** If a TMA load wrote the tile with another row
  spacing, the sanitizer stops the run: `row spacing mismatch`. A tile written with `sts`
  is not checked: a wrong layout just gives wrong numbers.

**The result.** It is m rows of n fp32 words at `%acc`, rows n words apart. An
`mma.async.init` treats the accumulator as zero. Without `.init`, the command reads the
accumulator and adds to it.

**The arithmetic** (`mma.numeric_model` `fp16_raw_window25_rz_v1`, `src/machine/mma_numeric.cpp`).
The core works in steps. Each step fuses 8 products with one accumulator word:

1. Each fp16 x fp16 product is exact.
2. The largest exponent among the nonzero terms (each product, and the accumulator) sets a
   window. A product's exponent is the sum of its two operands' exponents, before the
   product is normalised: 1.5 x 1.5 counts as 2^0, though it is 2.25. Every term is cut to a multiple of 2^(that exponent - 25), toward zero. A term
   below that is dropped.
3. The cut terms are summed exactly as integers. The sum is cut to fp32, toward zero, not
   rounded.
4. Only the fp32 word is kept between steps. A k = 16 product is two steps, cut twice.
5. A NaN result is always `0x7fffffff`. A NaN input, inf x 0 and inf - inf give it. A zero
   result is +0, also when a negative sum is cut to zero. Subnormals are used as they
   are, fp16 on the way in and fp32 in the accumulator.

Measured by running the example kernel below on chosen inputs:

| dot product | tensor core | rounded to fp32 | exact |
|---|---|---|---|
| 1 x 1 + 3 x (2^-12 x 2^-13) | 1.0 | 1.0000001 | 1.000000089 |
| -1 x 1 + 3 x (2^-12 x -2^-13) | -1.0 | -1.0000001 | -1.000000089 |
| 1 x 1 + 7 x (2^-13 x 2^-13) | 1.0 | 1.0000001 | 1.000000104 |
| 2^-24 x 1 (an fp16 subnormal) | 5.96e-8 | 5.96e-8 | 5.96e-8 |
| 1.5 x 1.5 - 1.5 x 1.5 + 2^-12 x 2^-13 | 2^-25 | 2^-25 | 2^-25 (a window set by 2.25's own exponent would drop it) |
| inf x 0 | `0x7fffffff` | nan | |

So a check needs a tolerance unless every sum is exact, as in the example below, or it
uses the rule itself: `kernels/fa.launch.py` restates it in Python (`mma_group`).

## Tensor memory and the accumulator transfers

Tensor memory has 8,192 fp32 words (`tmem.fine_banks` x `tmem.words_per_fine_bank`). It is
the kernel's, like shared memory. Declare the accumulators and qtxc places them
(`docs/qtx.md`, "Memory"):

```
.tmem  ACC, rows=32, cols=64       ; one m32n64 result: 2,048 words; ACC.row_words is 64
```

Four m32n64 results fit, or two m64n64. An instruction sees only a word address in a
uniform register.

```
        acc.ld.v8  %c0, [%p, ACC.row_words]   ; lane l: %c0..%c7 = words %p + l x 64 + 0..7
        acc.st.v8  [%p, ACC.row_words], %c0   ; lane l: words %p + l x 64 + 0..7 = %c0..%c7
        acc.ld     %x,  [%p, ACC.row_words]   ; lane l: %x = word %p + l x 64
```

```
            column: %p+0  %p+1  ...  %p+7
 row 0      lane 0:  %c0   %c1   ...  %c7
 row 1      lane 1:  %c0   %c1   ...  %c7
 ...
 row 15     lane 15: %c0   %c1   ...  %c7
```

- The constant is the words per row: a power of two, 4 or more. It must be the writer's:
  a matmul's result has rows of n words. Reading it with another number is a sanitizer
  `PANIC` (`row spacing mismatch`), because where a word is stored depends on the row
  length (`src/layout.hpp`).
- One instruction moves 16 rows. Rows 16 .. 31 of an m32 result are at `%p + 16 x
  ACC.row_words`.
- The pointer's row (`%p` / words per row) must be a multiple of 4, and the columns must
  stay inside the row. Breaking either is a sanitizer `PANIC`.
- The machine has one `acc.ld` engine and one `acc.st` engine. Each moves one column of 16
  words a cycle. An `acc.ld.v8` holds its engine for 8 cycles; an `acc.st.v8` holds its
  own until its last column is in tensor memory, 12. In the example, an
  `acc.ld.v8` issued at cycle 1367 read tensor memory at 1373 .. 1380. Its depbar came
  down at 1384, and the `stg.v8` that reads its registers issued at 1387.

## Order and waiting

A matmul runs while the warps go on. Two things tell a kernel where it is:

- **`mma.commit [%bar]`.** This is one arrival on the barrier `%bar`. The tensor core makes
  it once every command queued before the commit has finished, its results in tensor
  memory included. There is one queue for the whole machine, so that means every warp's
  commands that reached the tensor core before the commit did, and no later one. Declare the barrier `expect 1`, wait on it with `mbar.try_wait`, and keep the
  parity yourself (`docs/qtx.md`, "Barriers and the engines"). It is also the only sign
  that a matmul has read its operand tiles: an `mma.async` sets no depbar, and `wait` and
  `halt` do not wait for it. A run ends only once the tensor core has finished.
- **The queue.** It holds `mma.queue_commands` (2) entries, and a commit takes one too. A
  command leaves the queue when its last result is in tensor memory. A warp that issues
  into a full queue waits at issue.

| while a matmul is queued or running | allowed? |
|---|---|
| more matmuls into the same accumulator | yes, in the order they were issued. From two warps that is whichever issued first, and a barrier must decide it: an `.init` that lands behind another warp's accumulate wipes it, with no message |
| `lds` of its operand tiles | yes |
| `sts`, a TMA load or an atomic into its operand tiles | no, until its commit's barrier has completed |
| `acc.ld` or `acc.st` of any word of its result | no, until its commit's barrier has completed |
| `acc.ld` / `acc.st` of other accumulators, TMA loads into other buffers | yes (`kernels/fa32.qtx` does both) |

For this rule the sanitizer takes an operand to be whole rows: every byte from the first row
a command reads to the last, the pieces of those rows it does not read included. A store by
another warp into a neighbouring piece of the same rows stops the run as a race. Keep what
is written meanwhile in a tile of its own.

The sanitizer stops a run that breaks a "no" while the matmul is still at it: `acc.ld`
before the wait gives `accumulator transfer ... races accepted MMA work ... wait on the
mma.commit mbar phase first`. It looks at the machine, not at the barrier: an `acc.ld`
issued late enough without the wait passes when the last results happen to have
landed. The commit's barrier is the only thing that says they have.

What the matmul reads must have landed before it is issued, and qtxc does not order this
for you. Within one warp, write `fence.sh` between an `sts` into an operand and the
`mma.async`, and `wait` between an `acc.st` into the accumulator and the `mma.async`.
The same `fence.sh` goes between an `mbar.init` and a TMA instruction or `mma.commit` that
uses that barrier. Without them the sanitizer stops with `missing fence.sh` or `tmem
race`, but only when a store is still on its way as the command reaches its engine, three
cycles after it issues: a few instructions or a barrier wait in between and the run
passes, until the timing changes. Between warps, the writing warp does `mbar.arrive` and
the issuing warp waits on that barrier: qtxc makes an `mbar.arrive` or an
`mbar.arrive.expect_tx` wait for the warp's own `sts`, `stg` and `acc.st`, and for its
`ldg` and `acc.ld` still to land; one written `.relaxed` waits for none of them, neither the
stores nor the loads. Without the
barrier, a store that lands after the matmul has read the tile gives wrong numbers and
no message (`docs/qtx.md`, "Handing memory over").

**How long a matmul takes.** The core does one step of `mma.core_m` x `core_n` x `core_k`
= 4 x 4 x 8 a cycle: 128 multiply-adds. A command walks its steps like this: for each 8
of k, for each block of 4 rows of A, every block of 4 columns of B. Each step reads its
operands on port B, one bank round a cycle. A step that starts a new A block reads 16
words of A and 16 of B, which takes two rounds. Every other step reads only B, in one
round.

```
 m32n64k8:  (32 / 4) x (64 / 4) x (8 / 8) = 128 steps
            8 A blocks x 1 extra round each  =   8
            port B busy                       136 cycles
```

From a step's last round, its result is in tensor memory 2 + 2 + 8 + 2 = 14 cycles later.
That is `shmem.port_a_depth` + `shmem.read_latency_cycles` + `mma.result_latency_cycles` +
`tmem.port_depth`. The next command's steps start as soon as the previous command's last
step has been granted. A commit between two commands is different: the command behind an
`mma.commit` starts only when the commit has left the queue, which is when the results before
it are in tensor memory, so each commit costs the tensor core about 20 idle cycles. Commit
after a batch of commands, not after each. Measured in the example, two `m32n64k8` commands:

```
 1036  mma.async.init issued (the second command at 1045)
 1040  first step's first round; first result in tensor memory at 1055
 1175  first command's last round        1177  its operands read
 1176  second command's first round      1189  first command's last result; it leaves the queue
 1190  mma.commit issues (it had waited for that place in the queue)
 1311  second command's last round       1313  its operands read
 1325  last result in tensor memory      1326  the commit's arrival (7 cycles in the barrier engine)
 1334  the waiting warp wakes            1367  first acc.ld.v8
```

## Operands into shared memory

### The swizzle64 layout

The tensor core reads in the profile's `mma.layout`: `swizzle64` in `nanosm-v0`. (`dense`
is a baseline that reads the operands as plain packed tiles.) A swizzle64 tile keeps each
stored row whole, `spacing` bytes long. Inside each 64-byte line, 16-byte pieces and 4-byte
words are moved by the row number. The row number is taken from the address itself, not
counted from the tile's start:

```
 natural = where the byte would be without the shuffle       R = natural / spacing
 slot    = (R / max(1, 64 / spacing)) & (min(spacing, 64) / 16 - 1)
 word    = (R / 4) & 3
 stored  = natural XOR (slot << 4) XOR (word << 2)
```

| spacing | the 16-byte piece's slot is XORed with | the word in the piece with |
|---|---|---|
| 16 | (nothing: one piece per row) | (R / 4) & 3 |
| 32 | (R / 2) & 1 | (R / 4) & 3 |
| 64 and more | R & 3 | (R / 4) & 3 |

A picture for spacing 32, the example's A and B: 16 fp16 a row, piece P0 holding k 0..7
and P1 holding k 8..15. Two rows share a line:

```
 line   slot 0     slot 1     slot 2     slot 3
  0     row0 P0    row0 P1    row1 P0    row1 P1
  1     row2 P1    row2 P0    row3 P1    row3 P0     (R / 2) & 1 = 1: pieces swapped
  2     row4 P0    row4 P1    row5 P0    row5 P1     and in rows 4..7 the words of a
  3     row6 P1    row6 P0    row7 P1    row7 P0     piece are swapped 0<->1, 2<->3
```

The pattern repeats every 16 rows. It puts the same piece of any 4 neighbouring rows on 16
different banks, so a step's B is one round. It also puts the same word of any 16
neighbouring rows on 16 different banks, so a store of one column by 16 lanes is one
round. Because R comes from the address, a tile can start at any row and still line up.
But a kernel that counts R from the tile's row 0 is right only if the tile starts on a
multiple of 16 rows: declare it with `align=16 * NAME.row_bytes`, as `kernels/fa32.qtx`
does.

### By the TMA

A TMA descriptor is a `.param desc` argument. The launch script builds it with
`tma_desc(...)` (`nanosm/launch.py`, `src/tma_descriptor.hpp`).

| argument | what it is |
|---|---|
| `base` | the global byte address of element (0, 0, 0, 0) |
| `dimensions` | d0 .. d3 in elements; d0 is the contiguous one |
| `strides` | s1 .. s3 in elements (default: packed) |
| `tile` | `(length, rows)`: rows of `length` elements along d0 |
| `element_bytes` | 1, 2 or 4 (swizzle64: 2 or 4) |
| `row_dimension` | which of d1 .. d3 the rows step along (default 1) |
| `layout` | `"dense"` (row after row) or `"swizzle64"` |
| `transposed` | swizzle64 only: position x along d0 becomes stored row x |

A swizzle64 tile's stored row is `length x element_bytes` bytes, or `rows x element_bytes`
when transposed. It must be a power of two, 16 or more. That is the spacing the matmul
names. A transposed tile turns a row-major K x N matrix B into the N rows of K the tensor
core wants. `kernels/fa.launch.py` does this for V.

```
        mbar.arrive.expect_tx [%landed], BBUF.bytes          ; one arrival, and the tile's bytes to come
        tma.load.2d [%bbuf], [BDESC, %coord0], [%landed]     ; %coord0, %coord1: a .ureg group
```

- The coordinates are elements, one uniform register per dimension, from `%coord0` on.
  They say where the tile starts in the tensor. An element outside the tensor is loaded
  as zero.
- When the whole tile has landed, the TMA takes its bytes (length x rows x element bytes)
  off the barrier.
- The buffer is a multiple of 64 bytes, and of the spacing when that is above 64. The
  barrier is a multiple of 8. Otherwise the sanitizer stops the run. qtxc places a
  `.shmem` tile on a multiple of its row and of 64 bytes. That meets both rules when the
  declared row is the stored row.

For a 3D tensor such as multi-head `V[H, K, D]` (`H = 2`, `K = 128`, `D = 128`, fp16,
packed), declare a three-register `.ureg` group and pass its first register to
`tma.load.3d`. With the default `row_dimension=1`, `transposed=True` transposes only the
2D tile cut along `(d0, d1)` (`D` and `K`) into 64 stored rows of `D` by 64 `K`; `d2`
is the head index and only chooses which `K x D` slice the tile is cut from
(`src/tma_descriptor.hpp`, `src/timing.hpp` `tma_operand_rounds`):

```python
vdesc = tma_desc(base=V, dimensions=(128, 128, 2), tile=(64, 64), element_bytes=2,
                 layout="swizzle64", transposed=True)  # d0=D, d1=K, d2=head
```

```
.shmem VBUF, rows=64, cols=64, elem=2
.ureg  %vc<3>                                    ; %vc0=d0 (D), %vc1=d1 (K), %vc2=d2 (head)
        umov  %vc0, 64                           ; channels 64..127 along d0
        umov  %vc1, 64                           ; rows 64..127 along d1
        umov  %vc2, 1                            ; head 1 along d2
        mbar.arrive.expect_tx [%landed], VBUF.bytes
        tma.load.3d [%vbuf], [VDESC, %vc0], [%landed]
```

### By the warps

To build an operand in registers (a converted tile, FlashAttention's P), store it with
`sts` at the shuffled addresses. In the example each lane writes one 32-byte row of A, 8
words. Lane l's row starts unshuffled at `ABUF + 32 l`, so R = (ABUF + 32 l) / 32. For
spacing 32 the XOR is `flip = ((R & 2) << 3) | (R & 12)`. Word j goes to
`(ABUF + 32 l) XOR flip XOR 4 j`. With ABUF at 0 (the assembly's `at=0`):

| lane | unshuffled row start | flip | words 0 .. 7 go to |
|---:|---:|---:|---|
| 0 | 0 | 0 | 0 4 8 12 16 20 24 28 |
| 2 | 64 | 16 | 80 84 88 92 64 68 72 76 |
| 4 | 128 | 4 | 132 128 140 136 148 144 156 152 |
| 8 | 256 | 8 | 264 268 256 260 280 284 272 276 |
| 15 | 480 | 28 | 508 504 500 496 492 488 484 480 |

Row l + 16 has the same flip, 512 bytes on. Each of the example's 16 `sts` is one bank
round. Stored without the XOR, each took 8 rounds, and 1,789 of the 2,048 results were
wrong, with no `PANIC`.

## A complete kernel

C = A x B, with A 32 x 16 fp16, B 16 x 64 fp16 and C 32 x 64 fp32, all row-major in global
memory. B comes in by the TMA, transposed. The warp writes A itself. Two `m32n64k8`
commands cover k = 0..7 and k = 8..15. The runnable copy is
`docs/examples/tensor-core/matmul.qtx` with `matmul.launch.py`. Here the repeated
`xori` and `sts` lines are shortened to `...`.

```
.warps 1
.param desc BDESC            ; B, transposed by the TMA: 64 stored rows of 16 fp16
.param ptr  A
.param ptr  C
.mbar  B_LANDED, expect 1
.mbar  DONE,     expect 1
.shmem ABUF, rows=32, cols=16, elem=2   ; row m: A[m][0..15], 32 bytes
.shmem BBUF, rows=64, cols=16, elem=2   ; row n: B[0..15][n], 32 bytes
.tmem  ACC,  rows=32, cols=64
.reg   %a<8>, %c<8>, %d<8>
.ureg  %coord<2>

        umov  %landed, B_LANDED
        umov  %bbuf, BBUF
        umov  %coord0, 0
        umov  %coord1, 0
        mbar.arrive.expect_tx [%landed], BBUF.bytes
        tma.load.2d [%bbuf], [BDESC, %coord0], [%landed]

        sread %lane, LANE_ID             ; A: lane l loads rows l and l + 16
        shli  %row, %lane, 5             ; 32 bytes a row
        ld.param.u32 %src, [A]
        add   %src, %src, %row
        ldg.v8 %a0, [%src]
        addi  %dst, %row, ABUF           ; unshuffled address of row l
        shri  %r, %dst, 5                ; R
        andi  %slot, %r, 2               ; (R >> 1) & 1, at bit 1
        shli  %slot, %slot, 3            ;   ... moved to bit 4
        andi  %word, %r, 12              ; (R >> 2) & 3, at bits 2-3 already
        or    %flip, %slot, %word
        xor   %w0, %dst, %flip
        xori  %w1, %w0, 4
        ...                              ; %w2 .. %w6: XOR 8, 12, 16, 20, 24
        xori  %w7, %w0, 28
        sts   [%w0], %a0
        ...                              ; %w1 .. %w6 with %a1 .. %a6
        sts   [%w7], %a7
        ldg.v8 %a0, [%src + 512]         ; row l + 16
        sts   [%w0 + 512], %a0
        ...
        sts   [%w7 + 512], %a7
        fence.sh                         ; the stores reach shared memory first

B_WAIT: mbar.try_wait p1, [%landed], 0
@!p1    bra.uni B_WAIT

        umov  %acc, ACC
        umov  %ap, ABUF
        umov  %bp, BBUF
        umov  %done, DONE
        mma.async.init.m32n64k8 [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
        uaddi %ap, %ap, 16               ; k = 8..15: the second piece of each row
        uaddi %bp, %bp, 16
        mma.async.m32n64k8 [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
        mma.commit [%done]
DONE_WAIT:
        mbar.try_wait p1, [%done], 0
@!p1    bra.uni DONE_WAIT

        ld.param.u32 %out, [C]           ; lane l writes rows l and l + 16 of C
        shli  %orow, %lane, 8            ; 256 bytes a row of C
        add   %out, %out, %orow
        umov  %top, ACC
        uaddi %bottom, %top, 16 * ACC.row_words
        uaddi %end, %top, ACC.row_words
OUT:    acc.ld.v8 %c0, [%top, ACC.row_words]
        acc.ld.v8 %d0, [%bottom, ACC.row_words]
        uaddi %top, %top, 8
        uaddi %bottom, %bottom, 8
        usetp.lt.u32 p2, %top, %end
        stg.v8 [%out], %c0               ; eight columns: one sector
        stg.v8 [%out + 16 * 256], %d0
        addi  %out, %out, 32
@p2     bra.uni OUT
        halt
```

The launch script, without its imports, paths and argument parsing:

```python
M, N, K = 32, 64, 16
A, B, C = 0, 4096, 8192
rng = random.Random(1)                          # multiples of 1/8: every sum is exact
a = [[rng.randrange(-16, 16) / 8 for _ in range(K)] for _ in range(M)]
b = [[rng.randrange(-16, 16) / 8 for _ in range(N)] for _ in range(K)]
halves = lambda rows: struct.pack(f"<{sum(map(len, rows))}e", *(x for row in rows for x in row))
bdesc = tma_desc(base=B, dimensions=(N, K), tile=(N, K), element_bytes=2,
                 layout="swizzle64", transposed=True)    # stored rows: 64 n of 16 k
launch = Launch(kernel=HERE / "matmul.qtx", profile=ROOT / "profiles" / "nanosm-v0.json",
                args={"BDESC": bdesc, "A": A, "C": C})
launch.gmem.write(A, halves(a))
launch.gmem.write(B, halves(b))
launch.gmem.f32(C, [float("nan")] * (M * N))     # nothing unwritten passes
with launch.run() as result:
    got = result.gmem_f32(C, M * N)
    want = [sum(a[m][k] * b[k][n] for k in range(K)) for m in range(M) for n in range(N)]
    assert got == want
    print(f"matmul ok in {result.cycle} cycles")
```

```
$ python -B -m nanosm docs/examples/tensor-core/matmul.launch.py
matmul ok in 3557 cycles
...                                  (the run summary; its tensor-core line:)
mma: commands=2 input_steps=256 result_steps=256 shmem_rounds=272 a_block_reads=16 recurrence_stalls=0
```

Of the 3,557 cycles, the tensor core is busy from 1040 to 1325. Before that, B's 2 KiB and
A's 1 KiB come in over the bus: B had landed by cycle 1017. After it, C's 8 KiB
goes out, and the warp halts at 3556. The bus moves 4 bytes a cycle (`docs/profile.md`).
