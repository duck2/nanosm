// The special-function unit's arithmetic: what ex2, rcp, lg2 and rsqrt give for one lane's
// word (src/machine/sfu.cpp). The unit's place in the machine -- its lanes a cycle, its
// latency, its black box -- is src/machine/arith.cpp.
#pragma once

#include <cstdint>

namespace nanosm {

// Each takes a single-precision word and gives one: integer arithmetic on the word's
// fields, no host floating point, so the same bits on every host. A subnormal input is a
// zero of its sign and no result is subnormal (one below 2^-126 is a zero), which is the
// machine's rule for every single-precision operation, so each is its instruction's
// result as it stands. A NaN result is 0x7fc00000.
uint32_t sfu_ex2(uint32_t word);   // 2^x
uint32_t sfu_rcp(uint32_t word);   // 1 / x
uint32_t sfu_lg2(uint32_t word);   // log2(x)
uint32_t sfu_rsqrt(uint32_t word); // 1 / sqrt(x)

} // namespace nanosm
