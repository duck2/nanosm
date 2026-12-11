#pragma once

#include <stdint.h>

namespace nanosm {

// How a two-dimensional tile sits in shared memory. This file is the one place a layout's
// address rule lives: the TMA (src/tma_descriptor.hpp tma_tile_address) and the tensor core
// (src/machine/tensor_core.cpp mma_a_address, mma_b_address) both address tiles through it.
//   dense      row after row, packed
//   swizzle64  whole rows `spacing` bytes apart, shuffled inside each 64-byte line
enum class TileLayout : uint8_t { dense = 0, swizzle64 = 1 };

// The swizzle64 row spacings: a power of two, 16 bytes or more.
inline bool valid_swizzle64_spacing(uint32_t spacing) {
    return spacing >= 16 && (spacing & (spacing - 1)) == 0;
}

// What a swizzle64 tile's base (and a tensor-core operand's row-0 line) must be a multiple of:
// the spacing, and 64.
inline uint32_t swizzle64_base_alignment(uint32_t spacing) {
    return spacing > 64 ? spacing : 64;
}

inline uint32_t dense_address(
    uint32_t base, uint32_t row, uint32_t position, uint32_t row_elements, uint32_t element_bytes) {
    return base + (row * row_elements + position) * element_bytes;
}

// The swizzle64 shuffle: `natural` is where a byte would sit unshuffled, the result is where it
// is stored. The row number is natural / spacing: the byte's own address, not a count from the
// tile's row 0, so a piece lands the same wherever its tile starts. A byte never leaves its
// 64-byte line, nor its row when the tile's base is aligned (swizzle64_base_alignment).
inline uint32_t swizzle64_shuffle(uint32_t natural, uint32_t spacing) {
    const uint32_t row = natural / spacing;
    const uint32_t rows_per_line = spacing >= 64 ? 1 : 64 / spacing;
    const uint32_t slots = (spacing >= 64 ? 64 : spacing) / 16;
    const uint32_t slot_flip = (row / rows_per_line) & (slots - 1);
    const uint32_t word_flip = (row / 4) & 3u;
    return natural ^ (slot_flip << 4) ^ (word_flip << 2);
}

// Byte `byte` of row `row` of a swizzle64 tile at `base` whose rows are `spacing` bytes apart.
inline uint32_t swizzle64_address(uint32_t base, uint32_t spacing, uint32_t row, uint32_t byte) {
    return swizzle64_shuffle(base + row * spacing + byte, spacing);
}

// ---- Tensor memory (tmem) ----

// A region's words per row: a power of two, 4 or more.
inline bool valid_tmem_row_words(uint32_t row_words) {
    return row_words >= 4 && (row_words & (row_words - 1)) == 0;
}

// Where tmem's logical word `logical` is stored, for a region whose rows are `row_words` words
// (word (r, c) of the region at pointer P is logical word P + r x row_words + c). The place
// depends on the logical address and the row length only. It puts an aligned 4 x 4 block, and
// any 16 neighbouring rows of one column, on 16 different fine banks (word w: bank w % 16).
inline uint64_t tmem_physical_word(uint64_t logical, uint32_t row_words) {
    const uint64_t row = logical / row_words;
    const uint64_t column = logical % row_words;
    return ((row / 4) * (row_words / 4) + column / 4) * 16 + 4 * (row % 4) + ((column % 4) ^ ((row / 4) % 4));
}

// The sanitizer's pointer rule (the machine addresses any pointer). The pointer's row is a
// multiple of 4, so a matmul's result blocks are whole 4 x 4 blocks and a transfer's sixteen
// rows are four whole bands of 4 rows. And the columns touched stay inside the pointer's row.
inline bool tmem_pointer_aligned(uint32_t pointer, uint32_t row_words, uint32_t columns) {
    return (pointer / row_words) % 4 == 0 && pointer % row_words + columns <= row_words;
}

} // namespace nanosm
