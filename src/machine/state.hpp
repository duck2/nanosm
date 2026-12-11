#pragma once

// What a piece of clocked state may hold: a plain value of a fixed size (integers, small
// structs, std::array, std::optional of those, fixed.hpp's Bounded). A payload with a
// std::vector, deque, map or string in it has no declared size and does not compile: Reg,
// Regs, Pipe, Fifo, Memory and a black box's output register check FixedPayload.

#include <type_traits>

namespace nanosm {

template <typename T>
concept FixedPayload = std::is_trivially_copyable_v<T>;

} // namespace nanosm
