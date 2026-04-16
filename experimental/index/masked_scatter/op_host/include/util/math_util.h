/**
 * CANN Math Utilities - STUB for standalone build
 */
#ifndef __MATH_UTIL_H__
#define __MATH_UTIL_H__

#include <cstdint>
#include <cstddef>

namespace optiling {

// AscendC type size helper
template<typename T>
constexpr size_t AscendCSizeof() { return sizeof(T); }

// Specializations
template<>
constexpr size_t AscendCSizeof<float>() { return sizeof(float); }

inline size_t GetTypeSize(int dtype) {
    switch (dtype) {
        case 0:  return 4;   // float32
        case 1:  return 2;  // float16
        case 2:  return 1;  // int8
        case 3:  return 4;  // int32
        case 4:  return 1;  // uint8
        case 6:  return 2;  // int16
        case 7:  return 2;  // uint16
        case 8:  return 4;  // uint32
        case 9:  return 8;  // int64
        case 10: return 8;  // uint64
        case 12: return 1;  // bool
        case 27: return 2;  // bf16
        default: return 4;
    }
}

}  // namespace optiling

#endif  // __MATH_UTIL_H__
