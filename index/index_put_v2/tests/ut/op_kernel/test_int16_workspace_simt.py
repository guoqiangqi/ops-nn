import ctypes
import itertools
import math
from pathlib import Path
import random
import subprocess
import tempfile
import unittest


class Int16WorkspaceSimtTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo = next(parent for parent in Path(__file__).resolve().parents if (parent / 'index/index').is_dir())
        source = (cls.repo / 'index/index/op_kernel/arch35/index.h').read_text()
        helper = source[source.index('constexpr uint32_t INT16_WORKSPACE_THREAD_NUM'):source.index('class Int16WorkspaceSimt')]
        sorted_source = (cls.repo / 'index/index_put_with_sort_v2/op_kernel/arch35/index_put_with_sort_v2_simt.h').read_text()
        sorted_helper = sorted_source[sorted_source.index('template <typename TX, typename AccumT>'):sorted_source.index('template <typename TX, typename TIDX')]
        preamble = r'''
#include <cstdint>
#include <type_traits>
#define __simt_callee__
#define __simt_vf__
#define __aicore__
#define __gm__
#define __ubuf__
#define LAUNCH_BOUND(value)
struct ThreadContext { uint32_t x; };
ThreadContext blockDim{512}, threadIdx{0};
constexpr uint32_t INT16_WORKSPACE_MAX_RANK = 4;
uint64_t fences = 0;
void asc_threadfence() { ++fences; }
void asc_atomic_add(uint32_t* target, uint32_t value) { *target += value; }
'''
        wrapper = r'''
extern "C" void convert(uint16_t* self, uint32_t* workspace, uint64_t length,
    const uint64_t* view, uint32_t rank, uint32_t cores, bool initialize, bool strided)
{
    for (uint32_t core = 0; core < cores; ++core) {
        for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x) {
            if (initialize && strided) ConvertInt16Workspace<true, true>(self, workspace, length, core, cores, view, rank);
            if (initialize && !strided) ConvertInt16Workspace<true, false>(self, workspace, length, core, cores, view, rank);
            if (!initialize && strided) ConvertInt16Workspace<false, true>(self, workspace, length, core, cores, view, rank);
            if (!initialize && !strided) ConvertInt16Workspace<false, false>(self, workspace, length, core, cores, view, rank);
        }
    }
}
extern "C" void update(uint32_t* workspace, int16_t* values, uint64_t count, uint64_t target)
{
    for (uint64_t update = 0; update < count; ++update) {
        IndexPutAddInt16ViaUint32()(reinterpret_cast<int16_t*>(workspace), values, update, target);
    }
}
extern "C" uint16_t sorted_result(int16_t initial, int16_t* values, uint64_t count, bool accumulate)
{
    uint32_t sum = 0;
    for (uint64_t update = 0; update < (accumulate ? count : 1); ++update) {
        sum += ToAccumValue<int16_t, uint32_t>(values[update]);
    }
    if (accumulate) WriteBack<int16_t, uint32_t, true>(&initial, 0, sum);
    else WriteBack<int16_t, uint32_t, false>(&initial, 0, sum);
    return static_cast<uint16_t>(initial);
}
extern "C" uint64_t fence_count() { return fences; }
'''
        cls.temp = tempfile.TemporaryDirectory(prefix='indexput-int16-helper-')
        root = Path(cls.temp.name)
        (root / 'helper.cpp').write_text(preamble + helper + sorted_helper + wrapper)
        (root / 'CMakeLists.txt').write_text('cmake_minimum_required(VERSION 3.16)\nproject(helper LANGUAGES CXX)\nadd_library(helper SHARED helper.cpp)\ntarget_compile_features(helper PRIVATE cxx_std_17)\ntarget_compile_options(helper PRIVATE -Wall -Wextra -Werror -fno-strict-aliasing)\n')
        subprocess.run(['cmake', '-S', str(root), '-B', str(root / 'build')], check=True, capture_output=True)
        built = subprocess.run(['cmake', '--build', str(root / 'build'), '-j4'], capture_output=True, text=True)
        if built.returncode:
            raise RuntimeError(built.stdout + built.stderr)
        cls.library = ctypes.CDLL(str(root / 'build/libhelper.so'))
        cls.library.convert.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64,
                                       ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32, ctypes.c_uint32, ctypes.c_bool, ctypes.c_bool]
        cls.library.update.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int16), ctypes.c_uint64, ctypes.c_uint64]
        cls.library.sorted_result.argtypes = [ctypes.c_int16, ctypes.POINTER(ctypes.c_int16), ctypes.c_uint64, ctypes.c_bool]
        cls.library.sorted_result.restype = ctypes.c_uint16
        cls.library.fence_count.restype = ctypes.c_uint64

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def check_view(self, shape, strides, cores, offset=1, rounds=1):
        length = math.prod(shape)
        positions = [sum(coord * stride for coord, stride in zip(coords, strides))
                     for coords in itertools.product(*(range(extent) for extent in shape))]
        span = max(positions, default=-1) + 1
        storage = (ctypes.c_uint16 * (span + offset + 3))()
        workspace = (ctypes.c_uint32 * max(1, span))()
        view = (ctypes.c_uint64 * 8)(*(list(shape) + [0] * (4 - len(shape)) + list(strides) + [0] * (4 - len(strides))))
        pointer = ctypes.cast(ctypes.byref(storage, offset * 2), ctypes.POINTER(ctypes.c_uint16))
        for repeat in range(rounds):
            for position in range(len(storage)):
                storage[position] = (position * 573 + repeat * 997 + 0x8123) & 65535
            original = list(storage)
            for position in range(len(workspace)):
                workspace[position] = 0xdeadbeef
            fences = self.library.fence_count()
            self.library.convert(pointer, workspace, length, view, len(shape), cores, True, True)
            self.assertEqual(self.library.fence_count() - fences, cores * 512)
            active = set(positions)
            for position in range(span):
                self.assertEqual(workspace[position], original[offset + position] if position in active else 0xdeadbeef)
            values = (ctypes.c_int16 * 3)(32767, -32768, -1)
            for position in positions:
                self.library.update(workspace, values, 3, position)
            self.library.convert(pointer, workspace, length, view, len(shape), cores, False, True)
            expected = original[:]
            for position in positions:
                expected[offset + position] = (original[offset + position] - 2) & 65535
            self.assertEqual(list(storage), expected)

    def test_grid_stride_boundaries_and_empty_cores(self):
        for length in (0, 1, 3, 17, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097):
            for cores in (1, 3, 8):
                with self.subTest(length=length, cores=cores):
                    storage = (ctypes.c_uint16 * max(1, length))(*([0x8001] * max(1, length)))
                    workspace = (ctypes.c_uint32 * max(1, length))()
                    self.library.convert(storage, workspace, length, None, 0, cores, True, False)
                    self.assertEqual(list(workspace)[:length], [0x8001] * length)
                    for position in range(length):
                        workspace[position] += position + 0xffff0000
                    self.library.convert(storage, workspace, length, None, 0, cores, False, False)
                    self.assertEqual(list(storage)[:length], [(0x8001 + position) & 65535 for position in range(length)])

    def test_strided_ranks_holes_transpose_and_offsets(self):
        for shape, strides in [((17,), (3,)), ((2, 3), (8, 2)), ((7, 9), (1, 13)),
                               ((3, 5, 7), (101, 19, 2)), ((2, 3, 5, 7), (997, 211, 31, 3)),
                               ((257, 17), (43, 2)), ((2, 0, 7), (100, 9, 1))]:
            with self.subTest(shape=shape):
                self.check_view(shape, strides, 8)

    def test_random_nonoverlapping_views(self):
        rng = random.Random(20261106)
        for trial in range(40):
            rank = rng.randrange(1, 5)
            shape = [rng.randrange(1, 8) for dimension in range(rank)]
            strides, stride = [], rng.randrange(1, 4)
            for extent in reversed(shape):
                strides.insert(0, stride)
                stride = stride * extent + rng.randrange(1, 5)
            self.check_view(shape, strides, 3, offset=3)

    def test_workspace_reuse_100_rounds(self):
        self.check_view((17, 9), (29, 2), 4, rounds=100)

    def test_uint32_wrap_and_sorted_writeback(self):
        for count, value in ((65538, -1), (131077, 32767), (2049, -32768)):
            with self.subTest(count=count, value=value):
                values = (ctypes.c_int16 * count)(*([value] * count))
                workspace = (ctypes.c_uint32 * 2)(0, 0x12345678)
                self.library.update(workspace, values, count, 0)
                self.assertEqual(workspace[0], (count * (value & 65535)) & 0xffffffff)
                self.assertEqual(workspace[1], 0x12345678)
                self.assertEqual(workspace[0] & 65535, (count * value) & 65535)
                self.assertEqual(self.library.sorted_result(0, values, count, True), (count * value) & 65535)
                self.assertEqual(self.library.sorted_result(123, values, count, False), value & 65535)

    def test_two_byte_values_read_and_target_scaling(self):
        storage = (ctypes.c_int16 * 5)(2345, -32768, 32767, -1, 6789)
        values = ctypes.cast(ctypes.byref(storage, 2), ctypes.POINTER(ctypes.c_int16))
        workspace = (ctypes.c_uint32 * 5)(7, 11, 13, 17, 19)
        self.library.update(workspace, values, 3, 3)
        self.assertEqual(list(workspace), [7, 11, 13, 17 + 32768 + 32767 + 65535, 19])
        self.assertEqual(list(storage), [2345, -32768, 32767, -1, 6789])


if __name__ == '__main__':
    unittest.main(verbosity=2)
