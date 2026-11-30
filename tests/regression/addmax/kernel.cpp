#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
    auto src = reinterpret_cast<const int32_t*>(arg->src_addr);
    auto dst = reinterpret_cast<int32_t*>(arg->dst_addr);
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < arg->num_items; i += stride) {
        int32_t a = src[3 * i + 0];
        int32_t b = src[3 * i + 1];
        int32_t c = src[3 * i + 2];
        dst[3 * i + 0] = vx_addmax_s32(a, b, c);
        dst[3 * i + 1] = vx_addmax_s16x2(a, b, c);
        dst[3 * i + 2] = vx_addmax_s8x4(a, b, c);
    }
}
