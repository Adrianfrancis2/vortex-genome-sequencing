#include <iostream>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <algorithm>
#include <vortex2.h>
#include "common.h"

#define RT_CHECK(_expr)                                         \
   do {                                                         \
     int _ret = _expr;                                          \
     if (0 == _ret)                                             \
       break;                                                   \
     printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);  \
     cleanup();                                                 \
     exit(-1);                                                  \
   } while (false)

const char* kernel_file = "kernel.vxbin";
uint32_t num_random     = 4096;
uint32_t num_blocks     = 4;

vx_device_h device      = nullptr;
vx_buffer_h src_buffer  = nullptr;
vx_buffer_h dst_buffer  = nullptr;
vx_queue_h  queue       = nullptr;
vx_module_h module_     = nullptr;
vx_kernel_h kernel      = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
    std::cout << "Vortex addmax test." << std::endl;
    std::cout << "Usage: [-k kernel] [-r num_random] [-n num_blocks] [-h help]" << std::endl;
}

static void parse_args(int argc, char** argv) {
    int c;
    while ((c = getopt(argc, argv, "r:n:k:h")) != -1) {
        switch (c) {
        case 'r': num_random  = atoi(optarg); break;
        case 'n': num_blocks  = atoi(optarg); break;
        case 'k': kernel_file = optarg;       break;
        case 'h': show_usage(); exit(0);
        default:  show_usage(); exit(-1);
        }
    }
}

void cleanup() {
    if (device) {
        if (src_buffer) vx_buffer_release(src_buffer);
        if (dst_buffer) vx_buffer_release(dst_buffer);
        if (kernel)  vx_kernel_release(kernel);
        if (module_) vx_module_release(module_);
        if (queue)   vx_queue_release(queue);
        vx_device_dump_perf(device, stdout);
        vx_device_release(device);
    }
}

// Reference written lane by lane through narrow C types, independently of
// the simulator's mask-and-shift model.
static uint32_t ref_s32(uint32_t a, uint32_t b, uint32_t c) {
    int32_t s = (int32_t)(a + b);
    return (uint32_t)std::max(s, (int32_t)c);
}

static uint32_t ref_s16x2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r = 0;
    for (int l = 0; l < 2; ++l) {
        int16_t s = (int16_t)(uint16_t)((a >> (16 * l)) + (b >> (16 * l)));
        int16_t m = (int16_t)(uint16_t)(c >> (16 * l));
        r |= (uint32_t)(uint16_t)std::max(s, m) << (16 * l);
    }
    return r;
}

static uint32_t ref_s8x4(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r = 0;
    for (int l = 0; l < 4; ++l) {
        int8_t s = (int8_t)(uint8_t)((a >> (8 * l)) + (b >> (8 * l)));
        int8_t m = (int8_t)(uint8_t)(c >> (8 * l));
        r |= (uint32_t)(uint8_t)std::max(s, m) << (8 * l);
    }
    return r;
}

int main(int argc, char* argv[]) {
    parse_args(argc, argv);

    RT_CHECK(vx_device_open(0, &device));

    vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    RT_CHECK(vx_queue_create(device, &qi, &queue));

    uint64_t isa_flags = 0;
    RT_CHECK(vx_device_query(device, VX_CAPS_ISA_FLAGS, &isa_flags));
    if ((isa_flags & VX_ISA_EXT_ADDMAX) == 0) {
        std::cerr << "Error: ADDMAX ISA extension is disabled in runtime CONFIGS.\n";
        cleanup();
        return -1;
    }

    uint64_t num_threads;
    RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));

    // Lane-boundary values for every format: carries out of each lane,
    // signed extremes, and mixed-sign lanes.
    const uint32_t edges[] = {
        0x00000000, 0x00000001, 0xffffffff, 0x7fffffff, 0x80000000,
        0x00007fff, 0x00008000, 0x0000ffff, 0xffff0000, 0x7fff7fff,
        0x80008000, 0x0000007f, 0x00000080, 0x000000ff, 0x7f7f7f7f,
        0x80808080, 0x01010101, 0xfefefefe, 0x00ff00ff, 0xff00ff00,
        0x7f80ff01,
    };
    std::vector<uint32_t> h_src;
    for (uint32_t a : edges)
        for (uint32_t b : edges)
            for (uint32_t c : edges) {
                h_src.push_back(a); h_src.push_back(b); h_src.push_back(c);
            }
    uint32_t seed = 254;
    auto lcg = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
    for (uint32_t i = 0; i < num_random; ++i) {
        h_src.push_back(lcg()); h_src.push_back(lcg()); h_src.push_back(lcg());
    }
    uint32_t num_items = h_src.size() / 3;
    uint32_t buf_size  = num_items * 3 * sizeof(uint32_t);
    std::cout << "items=" << num_items << " blocks=" << num_blocks
              << " threads=" << num_threads << std::endl;

    kernel_arg.num_items = num_items;
    RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_READ, &src_buffer));
    RT_CHECK(vx_buffer_address(src_buffer, &kernel_arg.src_addr));
    RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_WRITE, &dst_buffer));
    RT_CHECK(vx_buffer_address(dst_buffer, &kernel_arg.dst_addr));

    RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
    RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

    vx_event_h write_ev = nullptr;
    RT_CHECK(vx_enqueue_write(queue, src_buffer, 0, h_src.data(), buf_size, 0, nullptr, &write_ev));

    vx_event_h launch_ev = nullptr;
    {
        vx_launch_info_t li = {};
        li.struct_size  = sizeof(li);
        li.kernel       = kernel;
        li.args_host    = &kernel_arg;
        li.args_size    = sizeof(kernel_arg);
        li.ndim         = 1;
        li.grid_dim[0]  = num_blocks;
        li.block_dim[0] = (uint32_t)num_threads;
        RT_CHECK(vx_enqueue_launch(queue, &li, 1, &write_ev, &launch_ev));
    }

    std::vector<uint32_t> h_dst(num_items * 3);
    vx_event_h read_ev = nullptr;
    RT_CHECK(vx_enqueue_read(queue, h_dst.data(), dst_buffer, 0, buf_size, 1, &launch_ev, &read_ev));
    RT_CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(read_ev);
    vx_event_release(launch_ev);
    vx_event_release(write_ev);

    static const char* fmt_names[] = {"s32", "s16x2", "s8x4"};
    int errors = 0;
    for (uint32_t i = 0; i < num_items; ++i) {
        uint32_t a = h_src[3 * i], b = h_src[3 * i + 1], c = h_src[3 * i + 2];
        uint32_t expected[3] = {ref_s32(a, b, c), ref_s16x2(a, b, c), ref_s8x4(a, b, c)};
        for (int f = 0; f < 3; ++f) {
            uint32_t actual = h_dst[3 * i + f];
            if (actual != expected[f]) {
                if (errors < 20) {
                    printf("*** addmax.%s error: item=%u a=0x%08x b=0x%08x c=0x%08x"
                           " expected=0x%08x actual=0x%08x\n",
                           fmt_names[f], i, a, b, c, expected[f], actual);
                }
                ++errors;
            }
        }
    }

    cleanup();

    if (errors != 0) {
        std::cout << "Found " << errors << " errors!" << std::endl;
        std::cout << "FAILED!" << std::endl;
        return 1;
    }

    std::cout << "PASSED!" << std::endl;
    return 0;
}
