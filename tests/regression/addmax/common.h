#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

typedef struct {
  uint32_t num_items;
  uint64_t src_addr; // num_items x {a, b, c}
  uint64_t dst_addr; // num_items x {s32, s16x2, s8x4}
} kernel_arg_t;

#endif
