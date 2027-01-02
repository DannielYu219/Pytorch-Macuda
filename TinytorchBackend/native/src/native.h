#pragma once
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <tinynv.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

extern tinynv_device_t tinycudart_device(void);
extern tinynv_stream_t tinycudart_default_stream(void);
extern tinynv_kernel_t tinycudart_kernel_for(const void *);
extern void tinycudart_set_error(int);
static inline tinynv_stream_t stream_of(CUstream s) {
    return (uintptr_t)s > 2 ? (tinynv_stream_t)s : tinycudart_default_stream();
}
static inline int available(void) {
    const char *socket = getenv("TINYNV_SOCKET");
    return socket && *socket && tinycudart_device();
}
