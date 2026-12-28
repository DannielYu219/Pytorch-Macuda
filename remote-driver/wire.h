#ifndef MACUDA_REMOTE_DRIVER_WIRE_H
#define MACUDA_REMOTE_DRIVER_WIRE_H

#include <stdint.h>

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "macuda remote-driver currently requires little-endian host and guest"
#endif

#define MACUDA_WIRE_MAGIC UINT32_C(0x4d435544)
#define MACUDA_WIRE_VERSION 1
#define MACUDA_WIRE_MAX_PAYLOAD (UINT32_C(512) * 1024 * 1024)
#define MACUDA_WIRE_MAX_PARAMS 64

enum macuda_wire_opcode {
  MACUDA_WIRE_HELLO = 1,
  MACUDA_WIRE_MEM_ALLOC,
  MACUDA_WIRE_MEM_FREE,
  MACUDA_WIRE_MODULE_LOAD,
  MACUDA_WIRE_MODULE_UNLOAD,
  MACUDA_WIRE_FUNCTION_GET,
  MACUDA_WIRE_GLOBAL_GET,
  MACUDA_WIRE_STREAM_CREATE,
  MACUDA_WIRE_STREAM_DESTROY,
  MACUDA_WIRE_STREAM_SYNC,
  MACUDA_WIRE_EVENT_CREATE,
  MACUDA_WIRE_EVENT_DESTROY,
  MACUDA_WIRE_EVENT_RECORD,
  MACUDA_WIRE_EVENT_SYNC,
  MACUDA_WIRE_EVENT_QUERY,
  MACUDA_WIRE_MEMCPY_HTOD,
  MACUDA_WIRE_MEMCPY_DTOH,
  MACUDA_WIRE_MEMCPY_DTOD,
  MACUDA_WIRE_MEMSET,
  MACUDA_WIRE_MEM_INFO,
  MACUDA_WIRE_LAUNCH
};

enum macuda_wire_status {
  MACUDA_WIRE_OK = 0,
  MACUDA_WIRE_NO_DEVICE = 1,
  MACUDA_WIRE_OUT_OF_MEMORY = 2,
  MACUDA_WIRE_LAUNCH_FAILED = 3,
  MACUDA_WIRE_INVALID = 4,
  MACUDA_WIRE_DRIVER_ERROR = 5,
  MACUDA_WIRE_UNSUPPORTED = 6
};

typedef struct {
  uint32_t magic;
  uint16_t version;
  uint16_t opcode;
  uint32_t payload_bytes;
  uint32_t reserved;
  uint64_t request_id;
} macuda_wire_request_t;

typedef struct {
  uint32_t magic;
  uint16_t version;
  uint16_t opcode;
  uint64_t request_id;
  int32_t status;
  uint32_t payload_bytes;
} macuda_wire_response_t;

typedef struct {
  char name[256];
  uint32_t cc_major;
  uint32_t cc_minor;
  uint32_t sm_count;
  uint32_t warp_size;
  uint64_t total_mem;
  uint32_t max_threads_per_block;
  uint32_t max_shared_per_block;
  uint32_t max_shared_per_sm;
} macuda_wire_device_props_t;

typedef struct {
  uint32_t offset;
  uint32_t size;
} macuda_wire_param_t;

typedef struct {
  uint32_t num_params;
  uint32_t param_base;
  macuda_wire_param_t params[MACUDA_WIRE_MAX_PARAMS];
  uint32_t regs;
  uint32_t static_smem;
  uint32_t max_threads;
  uint32_t attr_reported;
  int32_t const_size_bytes;
  int32_t local_size_bytes;
  int32_t ptx_version;
  int32_t cache_mode_ca;
  int32_t cluster_size_must_be_set;
  int32_t required_cluster[3];
} macuda_wire_kernel_info_t;

typedef struct { uint64_t bytes; } macuda_wire_alloc_t;
typedef struct { uint64_t device_ptr; } macuda_wire_free_t;
typedef struct { uint64_t id; } macuda_wire_handle_t;
typedef struct { uint64_t module_id; uint32_t name_bytes; } macuda_wire_name_t;
typedef struct { uint64_t device_ptr; uint64_t bytes; } macuda_wire_global_t;
typedef struct { uint64_t free_bytes; uint64_t total_bytes; } macuda_wire_mem_info_t;
typedef struct { uint64_t stream_id; uint64_t event_id; } macuda_wire_event_record_t;
typedef struct { uint64_t event_id; } macuda_wire_event_t;
typedef struct { uint64_t stream_id; uint64_t dst; uint64_t bytes; } macuda_wire_htod_t;
typedef struct { uint64_t stream_id; uint64_t src; uint64_t bytes; } macuda_wire_dtoh_t;
typedef struct { uint64_t stream_id; uint64_t dst; uint64_t src; uint64_t bytes; } macuda_wire_dtod_t;
typedef struct { uint64_t stream_id; uint64_t dst; uint64_t bytes; uint32_t value; uint32_t reserved; } macuda_wire_memset_t;
typedef struct {
  uint64_t stream_id;
  uint64_t function_id;
  uint32_t grid[3];
  uint32_t block[3];
  uint32_t dynamic_smem;
  uint32_t params_bytes;
} macuda_wire_launch_t;

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
static inline uint16_t macuda_wire_u16(uint16_t value) { return __builtin_bswap16(value); }
static inline uint32_t macuda_wire_u32(uint32_t value) { return __builtin_bswap32(value); }
static inline uint64_t macuda_wire_u64(uint64_t value) { return __builtin_bswap64(value); }
#else
static inline uint16_t macuda_wire_u16(uint16_t value) { return value; }
static inline uint32_t macuda_wire_u32(uint32_t value) { return value; }
static inline uint64_t macuda_wire_u64(uint64_t value) { return value; }
#endif

#if defined(__cplusplus)
static_assert(sizeof(macuda_wire_request_t) == 24, "wire request layout changed");
static_assert(sizeof(macuda_wire_response_t) == 24, "wire response layout changed");
#else
_Static_assert(sizeof(macuda_wire_request_t) == 24, "wire request layout changed");
_Static_assert(sizeof(macuda_wire_response_t) == 24, "wire response layout changed");
#endif

#endif
