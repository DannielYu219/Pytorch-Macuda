#define _POSIX_C_SOURCE 200809L

#include <cuda.h>

#include "wire.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <sys/un.h>

#if defined(__linux__)
#include <linux/vm_sockets.h>
#else
#ifndef AF_VSOCK
#define AF_VSOCK 40
#endif
struct sockaddr_vm {
  sa_family_t svm_family;
  unsigned short svm_reserved1;
  unsigned int svm_port;
  unsigned int svm_cid;
  unsigned char svm_zero[sizeof(struct sockaddr) - sizeof(sa_family_t) -
                         2 * sizeof(unsigned short) - 2 * sizeof(unsigned int)];
};
#endif

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#define MACUDA_CONTEXT_MAGIC UINT32_C(0x4d435458)
#define MACUDA_MODULE_MAGIC UINT32_C(0x4d4d4f44)
#define MACUDA_FUNCTION_MAGIC UINT32_C(0x4d46554e)
#define MACUDA_STREAM_MAGIC UINT32_C(0x4d535452)
#define MACUDA_EVENT_MAGIC UINT32_C(0x4d455654)
#define MACUDA_COPY_CHUNK (UINT32_C(1024) * 1024)

typedef struct macuda_context {
  uint32_t magic;
  CUdevice device;
  unsigned flags;
  int primary;
} macuda_context_t;

typedef struct macuda_module macuda_module_t;
typedef struct macuda_function macuda_function_t;

struct macuda_module {
  uint32_t magic;
  uint64_t id;
  macuda_function_t *functions;
  macuda_module_t *next;
};

struct macuda_function {
  uint32_t magic;
  uint64_t id;
  macuda_module_t *module;
  macuda_wire_kernel_info_t info;
  uint32_t max_dynamic_smem;
  macuda_function_t *next;
};

typedef struct macuda_stream {
  uint32_t magic;
  uint64_t id;
  macuda_context_t *context;
  struct macuda_stream *next;
} macuda_stream_t;

typedef struct macuda_event {
  uint32_t magic;
  uint64_t id;
  macuda_context_t *context;
} macuda_event_t;

typedef struct macuda_allocation {
  CUdeviceptr base;
  size_t size;
  struct macuda_allocation *next;
} macuda_allocation_t;

typedef struct macuda_host_allocation {
  void *base;
  struct macuda_host_allocation *next;
} macuda_host_allocation_t;

static pthread_mutex_t rpc_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t init_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t state_mutex = PTHREAD_MUTEX_INITIALIZER;
static int rpc_fd = -1;
static uint64_t request_id;
static int initialized;
static CUresult init_result = CUDA_ERROR_NOT_INITIALIZED;
static macuda_wire_device_props_t device_props;
static macuda_context_t *primary_context;
static macuda_module_t *modules;
static macuda_stream_t *streams;
static macuda_allocation_t *allocations;
static macuda_host_allocation_t *host_allocations;
static __thread macuda_context_t *current_context;
static __thread macuda_context_t *context_stack[64];
static __thread unsigned context_stack_size;

static CUresult wire_status(int32_t status) {
  switch (status) {
    case MACUDA_WIRE_OK: return CUDA_SUCCESS;
    case MACUDA_WIRE_NO_DEVICE: return CUDA_ERROR_NO_DEVICE;
    case MACUDA_WIRE_OUT_OF_MEMORY: return CUDA_ERROR_OUT_OF_MEMORY;
    case MACUDA_WIRE_LAUNCH_FAILED: return CUDA_ERROR_LAUNCH_FAILED;
    case MACUDA_WIRE_INVALID: return CUDA_ERROR_INVALID_VALUE;
    case MACUDA_WIRE_DRIVER_ERROR: return CUDA_ERROR_UNKNOWN;
    case MACUDA_WIRE_UNSUPPORTED: return CUDA_ERROR_NOT_SUPPORTED;
    default: return CUDA_ERROR_UNKNOWN;
  }
}

static int send_all(int fd, const void *data, size_t size) {
  const unsigned char *cursor = data;
  while (size) {
    ssize_t written = send(fd, cursor, size, MSG_NOSIGNAL);
    if (written < 0 && errno == EINTR) continue;
    if (written <= 0) return -1;
    cursor += (size_t)written;
    size -= (size_t)written;
  }
  return 0;
}

static int receive_all(int fd, void *data, size_t size) {
  unsigned char *cursor = data;
  while (size) {
    ssize_t received = recv(fd, cursor, size, 0);
    if (received < 0 && errno == EINTR) continue;
    if (received <= 0) return -1;
    cursor += (size_t)received;
    size -= (size_t)received;
  }
  return 0;
}

static int connect_rpc(void) {
  const char *unix_path = getenv("MACUDA_RPC_UNIX");
  int fd;

  if (unix_path && unix_path[0]) {
    struct sockaddr_un address;
    if (strlen(unix_path) >= sizeof(address.sun_path)) return -1;
    fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
#if defined(SO_NOSIGPIPE)
    int no_sigpipe = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));
#endif
    memset(&address, 0, sizeof(address));
    address.sun_family = AF_UNIX;
    memcpy(address.sun_path, unix_path, strlen(unix_path) + 1);
    if (connect(fd, (struct sockaddr *)&address, sizeof(address)) != 0) {
      close(fd);
      return -1;
    }
    return fd;
  }

#if defined(__linux__)
  struct sockaddr_vm address;
  fd = socket(AF_VSOCK, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  memset(&address, 0, sizeof(address));
  address.svm_family = AF_VSOCK;
  address.svm_cid = 2;
  address.svm_port = 4096;
  if (connect(fd, (struct sockaddr *)&address, sizeof(address)) != 0) {
    close(fd);
    return -1;
  }
  return fd;
#else
  errno = EAFNOSUPPORT;
  return -1;
#endif
}

static CUresult rpc_call(uint16_t opcode, const void *payload, uint32_t payload_bytes,
                         unsigned char **reply, uint32_t *reply_bytes) {
  macuda_wire_request_t request;
  macuda_wire_response_t response;
  unsigned char *body = NULL;
  int failed = 0;
  CUresult result = CUDA_ERROR_UNKNOWN;

  if (reply) *reply = NULL;
  if (reply_bytes) *reply_bytes = 0;
  if (payload_bytes > MACUDA_WIRE_MAX_PAYLOAD) return CUDA_ERROR_INVALID_VALUE;

  pthread_mutex_lock(&rpc_mutex);
  if (rpc_fd < 0) rpc_fd = connect_rpc();
  if (rpc_fd < 0) {
    pthread_mutex_unlock(&rpc_mutex);
    return CUDA_ERROR_NOT_INITIALIZED;
  }

  memset(&request, 0, sizeof(request));
  request.magic = macuda_wire_u32(MACUDA_WIRE_MAGIC);
  request.version = macuda_wire_u16(MACUDA_WIRE_VERSION);
  request.opcode = macuda_wire_u16(opcode);
  request.payload_bytes = macuda_wire_u32(payload_bytes);
  request.request_id = macuda_wire_u64(++request_id);

  if (send_all(rpc_fd, &request, sizeof(request)) != 0 ||
      (payload_bytes && send_all(rpc_fd, payload, payload_bytes) != 0) ||
      receive_all(rpc_fd, &response, sizeof(response)) != 0) {
    failed = 1;
    goto done;
  }

  if (macuda_wire_u32(response.magic) != MACUDA_WIRE_MAGIC ||
      macuda_wire_u16(response.version) != MACUDA_WIRE_VERSION ||
      macuda_wire_u16(response.opcode) != opcode ||
      macuda_wire_u64(response.request_id) != request_id) {
    failed = 1;
    goto done;
  }

  uint32_t length = macuda_wire_u32(response.payload_bytes);
  if (length > MACUDA_WIRE_MAX_PAYLOAD) {
    failed = 1;
    goto done;
  }
  if (length) {
    body = malloc(length);
    if (!body || receive_all(rpc_fd, body, length) != 0) {
      failed = 1;
      goto done;
    }
  }

  result = wire_status((int32_t)macuda_wire_u32((uint32_t)response.status));
  if (result == CUDA_SUCCESS) {
    if (reply) *reply = body;
    else free(body);
    if (reply_bytes) *reply_bytes = length;
    body = NULL;
  }

done:
  free(body);
  if (failed) {
    close(rpc_fd);
    rpc_fd = -1;
    result = CUDA_ERROR_UNKNOWN;
  }
  pthread_mutex_unlock(&rpc_mutex);
  return result;
}

static void decode_device_props(macuda_wire_device_props_t *props) {
  props->cc_major = macuda_wire_u32(props->cc_major);
  props->cc_minor = macuda_wire_u32(props->cc_minor);
  props->sm_count = macuda_wire_u32(props->sm_count);
  props->warp_size = macuda_wire_u32(props->warp_size);
  props->total_mem = macuda_wire_u64(props->total_mem);
  props->max_threads_per_block = macuda_wire_u32(props->max_threads_per_block);
  props->max_shared_per_block = macuda_wire_u32(props->max_shared_per_block);
  props->max_shared_per_sm = macuda_wire_u32(props->max_shared_per_sm);
  props->name[sizeof(props->name) - 1] = '\0';
}

static CUresult ensure_initialized(void) {
  pthread_mutex_lock(&init_mutex);
  if (initialized) {
    CUresult result = init_result;
    pthread_mutex_unlock(&init_mutex);
    return result;
  }

  unsigned char *reply = NULL;
  uint32_t reply_bytes = 0;
  CUresult result = rpc_call(MACUDA_WIRE_HELLO, NULL, 0, &reply, &reply_bytes);
  if (result == CUDA_SUCCESS) {
    if (reply_bytes != sizeof(device_props)) {
      result = CUDA_ERROR_UNKNOWN;
    } else {
      memcpy(&device_props, reply, sizeof(device_props));
      decode_device_props(&device_props);
      initialized = 1;
      init_result = CUDA_SUCCESS;
    }
  }
  free(reply);
  pthread_mutex_unlock(&init_mutex);
  return result;
}

static CUcontext make_context(CUdevice device, unsigned flags, int primary) {
  macuda_context_t *context = calloc(1, sizeof(*context));
  if (!context) return NULL;
  context->magic = MACUDA_CONTEXT_MAGIC;
  context->device = device;
  context->flags = flags;
  context->primary = primary;
  return (CUcontext)context;
}

static int valid_context(CUcontext context) {
  return !context || ((macuda_context_t *)context)->magic == MACUDA_CONTEXT_MAGIC;
}

static macuda_context_t *context_for_api(void) {
  if (current_context) return current_context;
  pthread_mutex_lock(&state_mutex);
  if (!primary_context) primary_context = (macuda_context_t *)make_context(0, 0, 1);
  macuda_context_t *context = primary_context;
  pthread_mutex_unlock(&state_mutex);
  return context;
}

static CUresult check_device(CUdevice device) {
  CUresult result = ensure_initialized();
  if (result != CUDA_SUCCESS) return result;
  return device == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_DEVICE;
}

static uint64_t stream_id(CUstream stream) {
  uintptr_t value = (uintptr_t)stream;
  if (value <= 2) return 0;
  macuda_stream_t *remote = (macuda_stream_t *)stream;
  return remote->magic == MACUDA_STREAM_MAGIC ? remote->id : UINT64_MAX;
}

static CUresult check_stream(CUstream stream, uint64_t *id) {
  uint64_t value = stream_id(stream);
  if (value == UINT64_MAX) return CUDA_ERROR_INVALID_HANDLE;
  if (id) *id = value;
  return CUDA_SUCCESS;
}

static uint64_t event_id(CUevent event) {
  if (!event) return UINT64_MAX;
  macuda_event_t *remote = (macuda_event_t *)event;
  return remote->magic == MACUDA_EVENT_MAGIC ? remote->id : UINT64_MAX;
}

static CUresult check_function(CUfunction function, macuda_function_t **out) {
  if (!function) return CUDA_ERROR_INVALID_HANDLE;
  macuda_function_t *remote = (macuda_function_t *)function;
  if (remote->magic != MACUDA_FUNCTION_MAGIC || !remote->module ||
      remote->module->magic != MACUDA_MODULE_MAGIC) return CUDA_ERROR_INVALID_HANDLE;
  if (out) *out = remote;
  return CUDA_SUCCESS;
}

static CUresult rpc_handle(uint16_t opcode, uint64_t id) {
  macuda_wire_handle_t request = { .id = macuda_wire_u64(id) };
  return rpc_call(opcode, &request, sizeof(request), NULL, NULL);
}

static int allocation_contains(CUdeviceptr pointer, macuda_allocation_t **found) {
  int result = 0;
  pthread_mutex_lock(&state_mutex);
  for (macuda_allocation_t *item = allocations; item; item = item->next) {
    if (pointer >= item->base && pointer - item->base < item->size) {
      if (found) *found = item;
      result = 1;
      break;
    }
  }
  pthread_mutex_unlock(&state_mutex);
  return result;
}

static void track_allocation(CUdeviceptr base, size_t size) {
  macuda_allocation_t *item = malloc(sizeof(*item));
  if (!item) return;
  item->base = base;
  item->size = size;
  pthread_mutex_lock(&state_mutex);
  item->next = allocations;
  allocations = item;
  pthread_mutex_unlock(&state_mutex);
}

static void untrack_allocation(CUdeviceptr base) {
  pthread_mutex_lock(&state_mutex);
  macuda_allocation_t **cursor = &allocations;
  while (*cursor) {
    if ((*cursor)->base == base) {
      macuda_allocation_t *removed = *cursor;
      *cursor = removed->next;
      free(removed);
      break;
    }
    cursor = &(*cursor)->next;
  }
  pthread_mutex_unlock(&state_mutex);
}

static CUresult memory_copy_htod(uint64_t stream, CUdeviceptr destination,
                                 const void *source, size_t bytes) {
  if (!bytes) return CUDA_SUCCESS;
  if (!source || bytes > MACUDA_WIRE_MAX_PAYLOAD - sizeof(macuda_wire_htod_t))
    return CUDA_ERROR_INVALID_VALUE;
  size_t total = sizeof(macuda_wire_htod_t) + bytes;
  unsigned char *payload = malloc(total);
  if (!payload) return CUDA_ERROR_OUT_OF_MEMORY;
  macuda_wire_htod_t request = {
    .stream_id = macuda_wire_u64(stream),
    .dst = macuda_wire_u64(destination),
    .bytes = macuda_wire_u64(bytes),
  };
  memcpy(payload, &request, sizeof(request));
  memcpy(payload + sizeof(request), source, bytes);
  CUresult result = rpc_call(MACUDA_WIRE_MEMCPY_HTOD, payload, (uint32_t)total, NULL, NULL);
  free(payload);
  return result;
}

static CUresult memory_copy_dtoh(uint64_t stream, void *destination,
                                 CUdeviceptr source, size_t bytes) {
  if (!bytes) return CUDA_SUCCESS;
  if (!destination || bytes > MACUDA_WIRE_MAX_PAYLOAD) return CUDA_ERROR_INVALID_VALUE;
  macuda_wire_dtoh_t request = {
    .stream_id = macuda_wire_u64(stream),
    .src = macuda_wire_u64(source),
    .bytes = macuda_wire_u64(bytes),
  };
  unsigned char *reply = NULL;
  uint32_t reply_bytes = 0;
  CUresult result = rpc_call(MACUDA_WIRE_MEMCPY_DTOH, &request, sizeof(request), &reply, &reply_bytes);
  if (result == CUDA_SUCCESS) {
    if (reply_bytes != bytes) result = CUDA_ERROR_UNKNOWN;
    else memcpy(destination, reply, bytes);
  }
  free(reply);
  return result;
}

static CUresult memory_copy_dtod(uint64_t stream, CUdeviceptr destination,
                                 CUdeviceptr source, size_t bytes) {
  if (!bytes) return CUDA_SUCCESS;
  macuda_wire_dtod_t request = {
    .stream_id = macuda_wire_u64(stream),
    .dst = macuda_wire_u64(destination),
    .src = macuda_wire_u64(source),
    .bytes = macuda_wire_u64(bytes),
  };
  return rpc_call(MACUDA_WIRE_MEMCPY_DTOD, &request, sizeof(request), NULL, NULL);
}

static CUresult memory_set_byte(uint64_t stream, CUdeviceptr destination,
                                unsigned char value, size_t bytes) {
  if (!bytes) return CUDA_SUCCESS;
  macuda_wire_memset_t request = {
    .stream_id = macuda_wire_u64(stream),
    .dst = macuda_wire_u64(destination),
    .bytes = macuda_wire_u64(bytes),
    .value = macuda_wire_u32(value),
    .reserved = 0,
  };
  return rpc_call(MACUDA_WIRE_MEMSET, &request, sizeof(request), NULL, NULL);
}

static CUresult memory_set_pattern(uint64_t stream, CUdeviceptr destination,
                                   const void *pattern, size_t pattern_size,
                                   size_t count) {
  if (!count) return CUDA_SUCCESS;
  if (!pattern || (pattern_size != 2 && pattern_size != 4) ||
      count > SIZE_MAX / pattern_size) return CUDA_ERROR_INVALID_VALUE;

  size_t total = pattern_size * count;
  size_t chunk_size = MACUDA_COPY_CHUNK - (MACUDA_COPY_CHUNK % pattern_size);
  unsigned char *chunk = malloc(chunk_size);
  if (!chunk) return CUDA_ERROR_OUT_OF_MEMORY;
  for (size_t offset = 0; offset < chunk_size; offset += pattern_size)
    memcpy(chunk + offset, pattern, pattern_size);

  CUresult result = CUDA_SUCCESS;
  for (size_t offset = 0; offset < total;) {
    size_t bytes = total - offset;
    if (bytes > chunk_size) bytes = chunk_size;
    result = memory_copy_htod(stream, destination + offset, chunk, bytes);
    if (result != CUDA_SUCCESS) break;
    offset += bytes;
  }
  free(chunk);
  return result;
}

static uint16_t read_le16(const unsigned char *bytes) {
  uint16_t value;
  memcpy(&value, bytes, sizeof(value));
  return value;
}

static uint64_t read_le64(const unsigned char *bytes) {
  uint64_t value;
  memcpy(&value, bytes, sizeof(value));
  return value;
}

static int raw_cubin_size(const void *image, size_t *size) {
  if (!image || !size) return -1;
  const unsigned char *bytes = image;
  if (memcmp(bytes, "\x7f" "ELF", 4) != 0 || bytes[4] != 2 || bytes[5] != 1) return -1;

  uint64_t section_table_offset = read_le64(bytes + 40);
  uint16_t section_entry_size = read_le16(bytes + 58);
  uint16_t section_count = read_le16(bytes + 60);
  uint16_t section_name_index = read_le16(bytes + 62);
  if (section_table_offset < 64 || section_entry_size < 64 || section_count == 0 ||
      section_name_index >= section_count ||
      section_count > SIZE_MAX / section_entry_size) return -1;
  size_t end = (size_t)section_table_offset + (size_t)section_entry_size * section_count;
  if (end < section_table_offset || end > MACUDA_WIRE_MAX_PAYLOAD) return -1;
  for (uint16_t index = 0; index < section_count; index++) {
    size_t section_offset = (size_t)section_table_offset + (size_t)index * section_entry_size;
    uint64_t section_file_offset = read_le64(bytes + section_offset + 24);
    uint64_t section_file_size = read_le64(bytes + section_offset + 32);
    uint64_t section_end = section_file_offset + section_file_size;
    if (section_end < section_file_offset || section_end > MACUDA_WIRE_MAX_PAYLOAD) return -1;
    if (section_end > end) end = (size_t)section_end;
  }
  *size = end;
  return 0;
}

static CUresult module_load_raw(const void *image, CUmodule *module) {
  if (!image || !module) return CUDA_ERROR_INVALID_VALUE;
  size_t bytes = 0;
  if (raw_cubin_size(image, &bytes) != 0) {
    uint32_t magic = 0;
    memcpy(&magic, image, sizeof(magic));
    if (magic == UINT32_C(0x466243b1)) return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_ERROR_INVALID_IMAGE;
  }
  unsigned char *reply = NULL;
  uint32_t reply_bytes = 0;
  CUresult result = rpc_call(MACUDA_WIRE_MODULE_LOAD, image, (uint32_t)bytes, &reply, &reply_bytes);
  if (result != CUDA_SUCCESS) return result;
  if (reply_bytes != sizeof(macuda_wire_handle_t)) {
    free(reply);
    return CUDA_ERROR_UNKNOWN;
  }
  macuda_wire_handle_t handle;
  memcpy(&handle, reply, sizeof(handle));
  free(reply);
  macuda_module_t *created = calloc(1, sizeof(*created));
  if (!created) {
    (void)rpc_handle(MACUDA_WIRE_MODULE_UNLOAD, macuda_wire_u64(handle.id));
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  created->magic = MACUDA_MODULE_MAGIC;
  created->id = macuda_wire_u64(handle.id);
  pthread_mutex_lock(&state_mutex);
  created->next = modules;
  modules = created;
  pthread_mutex_unlock(&state_mutex);
  *module = (CUmodule)created;
  return CUDA_SUCCESS;
}

static CUresult load_file(const char *path, CUmodule *module) {
  if (!path || !module) return CUDA_ERROR_INVALID_VALUE;
  int fd = open(path, O_RDONLY);
  if (fd < 0) return CUDA_ERROR_FILE_NOT_FOUND;
  struct stat info;
  if (fstat(fd, &info) != 0 || info.st_size <= 0 ||
      (uint64_t)info.st_size > MACUDA_WIRE_MAX_PAYLOAD) {
    close(fd);
    return CUDA_ERROR_INVALID_IMAGE;
  }
  size_t bytes = (size_t)info.st_size;
  unsigned char *image = malloc(bytes);
  if (!image) {
    close(fd);
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  size_t offset = 0;
  while (offset < bytes) {
    ssize_t count = read(fd, image + offset, bytes - offset);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) {
      free(image);
      close(fd);
      return CUDA_ERROR_INVALID_IMAGE;
    }
    offset += (size_t)count;
  }
  close(fd);
  CUresult result = module_load_raw(image, module);
  free(image);
  return result;
}

CUresult CUDAAPI cuInit(unsigned int flags) {
  if (flags != 0) return CUDA_ERROR_INVALID_VALUE;
  return ensure_initialized();
}

CUresult CUDAAPI cuDriverGetVersion(int *driverVersion) {
  if (!driverVersion) return CUDA_ERROR_INVALID_VALUE;
  *driverVersion = 13000;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetCount(int *count) {
  if (!count) return CUDA_ERROR_INVALID_VALUE;
  CUresult result = ensure_initialized();
  if (result != CUDA_SUCCESS) return result;
  *count = 1;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGet(CUdevice *device, int ordinal) {
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  CUresult result = ensure_initialized();
  if (result != CUDA_SUCCESS) return result;
  if (ordinal != 0) return CUDA_ERROR_INVALID_DEVICE;
  *device = 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetName(char *name, int length, CUdevice device) {
  if (!name || length <= 0) return CUDA_ERROR_INVALID_VALUE;
  CUresult result = check_device(device);
  if (result != CUDA_SUCCESS) return result;
  size_t copy = strlen(device_props.name);
  if (copy >= (size_t)length) copy = (size_t)length - 1;
  memcpy(name, device_props.name, copy);
  name[copy] = '\0';
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceTotalMem_v2(size_t *bytes, CUdevice device) {
  if (!bytes) return CUDA_ERROR_INVALID_VALUE;
  CUresult result = check_device(device);
  if (result != CUDA_SUCCESS) return result;
  if (device_props.total_mem > SIZE_MAX) return CUDA_ERROR_UNKNOWN;
  *bytes = (size_t)device_props.total_mem;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetAttribute(int *value, CUdevice_attribute attribute, CUdevice device) {
  if (!value) return CUDA_ERROR_INVALID_VALUE;
  CUresult result = check_device(device);
  if (result != CUDA_SUCCESS) return result;

  switch (attribute) {
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *value = (int)device_props.cc_major; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *value = (int)device_props.cc_minor; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *value = (int)device_props.sm_count; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_WARP_SIZE: *value = (int)device_props.warp_size; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *value = (int)device_props.max_threads_per_block; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: *value = (int)device_props.max_shared_per_block; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN:
      *value = (int)(device_props.max_shared_per_sm > 1024
                         ? device_props.max_shared_per_sm - 1024 : device_props.max_shared_per_block);
      return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: *value = (int)device_props.max_shared_per_sm; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X: *value = 1024; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y: *value = 1024; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: *value = 64; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: *value = 2147483647; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y: *value = 65535; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: *value = 65535; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY: *value = 65536; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_MODE: *value = CU_COMPUTEMODE_DEFAULT; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: *value = 0; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY: *value = 0; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS: *value = 0; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED: *value = 0; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED: *value = 0; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH: *value = 0; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1: *value = 0; return CUDA_SUCCESS;
    case CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS: *value = 0; return CUDA_SUCCESS;
    default: return CUDA_ERROR_NOT_SUPPORTED;
  }
}

CUresult CUDAAPI cuCtxCreate_v4(CUcontext *context, CUctxCreateParams *params,
                                unsigned int flags, CUdevice device) {
  if (!context) return CUDA_ERROR_INVALID_VALUE;
  if (params) return CUDA_ERROR_NOT_SUPPORTED;
  CUresult result = check_device(device);
  if (result != CUDA_SUCCESS) return result;
  CUcontext created = make_context(device, flags, 0);
  if (!created) return CUDA_ERROR_OUT_OF_MEMORY;
  current_context = (macuda_context_t *)created;
  *context = created;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxCreate_v3(CUcontext *context, CUexecAffinityParam *params,
                                int numParams, unsigned int flags, CUdevice device) {
  if (numParams != 0 || params) return CUDA_ERROR_NOT_SUPPORTED;
  return cuCtxCreate_v4(context, NULL, flags, device);
}

CUresult CUDAAPI cuCtxCreate_v2(CUcontext *context, unsigned int flags, CUdevice device) {
  return cuCtxCreate_v4(context, NULL, flags, device);
}

CUresult CUDAAPI cuCtxDestroy_v2(CUcontext context) {
  if (!context || !valid_context(context)) return CUDA_ERROR_INVALID_CONTEXT;
  macuda_context_t *remote = (macuda_context_t *)context;
  if (remote->primary) return CUDA_ERROR_INVALID_CONTEXT;
  if (current_context == remote) current_context = NULL;
  remote->magic = 0;
  free(remote);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetCurrent(CUcontext context) {
  if (!valid_context(context)) return CUDA_ERROR_INVALID_CONTEXT;
  current_context = (macuda_context_t *)context;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetCurrent(CUcontext *context) {
  if (!context) return CUDA_ERROR_INVALID_VALUE;
  *context = (CUcontext)current_context;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxPushCurrent_v2(CUcontext context) {
  if (!context || !valid_context(context)) return CUDA_ERROR_INVALID_CONTEXT;
  if (context_stack_size == sizeof(context_stack) / sizeof(context_stack[0])) return CUDA_ERROR_INVALID_VALUE;
  context_stack[context_stack_size++] = current_context;
  current_context = (macuda_context_t *)context;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxPopCurrent_v2(CUcontext *context) {
  if (context_stack_size == 0) return CUDA_ERROR_INVALID_CONTEXT;
  if (context) *context = (CUcontext)current_context;
  current_context = context_stack[--context_stack_size];
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetDevice(CUdevice *device) {
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  macuda_context_t *context = context_for_api();
  if (!context) return CUDA_ERROR_OUT_OF_MEMORY;
  *device = context->device;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetFlags(unsigned int *flags) {
  if (!flags) return CUDA_ERROR_INVALID_VALUE;
  macuda_context_t *context = context_for_api();
  if (!context) return CUDA_ERROR_OUT_OF_MEMORY;
  *flags = context->flags;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSynchronize(void) {
  CUresult result = ensure_initialized();
  if (result != CUDA_SUCCESS) return result;
  result = rpc_handle(MACUDA_WIRE_STREAM_SYNC, 0);
  if (result != CUDA_SUCCESS) return result;

  pthread_mutex_lock(&state_mutex);
  size_t count = 0;
  for (macuda_stream_t *stream = streams; stream; stream = stream->next) count++;
  uint64_t *ids = count ? malloc(count * sizeof(*ids)) : NULL;
  size_t index = 0;
  if (ids) for (macuda_stream_t *stream = streams; stream; stream = stream->next) ids[index++] = stream->id;
  pthread_mutex_unlock(&state_mutex);
  if (count && !ids) return CUDA_ERROR_OUT_OF_MEMORY;
  for (index = 0; index < count; index++) {
    result = rpc_handle(MACUDA_WIRE_STREAM_SYNC, ids[index]);
    if (result != CUDA_SUCCESS) break;
  }
  free(ids);
  return result;
}

CUresult CUDAAPI cuCtxSynchronize_v2(CUcontext context) {
  if (context && !valid_context(context)) return CUDA_ERROR_INVALID_CONTEXT;
  return cuCtxSynchronize();
}

CUresult CUDAAPI cuDevicePrimaryCtxRetain(CUcontext *context, CUdevice device) {
  if (!context) return CUDA_ERROR_INVALID_VALUE;
  CUresult result = check_device(device);
  if (result != CUDA_SUCCESS) return result;
  pthread_mutex_lock(&state_mutex);
  if (!primary_context) primary_context = (macuda_context_t *)make_context(device, 0, 1);
  *context = (CUcontext)primary_context;
  pthread_mutex_unlock(&state_mutex);
  return primary_context ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY;
}

CUresult CUDAAPI cuDevicePrimaryCtxGetState(CUdevice device, unsigned int *flags, int *active) {
  if (!flags || !active) return CUDA_ERROR_INVALID_VALUE;
  CUresult result = check_device(device);
  if (result != CUDA_SUCCESS) return result;
  pthread_mutex_lock(&state_mutex);
  *flags = primary_context ? primary_context->flags : 0;
  *active = primary_context != NULL;
  pthread_mutex_unlock(&state_mutex);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAlloc_v2(CUdeviceptr *pointer, size_t bytes) {
  if (!pointer || !bytes) return CUDA_ERROR_INVALID_VALUE;
  CUresult result = ensure_initialized();
  if (result != CUDA_SUCCESS) return result;
  macuda_wire_alloc_t request = { .bytes = macuda_wire_u64(bytes) };
  unsigned char *reply = NULL;
  uint32_t reply_bytes = 0;
  result = rpc_call(MACUDA_WIRE_MEM_ALLOC, &request, sizeof(request), &reply, &reply_bytes);
  if (result != CUDA_SUCCESS) return result;
  if (reply_bytes != sizeof(macuda_wire_handle_t)) {
    free(reply);
    return CUDA_ERROR_UNKNOWN;
  }
  macuda_wire_handle_t handle;
  memcpy(&handle, reply, sizeof(handle));
  free(reply);
  *pointer = macuda_wire_u64(handle.id);
  track_allocation(*pointer, bytes);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemFree_v2(CUdeviceptr pointer) {
  CUresult result = ensure_initialized();
  if (result != CUDA_SUCCESS) return result;
  macuda_wire_free_t request = { .device_ptr = macuda_wire_u64(pointer) };
  result = rpc_call(MACUDA_WIRE_MEM_FREE, &request, sizeof(request), NULL, NULL);
  if (result == CUDA_SUCCESS) untrack_allocation(pointer);
  return result;
}

CUresult CUDAAPI cuMemGetInfo_v2(size_t *free_bytes, size_t *total_bytes) {
  if (!free_bytes || !total_bytes) return CUDA_ERROR_INVALID_VALUE;
  CUresult result = ensure_initialized();
  if (result != CUDA_SUCCESS) return result;
  unsigned char *reply = NULL;
  uint32_t reply_bytes = 0;
  result = rpc_call(MACUDA_WIRE_MEM_INFO, NULL, 0, &reply, &reply_bytes);
  if (result != CUDA_SUCCESS) return result;
  if (reply_bytes != sizeof(macuda_wire_mem_info_t)) {
    free(reply);
    return CUDA_ERROR_UNKNOWN;
  }
  macuda_wire_mem_info_t info;
  memcpy(&info, reply, sizeof(info));
  free(reply);
  uint64_t free_value = macuda_wire_u64(info.free_bytes);
  uint64_t total_value = macuda_wire_u64(info.total_bytes);
  if (free_value > SIZE_MAX || total_value > SIZE_MAX) return CUDA_ERROR_UNKNOWN;
  *free_bytes = (size_t)free_value;
  *total_bytes = (size_t)total_value;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemGetAddressRange_v2(CUdeviceptr *base, size_t *bytes, CUdeviceptr pointer) {
  if (!base || !bytes) return CUDA_ERROR_INVALID_VALUE;
  macuda_allocation_t *allocation = NULL;
  if (!allocation_contains(pointer, &allocation)) return CUDA_ERROR_INVALID_VALUE;
  *base = allocation->base;
  *bytes = allocation->size;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAddressReserve(CUdeviceptr *ptr, size_t size, size_t alignment,
                                     CUdeviceptr addr, unsigned long long flags) {
  (void)ptr; (void)size; (void)alignment; (void)addr; (void)flags;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemAddressFree(CUdeviceptr ptr, size_t size) {
  (void)ptr; (void)size;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemCreate(CUmemGenericAllocationHandle *handle, size_t size,
                             const CUmemAllocationProp *prop, unsigned long long flags) {
  (void)size; (void)prop; (void)flags;
  if (handle) *handle = 0;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemRelease(CUmemGenericAllocationHandle handle) {
  (void)handle;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                          CUmemGenericAllocationHandle handle, unsigned long long flags) {
  (void)ptr; (void)size; (void)offset; (void)handle; (void)flags;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemUnmap(CUdeviceptr ptr, size_t size) {
  (void)ptr; (void)size;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc *desc, size_t count) {
  (void)ptr; (void)size; (void)desc; (void)count;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemGetAllocationGranularity(size_t *granularity,
                                               const CUmemAllocationProp *prop,
                                               CUmemAllocationGranularity_flags option) {
  (void)prop; (void)option;
  if (granularity) *granularity = 0;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemExportToShareableHandle(void *shareableHandle,
                                              CUmemGenericAllocationHandle handle,
                                              CUmemAllocationHandleType type,
                                              unsigned long long flags) {
  (void)shareableHandle; (void)handle; (void)type; (void)flags;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemImportFromShareableHandle(CUmemGenericAllocationHandle *handle,
                                                void *shareableHandle,
                                                CUmemAllocationHandleType type) {
  (void)shareableHandle; (void)type;
  if (handle) *handle = 0;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemRetainAllocationHandle(CUmemGenericAllocationHandle *handle, void *address) {
  (void)address;
  if (handle) *handle = 0;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp *prop,
                                                        CUmemGenericAllocationHandle handle) {
  (void)handle;
  if (prop) memset(prop, 0, sizeof(*prop));
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemcpyHtoDAsync_v2(CUdeviceptr destination, const void *source,
                                      size_t bytes, CUstream stream) {
  CUresult result = ensure_initialized();
  if (result != CUDA_SUCCESS) return result;
  uint64_t id;
  result = check_stream(stream, &id);
  return result == CUDA_SUCCESS ? memory_copy_htod(id, destination, source, bytes) : result;
}

CUresult CUDAAPI cuMemcpyDtoHAsync_v2(void *destination, CUdeviceptr source,
                                      size_t bytes, CUstream stream) {
  CUresult result = ensure_initialized();
  if (result != CUDA_SUCCESS) return result;
  uint64_t id;
  result = check_stream(stream, &id);
  return result == CUDA_SUCCESS ? memory_copy_dtoh(id, destination, source, bytes) : result;
}

CUresult CUDAAPI cuMemcpyDtoDAsync_v2(CUdeviceptr destination, CUdeviceptr source,
                                      size_t bytes, CUstream stream) {
  CUresult result = ensure_initialized();
  if (result != CUDA_SUCCESS) return result;
  uint64_t id;
  result = check_stream(stream, &id);
  return result == CUDA_SUCCESS ? memory_copy_dtod(id, destination, source, bytes) : result;
}

CUresult CUDAAPI cuMemcpyHtoD_v2(CUdeviceptr destination, const void *source, size_t bytes) {
  CUresult result = cuMemcpyHtoDAsync_v2(destination, source, bytes, NULL);
  return result == CUDA_SUCCESS ? cuStreamSynchronize(NULL) : result;
}

CUresult CUDAAPI cuMemcpyDtoH_v2(void *destination, CUdeviceptr source, size_t bytes) {
  CUresult result = cuMemcpyDtoHAsync_v2(destination, source, bytes, NULL);
  return result == CUDA_SUCCESS ? cuStreamSynchronize(NULL) : result;
}

CUresult CUDAAPI cuMemcpyDtoD_v2(CUdeviceptr destination, CUdeviceptr source, size_t bytes) {
  CUresult result = cuMemcpyDtoDAsync_v2(destination, source, bytes, NULL);
  return result == CUDA_SUCCESS ? cuStreamSynchronize(NULL) : result;
}

CUresult CUDAAPI cuMemsetD8Async(CUdeviceptr destination, unsigned char value, size_t count, CUstream stream) {
  CUresult result = ensure_initialized();
  if (result != CUDA_SUCCESS) return result;
  uint64_t id;
  result = check_stream(stream, &id);
  return result == CUDA_SUCCESS ? memory_set_byte(id, destination, value, count) : result;
}

CUresult CUDAAPI cuMemsetD16Async(CUdeviceptr destination, unsigned short value, size_t count, CUstream stream) {
  CUresult result = ensure_initialized();
  if (result != CUDA_SUCCESS) return result;
  uint64_t id;
  result = check_stream(stream, &id);
  return result == CUDA_SUCCESS ? memory_set_pattern(id, destination, &value, sizeof(value), count) : result;
}

CUresult CUDAAPI cuMemsetD32Async(CUdeviceptr destination, unsigned int value, size_t count, CUstream stream) {
  CUresult result = ensure_initialized();
  if (result != CUDA_SUCCESS) return result;
  uint64_t id;
  result = check_stream(stream, &id);
  return result == CUDA_SUCCESS ? memory_set_pattern(id, destination, &value, sizeof(value), count) : result;
}

CUresult CUDAAPI cuMemsetD8_v2(CUdeviceptr destination, unsigned char value, size_t count) {
  CUresult result = cuMemsetD8Async(destination, value, count, NULL);
  return result == CUDA_SUCCESS ? cuStreamSynchronize(NULL) : result;
}

CUresult CUDAAPI cuMemsetD16_v2(CUdeviceptr destination, unsigned short value, size_t count) {
  CUresult result = cuMemsetD16Async(destination, value, count, NULL);
  return result == CUDA_SUCCESS ? cuStreamSynchronize(NULL) : result;
}

CUresult CUDAAPI cuMemsetD32_v2(CUdeviceptr destination, unsigned int value, size_t count) {
  CUresult result = cuMemsetD32Async(destination, value, count, NULL);
  return result == CUDA_SUCCESS ? cuStreamSynchronize(NULL) : result;
}

CUresult CUDAAPI cuStreamWriteValue32_v2(CUstream stream, CUdeviceptr address,
                                         cuuint32_t value, unsigned int flags) {
  if (flags != 0) return CUDA_ERROR_NOT_SUPPORTED;
  return cuMemcpyHtoDAsync_v2(address, &value, sizeof(value), stream);
}

CUresult CUDAAPI cuStreamWriteValue32_v2_ptsz(CUstream stream, CUdeviceptr address,
                                              cuuint32_t value, unsigned int flags) {
  return cuStreamWriteValue32_v2(stream, address, value, flags);
}

CUresult CUDAAPI cuMemsetD32Async_ptsz(CUdeviceptr destination, unsigned int value,
                                       size_t count, CUstream stream) {
  return cuMemsetD32Async(destination, value, count, stream);
}

CUresult CUDAAPI cuMemsetD8Async_ptsz(CUdeviceptr destination, unsigned char value,
                                      size_t count, CUstream stream) {
  return cuMemsetD8Async(destination, value, count, stream);
}

CUresult CUDAAPI cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr destination, const void *source,
                                           size_t bytes, CUstream stream) {
  return cuMemcpyHtoDAsync_v2(destination, source, bytes, stream);
}

CUresult CUDAAPI cuMemcpyDtoHAsync_v2_ptsz(void *destination, CUdeviceptr source,
                                           size_t bytes, CUstream stream) {
  return cuMemcpyDtoHAsync_v2(destination, source, bytes, stream);
}

CUresult CUDAAPI cuMemcpyDtoDAsync_v2_ptsz(CUdeviceptr destination, CUdeviceptr source,
                                           size_t bytes, CUstream stream) {
  return cuMemcpyDtoDAsync_v2(destination, source, bytes, stream);
}

CUresult CUDAAPI cuMemAllocHost_v2(void **pointer, size_t bytes) {
  if (!pointer || !bytes) return CUDA_ERROR_INVALID_VALUE;
  void *memory = NULL;
  if (posix_memalign(&memory, 4096, bytes) != 0) return CUDA_ERROR_OUT_OF_MEMORY;
  macuda_host_allocation_t *item = malloc(sizeof(*item));
  if (!item) {
    free(memory);
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  item->base = memory;
  pthread_mutex_lock(&state_mutex);
  item->next = host_allocations;
  host_allocations = item;
  pthread_mutex_unlock(&state_mutex);
  *pointer = memory;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemFreeHost(void *pointer) {
  if (!pointer) return CUDA_SUCCESS;
  pthread_mutex_lock(&state_mutex);
  macuda_host_allocation_t **cursor = &host_allocations;
  while (*cursor && (*cursor)->base != pointer) cursor = &(*cursor)->next;
  if (!*cursor) {
    pthread_mutex_unlock(&state_mutex);
    return CUDA_ERROR_INVALID_VALUE;
  }
  macuda_host_allocation_t *item = *cursor;
  *cursor = item->next;
  pthread_mutex_unlock(&state_mutex);
  free(item->base);
  free(item);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemHostGetDevicePointer_v2(CUdeviceptr *devicePointer, void *hostPointer,
                                              unsigned int flags) {
  (void)hostPointer; (void)flags;
  if (devicePointer) *devicePointer = 0;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemHostRegister_v2(void *pointer, size_t bytes, unsigned int flags) {
  (void)pointer; (void)bytes; (void)flags;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemHostUnregister(void *pointer) {
  (void)pointer;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuMemAllocManaged(CUdeviceptr *pointer, size_t bytes, unsigned int flags) {
  (void)bytes; (void)flags;
  if (pointer) *pointer = 0;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuStreamCreate(CUstream *stream, unsigned int flags) {
  if (!stream) return CUDA_ERROR_INVALID_VALUE;
  CUresult result = ensure_initialized();
  if (result != CUDA_SUCCESS) return result;
  if (flags & ~CU_STREAM_NON_BLOCKING) return CUDA_ERROR_INVALID_VALUE;
  unsigned char *reply = NULL;
  uint32_t reply_bytes = 0;
  result = rpc_call(MACUDA_WIRE_STREAM_CREATE, NULL, 0, &reply, &reply_bytes);
  if (result != CUDA_SUCCESS) return result;
  if (reply_bytes != sizeof(macuda_wire_handle_t)) {
    free(reply);
    return CUDA_ERROR_UNKNOWN;
  }
  macuda_wire_handle_t handle;
  memcpy(&handle, reply, sizeof(handle));
  free(reply);
  macuda_stream_t *created = calloc(1, sizeof(*created));
  if (!created) {
    (void)rpc_handle(MACUDA_WIRE_STREAM_DESTROY, macuda_wire_u64(handle.id));
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  created->magic = MACUDA_STREAM_MAGIC;
  created->id = macuda_wire_u64(handle.id);
  created->context = context_for_api();
  pthread_mutex_lock(&state_mutex);
  created->next = streams;
  streams = created;
  pthread_mutex_unlock(&state_mutex);
  *stream = (CUstream)created;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamCreateWithPriority(CUstream *stream, unsigned int flags, int priority) {
  (void)priority;
  return cuStreamCreate(stream, flags);
}

CUresult CUDAAPI cuStreamDestroy_v2(CUstream stream) {
  uint64_t id;
  CUresult result = check_stream(stream, &id);
  if (result != CUDA_SUCCESS) return result;
  if (id == 0) return CUDA_SUCCESS;
  result = rpc_handle(MACUDA_WIRE_STREAM_DESTROY, id);
  if (result != CUDA_SUCCESS) return result;
  pthread_mutex_lock(&state_mutex);
  macuda_stream_t **cursor = &streams;
  while (*cursor && *cursor != (macuda_stream_t *)stream) cursor = &(*cursor)->next;
  if (*cursor) *cursor = (*cursor)->next;
  pthread_mutex_unlock(&state_mutex);
  ((macuda_stream_t *)stream)->magic = 0;
  free(stream);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamSynchronize(CUstream stream) {
  uint64_t id;
  CUresult result = check_stream(stream, &id);
  return result == CUDA_SUCCESS ? rpc_handle(MACUDA_WIRE_STREAM_SYNC, id) : result;
}

CUresult CUDAAPI cuStreamQuery(CUstream stream) {
  return cuStreamSynchronize(stream);
}

CUresult CUDAAPI cuStreamWaitEvent(CUstream stream, CUevent event, unsigned int flags) {
  if (flags != 0) return CUDA_ERROR_INVALID_VALUE;
  CUresult result = check_stream(stream, NULL);
  if (result != CUDA_SUCCESS) return result;
  uint64_t id = event_id(event);
  if (id == UINT64_MAX) return CUDA_ERROR_INVALID_HANDLE;
  macuda_wire_event_t request = { .event_id = macuda_wire_u64(id) };
  return rpc_call(MACUDA_WIRE_EVENT_SYNC, &request, sizeof(request), NULL, NULL);
}

CUresult CUDAAPI cuStreamSynchronize_ptsz(CUstream stream) {
  return cuStreamSynchronize(stream);
}

CUresult CUDAAPI cuStreamQuery_ptsz(CUstream stream) {
  return cuStreamQuery(stream);
}

CUresult CUDAAPI cuStreamWaitEvent_ptsz(CUstream stream, CUevent event, unsigned int flags) {
  return cuStreamWaitEvent(stream, event, flags);
}

CUresult CUDAAPI cuEventCreate(CUevent *event, unsigned int flags) {
  if (!event) return CUDA_ERROR_INVALID_VALUE;
  CUresult result = ensure_initialized();
  if (result != CUDA_SUCCESS) return result;
  unsigned char *reply = NULL;
  uint32_t reply_bytes = 0;
  result = rpc_call(MACUDA_WIRE_EVENT_CREATE, NULL, 0, &reply, &reply_bytes);
  if (result != CUDA_SUCCESS) return result;
  if (reply_bytes != sizeof(macuda_wire_handle_t)) {
    free(reply);
    return CUDA_ERROR_UNKNOWN;
  }
  macuda_wire_handle_t handle;
  memcpy(&handle, reply, sizeof(handle));
  free(reply);
  macuda_event_t *created = calloc(1, sizeof(*created));
  if (!created) {
    (void)rpc_handle(MACUDA_WIRE_EVENT_DESTROY, macuda_wire_u64(handle.id));
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  created->magic = MACUDA_EVENT_MAGIC;
  created->id = macuda_wire_u64(handle.id);
  created->context = context_for_api();
  *event = (CUevent)created;
  (void)flags;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventDestroy_v2(CUevent event) {
  uint64_t id = event_id(event);
  if (id == UINT64_MAX) return CUDA_ERROR_INVALID_HANDLE;
  CUresult result = rpc_handle(MACUDA_WIRE_EVENT_DESTROY, id);
  if (result == CUDA_SUCCESS) {
    ((macuda_event_t *)event)->magic = 0;
    free(event);
  }
  return result;
}

CUresult CUDAAPI cuEventRecord(CUevent event, CUstream stream) {
  uint64_t sid;
  CUresult result = check_stream(stream, &sid);
  if (result != CUDA_SUCCESS) return result;
  uint64_t eid = event_id(event);
  if (eid == UINT64_MAX) return CUDA_ERROR_INVALID_HANDLE;
  macuda_wire_event_record_t request = {
    .stream_id = macuda_wire_u64(sid),
    .event_id = macuda_wire_u64(eid),
  };
  return rpc_call(MACUDA_WIRE_EVENT_RECORD, &request, sizeof(request), NULL, NULL);
}

CUresult CUDAAPI cuEventRecordWithFlags(CUevent event, CUstream stream, unsigned int flags) {
  if (flags != 0) return CUDA_ERROR_INVALID_VALUE;
  return cuEventRecord(event, stream);
}

CUresult CUDAAPI cuEventQuery(CUevent event) {
  uint64_t id = event_id(event);
  if (id == UINT64_MAX) return CUDA_ERROR_INVALID_HANDLE;
  macuda_wire_event_t request = { .event_id = macuda_wire_u64(id) };
  unsigned char *reply = NULL;
  uint32_t reply_bytes = 0;
  CUresult result = rpc_call(MACUDA_WIRE_EVENT_QUERY, &request, sizeof(request), &reply, &reply_bytes);
  if (result != CUDA_SUCCESS) return result;
  if (reply_bytes != sizeof(uint32_t)) {
    free(reply);
    return CUDA_ERROR_UNKNOWN;
  }
  uint32_t complete;
  memcpy(&complete, reply, sizeof(complete));
  free(reply);
  return macuda_wire_u32(complete) ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
}

CUresult CUDAAPI cuEventSynchronize(CUevent event) {
  uint64_t id = event_id(event);
  if (id == UINT64_MAX) return CUDA_ERROR_INVALID_HANDLE;
  macuda_wire_event_t request = { .event_id = macuda_wire_u64(id) };
  return rpc_call(MACUDA_WIRE_EVENT_SYNC, &request, sizeof(request), NULL, NULL);
}

CUresult CUDAAPI cuEventElapsedTime_v2(float *milliseconds, CUevent start, CUevent end) {
  (void)start; (void)end;
  if (milliseconds) *milliseconds = 0.0f;
  return CUDA_ERROR_NOT_SUPPORTED;
}

static void decode_kernel_info(macuda_wire_kernel_info_t *info) {
  info->num_params = macuda_wire_u32(info->num_params);
  info->param_base = macuda_wire_u32(info->param_base);
  info->regs = macuda_wire_u32(info->regs);
  info->static_smem = macuda_wire_u32(info->static_smem);
  info->max_threads = macuda_wire_u32(info->max_threads);
  info->attr_reported = macuda_wire_u32(info->attr_reported);
  info->const_size_bytes = (int32_t)macuda_wire_u32((uint32_t)info->const_size_bytes);
  info->local_size_bytes = (int32_t)macuda_wire_u32((uint32_t)info->local_size_bytes);
  info->ptx_version = (int32_t)macuda_wire_u32((uint32_t)info->ptx_version);
  info->cache_mode_ca = (int32_t)macuda_wire_u32((uint32_t)info->cache_mode_ca);
  info->cluster_size_must_be_set = (int32_t)macuda_wire_u32((uint32_t)info->cluster_size_must_be_set);
  for (size_t index = 0; index < MACUDA_WIRE_MAX_PARAMS; index++) {
    info->params[index].offset = macuda_wire_u32(info->params[index].offset);
    info->params[index].size = macuda_wire_u32(info->params[index].size);
  }
  for (size_t index = 0; index < 3; index++)
    info->required_cluster[index] = (int32_t)macuda_wire_u32((uint32_t)info->required_cluster[index]);
}

static CUresult name_rpc(uint16_t opcode, uint64_t module_id, const char *name,
                         unsigned char **reply, uint32_t *reply_bytes) {
  if (!name) return CUDA_ERROR_INVALID_VALUE;
  size_t name_bytes = strlen(name) + 1;
  if (name_bytes > UINT32_MAX - sizeof(macuda_wire_name_t) ||
      name_bytes + sizeof(macuda_wire_name_t) > MACUDA_WIRE_MAX_PAYLOAD)
    return CUDA_ERROR_INVALID_VALUE;
  size_t total = sizeof(macuda_wire_name_t) + name_bytes;
  unsigned char *payload = malloc(total);
  if (!payload) return CUDA_ERROR_OUT_OF_MEMORY;
  macuda_wire_name_t request = {
    .module_id = macuda_wire_u64(module_id),
    .name_bytes = macuda_wire_u32((uint32_t)name_bytes),
  };
  memcpy(payload, &request, sizeof(request));
  memcpy(payload + sizeof(request), name, name_bytes);
  CUresult result = rpc_call(opcode, payload, (uint32_t)total, reply, reply_bytes);
  free(payload);
  return result;
}

CUresult CUDAAPI cuModuleLoadData(CUmodule *module, const void *image) {
  CUresult result = ensure_initialized();
  return result == CUDA_SUCCESS ? module_load_raw(image, module) : result;
}

CUresult CUDAAPI cuModuleLoadDataEx(CUmodule *module, const void *image,
                                    unsigned int optionCount, CUjit_option *options,
                                    void **optionValues) {
  (void)optionCount; (void)options; (void)optionValues;
  return cuModuleLoadData(module, image);
}

CUresult CUDAAPI cuModuleLoad(CUmodule *module, const char *path) {
  CUresult result = ensure_initialized();
  return result == CUDA_SUCCESS ? load_file(path, module) : result;
}

CUresult CUDAAPI cuModuleUnload(CUmodule module) {
  if (!module) return CUDA_ERROR_INVALID_HANDLE;
  macuda_module_t *remote = (macuda_module_t *)module;
  if (remote->magic != MACUDA_MODULE_MAGIC) return CUDA_ERROR_INVALID_HANDLE;
  CUresult result = rpc_handle(MACUDA_WIRE_MODULE_UNLOAD, remote->id);
  if (result != CUDA_SUCCESS) return result;
  pthread_mutex_lock(&state_mutex);
  macuda_module_t **cursor = &modules;
  while (*cursor && *cursor != remote) cursor = &(*cursor)->next;
  if (*cursor) *cursor = remote->next;
  pthread_mutex_unlock(&state_mutex);
  macuda_function_t *function = remote->functions;
  while (function) {
    macuda_function_t *next = function->next;
    function->magic = 0;
    free(function);
    function = next;
  }
  remote->magic = 0;
  free(remote);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleGetFunction(CUfunction *function, CUmodule module, const char *name) {
  if (!function || !module) return CUDA_ERROR_INVALID_VALUE;
  macuda_module_t *remote_module = (macuda_module_t *)module;
  if (remote_module->magic != MACUDA_MODULE_MAGIC) return CUDA_ERROR_INVALID_HANDLE;
  unsigned char *reply = NULL;
  uint32_t reply_bytes = 0;
  CUresult result = name_rpc(MACUDA_WIRE_FUNCTION_GET, remote_module->id, name, &reply, &reply_bytes);
  if (result != CUDA_SUCCESS) return result;
  if (reply_bytes != sizeof(macuda_wire_handle_t) + sizeof(macuda_wire_kernel_info_t)) {
    free(reply);
    return CUDA_ERROR_UNKNOWN;
  }
  macuda_wire_handle_t handle;
  macuda_wire_kernel_info_t info;
  memcpy(&handle, reply, sizeof(handle));
  memcpy(&info, reply + sizeof(handle), sizeof(info));
  free(reply);
  handle.id = macuda_wire_u64(handle.id);
  decode_kernel_info(&info);
  if (info.num_params > MACUDA_WIRE_MAX_PARAMS) return CUDA_ERROR_INVALID_IMAGE;

  macuda_function_t *created = calloc(1, sizeof(*created));
  if (!created) return CUDA_ERROR_OUT_OF_MEMORY;
  created->magic = MACUDA_FUNCTION_MAGIC;
  created->id = handle.id;
  created->module = remote_module;
  created->info = info;
  // The 48 KB per-block default is not the opt-in ceiling: like real CUDA, sharedMemPerBlockOptin is
  // the per-SM configuration minus the 1 KB driver reserve, and a kernel may opt in up to that. Using
  // max_shared_per_block here rejected every cuFuncSetAttribute above 48 KB even though tinynv's QMD
  // accepts up to TINYNV_SMEM_MAX_PER_BLOCK (100 KB on Ada/Blackwell).
  uint32_t optin = device_props.max_shared_per_sm > 1024
      ? device_props.max_shared_per_sm - 1024 : device_props.max_shared_per_block;
  created->max_dynamic_smem = optin > info.static_smem ? optin - info.static_smem : 0;
  pthread_mutex_lock(&state_mutex);
  created->next = remote_module->functions;
  remote_module->functions = created;
  pthread_mutex_unlock(&state_mutex);
  *function = (CUfunction)created;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleGetGlobal_v2(CUdeviceptr *pointer, size_t *bytes,
                                      CUmodule module, const char *name) {
  if (!pointer || !bytes || !module) return CUDA_ERROR_INVALID_VALUE;
  macuda_module_t *remote_module = (macuda_module_t *)module;
  if (remote_module->magic != MACUDA_MODULE_MAGIC) return CUDA_ERROR_INVALID_HANDLE;
  unsigned char *reply = NULL;
  uint32_t reply_bytes = 0;
  CUresult result = name_rpc(MACUDA_WIRE_GLOBAL_GET, remote_module->id, name, &reply, &reply_bytes);
  if (result != CUDA_SUCCESS) return result;
  if (reply_bytes != sizeof(macuda_wire_global_t)) {
    free(reply);
    return CUDA_ERROR_UNKNOWN;
  }
  macuda_wire_global_t global;
  memcpy(&global, reply, sizeof(global));
  free(reply);
  uint64_t size = macuda_wire_u64(global.bytes);
  if (size > SIZE_MAX) return CUDA_ERROR_UNKNOWN;
  *pointer = macuda_wire_u64(global.device_ptr);
  *bytes = (size_t)size;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncGetAttribute(int *value, CUfunction_attribute attribute, CUfunction function) {
  if (!value) return CUDA_ERROR_INVALID_VALUE;
  macuda_function_t *remote;
  CUresult result = check_function(function, &remote);
  if (result != CUDA_SUCCESS) return result;
  switch (attribute) {
    case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *value = (int)remote->info.max_threads; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: *value = (int)remote->info.static_smem; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_NUM_REGS: *value = (int)remote->info.regs; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:
      if (!(remote->info.attr_reported & (1u << 2))) return CUDA_ERROR_NOT_SUPPORTED;
      *value = remote->info.const_size_bytes; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:
      if (!(remote->info.attr_reported & (1u << 3))) return CUDA_ERROR_NOT_SUPPORTED;
      *value = remote->info.local_size_bytes; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_PTX_VERSION:
      if (!(remote->info.attr_reported & (1u << 5))) return CUDA_ERROR_NOT_SUPPORTED;
      *value = remote->info.ptx_version; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_CACHE_MODE_CA:
      if (!(remote->info.attr_reported & (1u << 7))) return CUDA_ERROR_NOT_SUPPORTED;
      *value = remote->info.cache_mode_ca; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: *value = (int)remote->max_dynamic_smem; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: *value = -1; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET:
      if (!(remote->info.attr_reported & (1u << 10))) return CUDA_ERROR_NOT_SUPPORTED;
      *value = remote->info.cluster_size_must_be_set; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH:
      if (!(remote->info.attr_reported & (1u << 11))) return CUDA_ERROR_NOT_SUPPORTED;
      *value = remote->info.required_cluster[0]; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT:
      if (!(remote->info.attr_reported & (1u << 12))) return CUDA_ERROR_NOT_SUPPORTED;
      *value = remote->info.required_cluster[1]; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH:
      if (!(remote->info.attr_reported & (1u << 13))) return CUDA_ERROR_NOT_SUPPORTED;
      *value = remote->info.required_cluster[2]; return CUDA_SUCCESS;
    default: return CUDA_ERROR_NOT_SUPPORTED;
  }
}

CUresult CUDAAPI cuFuncSetAttribute(CUfunction function, CUfunction_attribute attribute, int value) {
  macuda_function_t *remote;
  CUresult result = check_function(function, &remote);
  if (result != CUDA_SUCCESS) return result;
  if (attribute != CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) return CUDA_ERROR_NOT_SUPPORTED;
  if (value < 0 || (uint32_t)value > remote->max_dynamic_smem) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncGetParamInfo(CUfunction function, size_t index,
                                    size_t *offset, size_t *size) {
  macuda_function_t *remote;
  CUresult result = check_function(function, &remote);
  if (result != CUDA_SUCCESS) return result;
  if (!offset || !size) return CUDA_ERROR_INVALID_VALUE;
  if (index >= remote->info.num_params) return CUDA_ERROR_INVALID_VALUE;
  *offset = remote->info.params[index].offset;
  *size = remote->info.params[index].size;
  return CUDA_SUCCESS;
}

static CUresult launch_function(macuda_function_t *function, unsigned int grid_x,
                                unsigned int grid_y, unsigned int grid_z,
                                unsigned int block_x, unsigned int block_y,
                                unsigned int block_z, unsigned int shared_bytes,
                                CUstream stream, void **kernel_params, void **extra) {
  if (kernel_params && extra) return CUDA_ERROR_INVALID_VALUE;
  if (shared_bytes > UINT32_MAX) return CUDA_ERROR_INVALID_VALUE;
  uint64_t stream_value;
  CUresult result = check_stream(stream, &stream_value);
  if (result != CUDA_SUCCESS) return result;

  size_t parameter_bytes = 0;
  for (uint32_t index = 0; index < function->info.num_params; index++) {
    size_t end = (size_t)function->info.params[index].offset + function->info.params[index].size;
    if (end < function->info.params[index].offset || end > MACUDA_WIRE_MAX_PAYLOAD) return CUDA_ERROR_INVALID_IMAGE;
    if (end > parameter_bytes) parameter_bytes = end;
  }
  unsigned char *parameters = calloc(parameter_bytes ? parameter_bytes : 1, 1);
  if (!parameters) return CUDA_ERROR_OUT_OF_MEMORY;

  if (kernel_params) {
    for (uint32_t index = 0; index < function->info.num_params; index++) {
      uint32_t offset = function->info.params[index].offset;
      uint32_t size = function->info.params[index].size;
      if (!kernel_params[index]) {
        free(parameters);
        return CUDA_ERROR_INVALID_VALUE;
      }
      memcpy(parameters + offset, kernel_params[index], size);
    }
  } else if (extra) {
    void *buffer = NULL;
    size_t buffer_size = 0;
    for (unsigned int index = 0; extra[index] != CU_LAUNCH_PARAM_END; index += 2) {
      if (!extra[index] || !extra[index + 1]) {
        free(parameters);
        return CUDA_ERROR_INVALID_VALUE;
      }
      if (extra[index] == CU_LAUNCH_PARAM_BUFFER_POINTER) buffer = extra[index + 1];
      else if (extra[index] == CU_LAUNCH_PARAM_BUFFER_SIZE) buffer_size = *(size_t *)extra[index + 1];
      else {
        free(parameters);
        return CUDA_ERROR_INVALID_VALUE;
      }
    }
    if (!buffer || buffer_size < parameter_bytes) {
      free(parameters);
      return CUDA_ERROR_INVALID_VALUE;
    }
    memcpy(parameters, buffer, parameter_bytes);
  } else if (parameter_bytes != 0) {
    free(parameters);
    return CUDA_ERROR_INVALID_VALUE;
  }

  size_t payload_bytes = sizeof(macuda_wire_launch_t) + parameter_bytes;
  if (payload_bytes > MACUDA_WIRE_MAX_PAYLOAD) {
    free(parameters);
    return CUDA_ERROR_INVALID_VALUE;
  }
  unsigned char *payload = malloc(payload_bytes ? payload_bytes : 1);
  if (!payload) {
    free(parameters);
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  macuda_wire_launch_t launch = {
    .stream_id = macuda_wire_u64(stream_value),
    .function_id = macuda_wire_u64(function->id),
    .grid = { macuda_wire_u32(grid_x), macuda_wire_u32(grid_y), macuda_wire_u32(grid_z) },
    .block = { macuda_wire_u32(block_x), macuda_wire_u32(block_y), macuda_wire_u32(block_z) },
    .dynamic_smem = macuda_wire_u32(shared_bytes),
    .params_bytes = macuda_wire_u32((uint32_t)parameter_bytes),
  };
  memcpy(payload, &launch, sizeof(launch));
  if (parameter_bytes) memcpy(payload + sizeof(launch), parameters, parameter_bytes);
  result = rpc_call(MACUDA_WIRE_LAUNCH, payload, (uint32_t)payload_bytes, NULL, NULL);
  free(payload);
  free(parameters);
  return result;
}

CUresult CUDAAPI cuLaunchKernel(CUfunction function,
                                unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                unsigned int sharedMemBytes, CUstream stream,
                                void **kernelParams, void **extra) {
  macuda_function_t *remote;
  CUresult result = check_function(function, &remote);
  if (result != CUDA_SUCCESS) return result;
  return launch_function(remote, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY,
                         blockDimZ, sharedMemBytes, stream, kernelParams, extra);
}

CUresult CUDAAPI cuLaunchKernel_ptsz(CUfunction function,
                                     unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                     unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                     unsigned int sharedMemBytes, CUstream stream,
                                     void **kernelParams, void **extra) {
  return cuLaunchKernel(function, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY,
                        blockDimZ, sharedMemBytes, stream, kernelParams, extra);
}

CUresult CUDAAPI cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction function,
                                  void **kernelParams, void **extra) {
  if (!config) return CUDA_ERROR_INVALID_VALUE;
  if (config->numAttrs != 0) return CUDA_ERROR_NOT_SUPPORTED;
  return cuLaunchKernel(function, config->gridDimX, config->gridDimY, config->gridDimZ,
                        config->blockDimX, config->blockDimY, config->blockDimZ,
                        (unsigned int)config->sharedMemBytes, config->hStream,
                        kernelParams, extra);
}

CUresult CUDAAPI cuLaunchKernelEx_ptsz(const CUlaunchConfig *config, CUfunction function,
                                       void **kernelParams, void **extra) {
  return cuLaunchKernelEx(config, function, kernelParams, extra);
}

CUresult CUDAAPI cuLaunchCooperativeKernel(CUfunction function,
                                           unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                           unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                           unsigned int sharedMemBytes, CUstream stream,
                                           void **kernelParams) {
  (void)function; (void)gridDimX; (void)gridDimY; (void)gridDimZ;
  (void)blockDimX; (void)blockDimY; (void)blockDimZ; (void)sharedMemBytes;
  (void)stream; (void)kernelParams;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuLaunchCooperativeKernel_ptsz(CUfunction function,
                                                unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                                unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                                unsigned int sharedMemBytes, CUstream stream,
                                                void **kernelParams) {
  return cuLaunchCooperativeKernel(function, gridDimX, gridDimY, gridDimZ,
                                   blockDimX, blockDimY, blockDimZ, sharedMemBytes,
                                   stream, kernelParams);
}

CUresult CUDAAPI cuOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, CUfunction function,
                                                             int blockSize, size_t dynamicSMemSize) {
  (void)function; (void)blockSize; (void)dynamicSMemSize;
  if (numBlocks) *numBlocks = 0;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuGetErrorString(CUresult error, const char **message) {
  if (!message) return CUDA_ERROR_INVALID_VALUE;
  switch (error) {
    case CUDA_SUCCESS: *message = "no error"; break;
    case CUDA_ERROR_INVALID_VALUE: *message = "invalid value"; break;
    case CUDA_ERROR_OUT_OF_MEMORY: *message = "out of memory"; break;
    case CUDA_ERROR_NOT_INITIALIZED: *message = "driver not initialized"; break;
    case CUDA_ERROR_DEINITIALIZED: *message = "driver deinitialized"; break;
    case CUDA_ERROR_NO_DEVICE: *message = "no CUDA device"; break;
    case CUDA_ERROR_INVALID_DEVICE: *message = "invalid device"; break;
    case CUDA_ERROR_INVALID_CONTEXT: *message = "invalid context"; break;
    case CUDA_ERROR_INVALID_HANDLE: *message = "invalid handle"; break;
    case CUDA_ERROR_NOT_READY: *message = "not ready"; break;
    case CUDA_ERROR_LAUNCH_FAILED: *message = "kernel launch failed"; break;
    case CUDA_ERROR_NOT_SUPPORTED: *message = "not supported by the macuda remote driver"; break;
    default: *message = "unknown CUDA driver error"; break;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGetErrorName(CUresult error, const char **name) {
  if (!name) return CUDA_ERROR_INVALID_VALUE;
  switch (error) {
    case CUDA_SUCCESS: *name = "CUDA_SUCCESS"; break;
    case CUDA_ERROR_INVALID_VALUE: *name = "CUDA_ERROR_INVALID_VALUE"; break;
    case CUDA_ERROR_OUT_OF_MEMORY: *name = "CUDA_ERROR_OUT_OF_MEMORY"; break;
    case CUDA_ERROR_NOT_INITIALIZED: *name = "CUDA_ERROR_NOT_INITIALIZED"; break;
    case CUDA_ERROR_DEINITIALIZED: *name = "CUDA_ERROR_DEINITIALIZED"; break;
    case CUDA_ERROR_NO_DEVICE: *name = "CUDA_ERROR_NO_DEVICE"; break;
    case CUDA_ERROR_INVALID_DEVICE: *name = "CUDA_ERROR_INVALID_DEVICE"; break;
    case CUDA_ERROR_INVALID_CONTEXT: *name = "CUDA_ERROR_INVALID_CONTEXT"; break;
    case CUDA_ERROR_INVALID_HANDLE: *name = "CUDA_ERROR_INVALID_HANDLE"; break;
    case CUDA_ERROR_NOT_READY: *name = "CUDA_ERROR_NOT_READY"; break;
    case CUDA_ERROR_LAUNCH_FAILED: *name = "CUDA_ERROR_LAUNCH_FAILED"; break;
    case CUDA_ERROR_NOT_SUPPORTED: *name = "CUDA_ERROR_NOT_SUPPORTED"; break;
    default: *name = "CUDA_ERROR_UNKNOWN"; break;
  }
  return CUDA_SUCCESS;
}

static void *procedure_address(const char *name) {
  if (!name) return NULL;
#define MACUDA_ALIAS(public_name, implementation) \
  if (strcmp(name, public_name) == 0) return (void *)(uintptr_t)&implementation
  MACUDA_ALIAS("cuDeviceTotalMem", cuDeviceTotalMem_v2);
  MACUDA_ALIAS("cuCtxCreate", cuCtxCreate_v4);
  MACUDA_ALIAS("cuCtxDestroy", cuCtxDestroy_v2);
  MACUDA_ALIAS("cuCtxPushCurrent", cuCtxPushCurrent_v2);
  MACUDA_ALIAS("cuCtxPopCurrent", cuCtxPopCurrent_v2);
  MACUDA_ALIAS("cuMemAlloc", cuMemAlloc_v2);
  MACUDA_ALIAS("cuMemFree", cuMemFree_v2);
  MACUDA_ALIAS("cuMemGetInfo", cuMemGetInfo_v2);
  MACUDA_ALIAS("cuMemGetAddressRange", cuMemGetAddressRange_v2);
  MACUDA_ALIAS("cuMemcpyHtoD", cuMemcpyHtoD_v2);
  MACUDA_ALIAS("cuMemcpyDtoH", cuMemcpyDtoH_v2);
  MACUDA_ALIAS("cuMemcpyDtoD", cuMemcpyDtoD_v2);
  MACUDA_ALIAS("cuMemcpyHtoDAsync", cuMemcpyHtoDAsync_v2);
  MACUDA_ALIAS("cuMemcpyDtoHAsync", cuMemcpyDtoHAsync_v2);
  MACUDA_ALIAS("cuMemcpyDtoDAsync", cuMemcpyDtoDAsync_v2);
  MACUDA_ALIAS("cuMemsetD8", cuMemsetD8_v2);
  MACUDA_ALIAS("cuMemsetD16", cuMemsetD16_v2);
  MACUDA_ALIAS("cuMemsetD32", cuMemsetD32_v2);
  MACUDA_ALIAS("cuMemAllocHost", cuMemAllocHost_v2);
  MACUDA_ALIAS("cuMemHostGetDevicePointer", cuMemHostGetDevicePointer_v2);
  MACUDA_ALIAS("cuMemHostRegister", cuMemHostRegister_v2);
  MACUDA_ALIAS("cuModuleGetGlobal", cuModuleGetGlobal_v2);
  MACUDA_ALIAS("cuStreamDestroy", cuStreamDestroy_v2);
  MACUDA_ALIAS("cuEventDestroy", cuEventDestroy_v2);
  MACUDA_ALIAS("cuEventElapsedTime", cuEventElapsedTime_v2);
  MACUDA_ALIAS("cuStreamWriteValue32", cuStreamWriteValue32_v2);
  MACUDA_ALIAS("cuGetProcAddress", cuGetProcAddress_v2);
  MACUDA_ALIAS("cuGetProcAddress_v2", cuGetProcAddress_v2);
#undef MACUDA_ALIAS
#define MACUDA_PROC(symbol) if (strcmp(name, #symbol) == 0) return (void *)(uintptr_t)&symbol
  MACUDA_PROC(cuInit);
  MACUDA_PROC(cuDriverGetVersion);
  MACUDA_PROC(cuDeviceGetCount);
  MACUDA_PROC(cuDeviceGet);
  MACUDA_PROC(cuDeviceGetName);
  MACUDA_PROC(cuDeviceTotalMem_v2);
  MACUDA_PROC(cuDeviceGetAttribute);
  MACUDA_PROC(cuCtxCreate_v4);
  MACUDA_PROC(cuCtxCreate_v3);
  MACUDA_PROC(cuCtxCreate_v2);
  MACUDA_PROC(cuCtxDestroy_v2);
  MACUDA_PROC(cuCtxSetCurrent);
  MACUDA_PROC(cuCtxGetCurrent);
  MACUDA_PROC(cuCtxPushCurrent_v2);
  MACUDA_PROC(cuCtxPopCurrent_v2);
  MACUDA_PROC(cuCtxGetDevice);
  MACUDA_PROC(cuCtxGetFlags);
  MACUDA_PROC(cuCtxSynchronize);
  MACUDA_PROC(cuDevicePrimaryCtxRetain);
  MACUDA_PROC(cuDevicePrimaryCtxGetState);
  MACUDA_PROC(cuMemAlloc_v2);
  MACUDA_PROC(cuMemFree_v2);
  MACUDA_PROC(cuMemGetInfo_v2);
  MACUDA_PROC(cuMemGetAddressRange_v2);
  MACUDA_PROC(cuMemAddressReserve);
  MACUDA_PROC(cuMemAddressFree);
  MACUDA_PROC(cuMemCreate);
  MACUDA_PROC(cuMemRelease);
  MACUDA_PROC(cuMemMap);
  MACUDA_PROC(cuMemUnmap);
  MACUDA_PROC(cuMemSetAccess);
  MACUDA_PROC(cuMemGetAllocationGranularity);
  MACUDA_PROC(cuMemExportToShareableHandle);
  MACUDA_PROC(cuMemImportFromShareableHandle);
  MACUDA_PROC(cuMemRetainAllocationHandle);
  MACUDA_PROC(cuMemGetAllocationPropertiesFromHandle);
  MACUDA_PROC(cuMemcpyHtoD_v2);
  MACUDA_PROC(cuMemcpyDtoH_v2);
  MACUDA_PROC(cuMemcpyDtoD_v2);
  MACUDA_PROC(cuMemcpyHtoDAsync_v2);
  MACUDA_PROC(cuMemcpyDtoHAsync_v2);
  MACUDA_PROC(cuMemcpyDtoDAsync_v2);
  MACUDA_PROC(cuMemsetD8_v2);
  MACUDA_PROC(cuMemsetD16_v2);
  MACUDA_PROC(cuMemsetD32_v2);
  MACUDA_PROC(cuMemsetD8Async);
  MACUDA_PROC(cuMemsetD16Async);
  MACUDA_PROC(cuMemsetD32Async);
  MACUDA_PROC(cuMemsetD32Async_ptsz);
  MACUDA_PROC(cuStreamWriteValue32_v2);
  MACUDA_PROC(cuStreamWriteValue32_v2_ptsz);
  MACUDA_PROC(cuMemAllocHost_v2);
  MACUDA_PROC(cuMemFreeHost);
  MACUDA_PROC(cuMemHostGetDevicePointer_v2);
  MACUDA_PROC(cuMemHostRegister_v2);
  MACUDA_PROC(cuMemHostUnregister);
  MACUDA_PROC(cuMemAllocManaged);
  MACUDA_PROC(cuStreamCreate);
  MACUDA_PROC(cuStreamCreateWithPriority);
  MACUDA_PROC(cuStreamDestroy_v2);
  MACUDA_PROC(cuStreamSynchronize);
  MACUDA_PROC(cuStreamSynchronize_ptsz);
  MACUDA_PROC(cuStreamQuery);
  MACUDA_PROC(cuStreamQuery_ptsz);
  MACUDA_PROC(cuStreamWaitEvent);
  MACUDA_PROC(cuStreamWaitEvent_ptsz);
  MACUDA_PROC(cuEventCreate);
  MACUDA_PROC(cuEventDestroy_v2);
  MACUDA_PROC(cuEventRecord);
  MACUDA_PROC(cuEventRecordWithFlags);
  MACUDA_PROC(cuEventQuery);
  MACUDA_PROC(cuEventSynchronize);
  MACUDA_PROC(cuEventElapsedTime_v2);
  MACUDA_PROC(cuGetProcAddress_v2);
  MACUDA_PROC(cuModuleLoad);
  MACUDA_PROC(cuModuleLoadData);
  MACUDA_PROC(cuModuleLoadDataEx);
  MACUDA_PROC(cuModuleUnload);
  MACUDA_PROC(cuModuleGetFunction);
  MACUDA_PROC(cuModuleGetGlobal_v2);
  MACUDA_PROC(cuFuncGetAttribute);
  MACUDA_PROC(cuFuncSetAttribute);
  MACUDA_PROC(cuFuncGetParamInfo);
  MACUDA_PROC(cuLaunchKernel);
  MACUDA_PROC(cuLaunchKernel_ptsz);
  MACUDA_PROC(cuLaunchKernelEx);
  MACUDA_PROC(cuLaunchKernelEx_ptsz);
  MACUDA_PROC(cuLaunchCooperativeKernel);
  MACUDA_PROC(cuLaunchCooperativeKernel_ptsz);
  MACUDA_PROC(cuOccupancyMaxActiveBlocksPerMultiprocessor);
  MACUDA_PROC(cuGetErrorString);
  MACUDA_PROC(cuGetErrorName);
#undef MACUDA_PROC
  return NULL;
}

CUresult CUDAAPI cuGetProcAddress_v2(const char *symbol, void **function,
                                     int cudaVersion, cuuint64_t flags,
                                     CUdriverProcAddressQueryResult *symbolStatus) {
  if (!symbol || !function || cudaVersion < 0 ||
      (flags & ~(CU_GET_PROC_ADDRESS_LEGACY_STREAM | CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM)))
    return CUDA_ERROR_INVALID_VALUE;
  void *address = procedure_address(symbol);
  if (!address) {
    *function = NULL;
    if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  *function = address;
  if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_SUCCESS;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGetProcAddress_v2_ptsz(const char *symbol, void **function,
                                          int cudaVersion, cuuint64_t flags,
                                          CUdriverProcAddressQueryResult *symbolStatus) {
  return cuGetProcAddress_v2(symbol, function, cudaVersion, flags, symbolStatus);
}
