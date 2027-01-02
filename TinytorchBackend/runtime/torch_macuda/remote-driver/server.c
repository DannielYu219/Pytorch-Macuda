#define _DARWIN_C_SOURCE
#include "wire.h"
#include "tinynv.h"

#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "macuda remote-driver currently requires little-endian host and guest"
#endif

typedef struct allocation allocation_t;
typedef struct module module_t;
typedef struct function function_t;
typedef struct stream stream_t;
typedef struct event event_t;

struct allocation { uint64_t ptr; uint64_t bytes; allocation_t *next; };
struct module { uint64_t id; tinynv_module_t handle; module_t *next; };
struct function { uint64_t id; uint64_t module_id; tinynv_kernel_t handle; function_t *next; };
struct stream { uint64_t id; tinynv_stream_t handle; stream_t *next; };
struct event { uint64_t id; tinynv_event_t handle; event_t *next; };

typedef struct {
  tinynv_device_t device;
  tinynv_stream_t default_stream;
  allocation_t *allocations;
  module_t *modules;
  function_t *functions;
  stream_t *streams;
  event_t *events;
  uint64_t next_id;
  uint64_t client_bytes;
} session_t;

static void publish_memory(const session_t *session, const char *path, const char *temporary, int force) {
  static time_t last;
  if (!path) return;
  time_t now = time(NULL);
  if (!force && now == last) return;
  last = now;

  uint64_t free_bytes, total_bytes;
  if (tinynv_mem_info(session->device, &free_bytes, &total_bytes) != TINYNV_OK) return;
  FILE *file = fopen(temporary, "w");
  if (!file) return;
  int written = fprintf(file, "pid %d\nvram_used_bytes %llu\nvram_total_bytes %llu\nclient_vram_bytes %llu\n",
                        getpid(), (unsigned long long)(total_bytes - free_bytes),
                        (unsigned long long)total_bytes, (unsigned long long)session->client_bytes);
  if (fclose(file) || written < 0 || rename(temporary, path)) unlink(temporary);
}

static int read_full(int fd, void *buffer, size_t bytes) {
  size_t done = 0;
  while (done < bytes) {
    ssize_t n = read(fd, (char *)buffer + done, bytes - done);
    if (n == 0) return done == 0 ? 0 : -1;
    if (n < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    done += (size_t)n;
  }
  return 1;
}

static int write_full(int fd, const void *buffer, size_t bytes) {
  size_t done = 0;
  while (done < bytes) {
    ssize_t n = write(fd, (const char *)buffer + done, bytes - done);
    if (n < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (n == 0) return -1;
    done += (size_t)n;
  }
  return 0;
}

static int send_response(int fd, const macuda_wire_request_t *request, int status, const void *payload, size_t bytes) {
  if (bytes > MACUDA_WIRE_MAX_PAYLOAD || bytes > UINT32_MAX) return -1;
  macuda_wire_response_t response = {
    .magic = MACUDA_WIRE_MAGIC,
    .version = MACUDA_WIRE_VERSION,
    .opcode = request->opcode,
    .status = status,
    .payload_bytes = (uint32_t)bytes,
    .request_id = request->request_id,
  };
  if (write_full(fd, &response, sizeof(response))) return -1;
  return bytes && write_full(fd, payload, bytes) ? -1 : 0;
}

static int wire_status(tinynv_status_t status) {
  switch (status) {
    case TINYNV_OK: return MACUDA_WIRE_OK;
    case TINYNV_ERR_NODEV: return MACUDA_WIRE_NO_DEVICE;
    case TINYNV_ERR_OOM: return MACUDA_WIRE_OUT_OF_MEMORY;
    case TINYNV_ERR_LAUNCH: return MACUDA_WIRE_LAUNCH_FAILED;
    case TINYNV_ERR_INVALID: return MACUDA_WIRE_INVALID;
    case TINYNV_ERR_UNSUPPORTED: return MACUDA_WIRE_UNSUPPORTED;
    case TINYNV_ERR_DRIVER: return MACUDA_WIRE_DRIVER_ERROR;
  }
  return MACUDA_WIRE_DRIVER_ERROR;
}

static uint64_t new_id(session_t *session) {
  if (session->next_id == UINT64_MAX) return 0;
  return ++session->next_id;
}

static stream_t *find_stream(session_t *session, uint64_t id) {
  if (id == 0) return NULL;
  for (stream_t *item = session->streams; item; item = item->next) if (item->id == id) return item;
  return NULL;
}

static tinynv_stream_t stream_handle(session_t *session, uint64_t id) {
  if (id == 0) return session->default_stream;
  stream_t *item = find_stream(session, id);
  return item ? item->handle : NULL;
}

static module_t *find_module(session_t *session, uint64_t id) {
  for (module_t *item = session->modules; item; item = item->next) if (item->id == id) return item;
  return NULL;
}

static function_t *find_function(session_t *session, uint64_t id) {
  for (function_t *item = session->functions; item; item = item->next) if (item->id == id) return item;
  return NULL;
}

static event_t *find_event(session_t *session, uint64_t id) {
  for (event_t *item = session->events; item; item = item->next) if (item->id == id) return item;
  return NULL;
}

static int valid_name(const unsigned char *name, uint32_t bytes) {
  return bytes > 0 && bytes <= 255 && name[bytes - 1] == '\0' && memchr(name, '\0', bytes - 1) == NULL;
}

static void release_session(session_t *session) {
  while (session->events) {
    event_t *item = session->events;
    session->events = item->next;
    tinynv_event_destroy(item->handle);
    free(item);
  }
  while (session->functions) {
    function_t *item = session->functions;
    session->functions = item->next;
    free(item);
  }
  while (session->modules) {
    module_t *item = session->modules;
    session->modules = item->next;
    tinynv_module_unload(item->handle);
    free(item);
  }
  while (session->streams) {
    stream_t *item = session->streams;
    session->streams = item->next;
    tinynv_stream_destroy(item->handle);
    free(item);
  }
  if (session->default_stream) tinynv_stream_destroy(session->default_stream);
  while (session->allocations) {
    allocation_t *item = session->allocations;
    session->allocations = item->next;
    tinynv_free(session->device, item->ptr);
    free(item);
  }
}

static int fixed_payload(const macuda_wire_request_t *request, size_t expected) {
  return request->payload_bytes == expected;
}

static int dispatch(session_t *session, const macuda_wire_request_t *request, const unsigned char *input,
                    unsigned char **output, size_t *output_bytes) {
  *output = NULL;
  *output_bytes = 0;
  int status = MACUDA_WIRE_INVALID;
  switch (request->opcode) {
    case MACUDA_WIRE_HELLO: {
      if (!fixed_payload(request, 0)) break;
      tinynv_device_props_t props;
      tinynv_status_t result = tinynv_device_props(session->device, &props);
      if (result != TINYNV_OK) { status = wire_status(result); break; }
      macuda_wire_device_props_t reply = {0};
      memcpy(reply.name, props.name, sizeof(reply.name));
      reply.cc_major = (uint32_t)props.cc_major;
      reply.cc_minor = (uint32_t)props.cc_minor;
      reply.sm_count = (uint32_t)props.sm_count;
      reply.warp_size = (uint32_t)props.warp_size;
      reply.total_mem = props.total_mem;
      reply.max_threads_per_block = (uint32_t)props.max_threads_per_block;
      reply.max_shared_per_block = (uint32_t)props.max_shared_per_block;
      reply.max_shared_per_sm = (uint32_t)props.max_shared_per_sm;
      *output = malloc(sizeof(reply));
      if (!*output) { status = MACUDA_WIRE_OUT_OF_MEMORY; break; }
      memcpy(*output, &reply, sizeof(reply));
      *output_bytes = sizeof(reply);
      status = MACUDA_WIRE_OK;
      break;
    }
    case MACUDA_WIRE_MEM_ALLOC: {
      if (!fixed_payload(request, sizeof(macuda_wire_alloc_t))) break;
      macuda_wire_alloc_t arg; memcpy(&arg, input, sizeof(arg));
      if (!arg.bytes || arg.bytes > SIZE_MAX) break;
      tinynv_devptr_t ptr = 0;
      tinynv_status_t result = tinynv_malloc(session->device, (size_t)arg.bytes, &ptr);
      if (result != TINYNV_OK) { status = wire_status(result); break; }
      allocation_t *item = malloc(sizeof(*item));
      if (!item) { tinynv_free(session->device, ptr); status = MACUDA_WIRE_OUT_OF_MEMORY; break; }
      item->ptr = ptr; item->bytes = arg.bytes; item->next = session->allocations; session->allocations = item;
      macuda_wire_free_t reply = {.device_ptr = ptr};
      *output = malloc(sizeof(reply));
      if (!*output) {
        session->allocations = item->next;
        tinynv_free(session->device, ptr);
        free(item);
        status = MACUDA_WIRE_OUT_OF_MEMORY;
        break;
      }
      session->client_bytes += item->bytes;
      memcpy(*output, &reply, sizeof(reply)); *output_bytes = sizeof(reply); status = MACUDA_WIRE_OK;
      break;
    }
    case MACUDA_WIRE_MEM_FREE: {
      if (!fixed_payload(request, sizeof(macuda_wire_free_t))) break;
      macuda_wire_free_t arg; memcpy(&arg, input, sizeof(arg));
      allocation_t **link = &session->allocations;
      while (*link && (*link)->ptr != arg.device_ptr) link = &(*link)->next;
      if (!*link) break;
      tinynv_status_t result = tinynv_free(session->device, arg.device_ptr);
      if (result != TINYNV_OK) { status = wire_status(result); break; }
      allocation_t *item = *link;
      session->client_bytes -= item->bytes;
      *link = item->next; free(item); status = MACUDA_WIRE_OK;
      break;
    }
    case MACUDA_WIRE_MODULE_LOAD: {
      if (!request->payload_bytes) break;
      tinynv_module_t handle = NULL;
      tinynv_status_t result = tinynv_module_load(session->device, input, request->payload_bytes, &handle);
      if (result != TINYNV_OK) { status = wire_status(result); break; }
      module_t *item = malloc(sizeof(*item));
      if (!item) { tinynv_module_unload(handle); status = MACUDA_WIRE_OUT_OF_MEMORY; break; }
      item->id = new_id(session); item->handle = handle; item->next = session->modules; session->modules = item;
      if (!item->id) { session->modules = item->next; tinynv_module_unload(handle); free(item); break; }
      macuda_wire_handle_t reply = {.id = item->id};
      *output = malloc(sizeof(reply));
      if (!*output) { status = MACUDA_WIRE_OUT_OF_MEMORY; break; }
      memcpy(*output, &reply, sizeof(reply)); *output_bytes = sizeof(reply); status = MACUDA_WIRE_OK;
      break;
    }
    case MACUDA_WIRE_MODULE_UNLOAD: {
      if (!fixed_payload(request, sizeof(macuda_wire_handle_t))) break;
      macuda_wire_handle_t arg; memcpy(&arg, input, sizeof(arg));
      module_t **link = &session->modules;
      while (*link && (*link)->id != arg.id) link = &(*link)->next;
      if (!*link) break;
      tinynv_status_t result = tinynv_module_unload((*link)->handle);
      if (result != TINYNV_OK) { status = wire_status(result); break; }
      function_t **fn_link = &session->functions;
      while (*fn_link) {
        if ((*fn_link)->module_id == arg.id) {
          function_t *fn = *fn_link;
          *fn_link = fn->next;
          free(fn);
        } else {
          fn_link = &(*fn_link)->next;
        }
      }
      module_t *item = *link; *link = item->next; free(item); status = MACUDA_WIRE_OK;
      break;
    }
    case MACUDA_WIRE_FUNCTION_GET: {
      if (request->payload_bytes < sizeof(macuda_wire_name_t)) break;
      macuda_wire_name_t arg; memcpy(&arg, input, sizeof(arg));
      if (arg.name_bytes != request->payload_bytes - sizeof(arg) || !valid_name(input + sizeof(arg), arg.name_bytes)) break;
      module_t *mod = find_module(session, arg.module_id);
      if (!mod) break;
      tinynv_kernel_t handle = NULL;
      tinynv_status_t result = tinynv_get_kernel(mod->handle, (const char *)(input + sizeof(arg)), &handle);
      if (result != TINYNV_OK) { status = wire_status(result); break; }
      tinynv_kernel_info_t info;
      result = tinynv_kernel_info(handle, &info);
      if (result != TINYNV_OK || info.num_params < 0 || info.num_params > MACUDA_WIRE_MAX_PARAMS) {
        status = result == TINYNV_OK ? MACUDA_WIRE_INVALID : wire_status(result); break;
      }
      function_t *item = malloc(sizeof(*item));
      if (!item) { status = MACUDA_WIRE_OUT_OF_MEMORY; break; }
      item->id = new_id(session); item->module_id = mod->id; item->handle = handle;
      if (!item->id) { free(item); break; }
      size_t bytes = sizeof(macuda_wire_handle_t) + sizeof(macuda_wire_kernel_info_t);
      *output = calloc(1, bytes);
      if (!*output) { free(item); status = MACUDA_WIRE_OUT_OF_MEMORY; break; }
      item->next = session->functions; session->functions = item;
      macuda_wire_handle_t id = {.id = item->id}; memcpy(*output, &id, sizeof(id));
      macuda_wire_kernel_info_t *wire = (macuda_wire_kernel_info_t *)(*output + sizeof(id));
      wire->num_params = (uint32_t)info.num_params; wire->param_base = (uint32_t)info.param_base;
      for (int i = 0; i < info.num_params; i++) { wire->params[i].offset = (uint32_t)info.params[i].offset; wire->params[i].size = (uint32_t)info.params[i].size; }
      wire->regs = (uint32_t)info.regs; wire->static_smem = (uint32_t)info.static_smem; wire->max_threads = (uint32_t)info.max_threads;
      wire->attr_reported = info.attr_reported; wire->const_size_bytes = info.const_size_bytes; wire->local_size_bytes = info.local_size_bytes;
      wire->ptx_version = info.ptx_version; wire->cache_mode_ca = info.cache_mode_ca; wire->cluster_size_must_be_set = info.cluster_size_must_be_set;
      for (int i = 0; i < 3; i++) wire->required_cluster[i] = info.required_cluster[i];
      *output_bytes = bytes; status = MACUDA_WIRE_OK;
      break;
    }
    case MACUDA_WIRE_GLOBAL_GET: {
      if (request->payload_bytes < sizeof(macuda_wire_name_t)) break;
      macuda_wire_name_t arg; memcpy(&arg, input, sizeof(arg));
      if (arg.name_bytes != request->payload_bytes - sizeof(arg) || !valid_name(input + sizeof(arg), arg.name_bytes)) break;
      module_t *mod = find_module(session, arg.module_id);
      if (!mod) break;
      tinynv_devptr_t ptr = 0;
      size_t bytes = 0;
      tinynv_status_t result = tinynv_get_global(mod->handle, (const char *)(input + sizeof(arg)), &ptr, &bytes);
      if (result != TINYNV_OK) { status = wire_status(result); break; }
      macuda_wire_global_t reply = {.device_ptr = ptr, .bytes = bytes};
      *output = malloc(sizeof(reply));
      if (!*output) { status = MACUDA_WIRE_OUT_OF_MEMORY; break; }
      memcpy(*output, &reply, sizeof(reply)); *output_bytes = sizeof(reply); status = MACUDA_WIRE_OK;
      break;
    }
    case MACUDA_WIRE_STREAM_CREATE: {
      if (!fixed_payload(request, 0)) break;
      tinynv_stream_t handle = NULL;
      tinynv_status_t result = tinynv_stream_create(session->device, &handle);
      if (result != TINYNV_OK) { status = wire_status(result); break; }
      stream_t *item = malloc(sizeof(*item));
      if (!item) { tinynv_stream_destroy(handle); status = MACUDA_WIRE_OUT_OF_MEMORY; break; }
      item->id = new_id(session); item->handle = handle;
      if (!item->id) { tinynv_stream_destroy(handle); free(item); break; }
      item->next = session->streams; session->streams = item;
      macuda_wire_handle_t reply = {.id = item->id};
      *output = malloc(sizeof(reply));
      if (!*output) {
        session->streams = item->next;
        tinynv_stream_destroy(handle);
        free(item);
        status = MACUDA_WIRE_OUT_OF_MEMORY;
        break;
      }
      memcpy(*output, &reply, sizeof(reply)); *output_bytes = sizeof(reply); status = MACUDA_WIRE_OK;
      break;
    }
    case MACUDA_WIRE_STREAM_SYNC: {
      if (!fixed_payload(request, sizeof(macuda_wire_handle_t))) break;
      macuda_wire_handle_t arg; memcpy(&arg, input, sizeof(arg));
      tinynv_stream_t handle = stream_handle(session, arg.id);
      if (!handle) break;
      status = wire_status(tinynv_stream_sync(handle));
      break;
    }
    case MACUDA_WIRE_STREAM_DESTROY: {
      if (!fixed_payload(request, sizeof(macuda_wire_handle_t))) break;
      macuda_wire_handle_t arg; memcpy(&arg, input, sizeof(arg));
      stream_t **link = &session->streams;
      while (*link && (*link)->id != arg.id) link = &(*link)->next;
      if (!*link) break;
      tinynv_status_t result = tinynv_stream_destroy((*link)->handle);
      if (result != TINYNV_OK) { status = wire_status(result); break; }
      stream_t *item = *link; *link = item->next; free(item);
      status = MACUDA_WIRE_OK;
      break;
    }
    case MACUDA_WIRE_EVENT_CREATE: {
      if (!fixed_payload(request, 0)) break;
      tinynv_event_t handle = NULL;
      tinynv_status_t result = tinynv_event_create(session->device, &handle);
      if (result != TINYNV_OK) { status = wire_status(result); break; }
      event_t *item = malloc(sizeof(*item));
      if (!item) { tinynv_event_destroy(handle); status = MACUDA_WIRE_OUT_OF_MEMORY; break; }
      item->id = new_id(session); item->handle = handle;
      if (!item->id) { tinynv_event_destroy(handle); free(item); break; }
      item->next = session->events; session->events = item;
      macuda_wire_handle_t reply = {.id = item->id};
      *output = malloc(sizeof(reply));
      if (!*output) {
        session->events = item->next;
        tinynv_event_destroy(handle);
        free(item);
        status = MACUDA_WIRE_OUT_OF_MEMORY;
        break;
      }
      memcpy(*output, &reply, sizeof(reply)); *output_bytes = sizeof(reply); status = MACUDA_WIRE_OK;
      break;
    }
    case MACUDA_WIRE_EVENT_RECORD: {
      if (!fixed_payload(request, sizeof(macuda_wire_event_record_t))) break;
      macuda_wire_event_record_t arg; memcpy(&arg, input, sizeof(arg));
      event_t *event = find_event(session, arg.event_id);
      tinynv_stream_t stream = stream_handle(session, arg.stream_id);
      if (!event || !stream) break;
      status = wire_status(tinynv_event_record(event->handle, stream));
      break;
    }
    case MACUDA_WIRE_EVENT_DESTROY:
    case MACUDA_WIRE_EVENT_SYNC:
    case MACUDA_WIRE_EVENT_QUERY: {
      if (!fixed_payload(request, sizeof(macuda_wire_event_t))) break;
      macuda_wire_event_t arg; memcpy(&arg, input, sizeof(arg));
      event_t **link = &session->events;
      while (*link && (*link)->id != arg.event_id) link = &(*link)->next;
      if (!*link) break;
      tinynv_status_t result;
      if (request->opcode == MACUDA_WIRE_EVENT_DESTROY) {
        result = tinynv_event_destroy((*link)->handle);
      } else if (request->opcode == MACUDA_WIRE_EVENT_SYNC) {
        result = tinynv_event_sync((*link)->handle);
      } else {
        int complete = 0;
        result = tinynv_event_query((*link)->handle, &complete);
        if (result == TINYNV_OK) {
          uint32_t reply = (uint32_t)complete;
          *output = malloc(sizeof(reply));
          if (!*output) { status = MACUDA_WIRE_OUT_OF_MEMORY; break; }
          memcpy(*output, &reply, sizeof(reply)); *output_bytes = sizeof(reply);
        }
      }
      if (result != TINYNV_OK) { status = wire_status(result); break; }
      if (request->opcode == MACUDA_WIRE_EVENT_DESTROY) {
        event_t *item = *link; *link = item->next; free(item);
      }
      status = MACUDA_WIRE_OK;
      break;
    }
    case MACUDA_WIRE_MEMCPY_HTOD: {
      if (request->payload_bytes < sizeof(macuda_wire_htod_t)) break;
      macuda_wire_htod_t arg; memcpy(&arg, input, sizeof(arg));
      if (arg.bytes > SIZE_MAX || arg.bytes != request->payload_bytes - sizeof(arg)) break;
      tinynv_stream_t stream = stream_handle(session, arg.stream_id);
      if (!stream) break;
      status = wire_status(tinynv_memcpy_htod(stream, arg.dst, input + sizeof(arg), (size_t)arg.bytes));
      break;
    }
    case MACUDA_WIRE_MEMCPY_DTOH: {
      if (!fixed_payload(request, sizeof(macuda_wire_dtoh_t))) break;
      macuda_wire_dtoh_t arg; memcpy(&arg, input, sizeof(arg));
      if (arg.bytes > MACUDA_WIRE_MAX_PAYLOAD || arg.bytes > SIZE_MAX) break;
      tinynv_stream_t stream = stream_handle(session, arg.stream_id);
      if (!stream) break;
      size_t bytes = (size_t)arg.bytes;
      *output = bytes ? malloc(bytes) : NULL;
      if (bytes && !*output) { status = MACUDA_WIRE_OUT_OF_MEMORY; break; }
      tinynv_status_t result = tinynv_memcpy_dtoh(stream, *output, arg.src, bytes);
      if (result == TINYNV_OK) result = tinynv_stream_sync(stream);
      if (result != TINYNV_OK) { free(*output); *output = NULL; status = wire_status(result); break; }
      *output_bytes = bytes; status = MACUDA_WIRE_OK;
      break;
    }
    case MACUDA_WIRE_MEMCPY_DTOD: {
      if (!fixed_payload(request, sizeof(macuda_wire_dtod_t))) break;
      macuda_wire_dtod_t arg; memcpy(&arg, input, sizeof(arg));
      if (arg.bytes > SIZE_MAX) break;
      tinynv_stream_t stream = stream_handle(session, arg.stream_id);
      if (!stream) break;
      status = wire_status(tinynv_memcpy_dtod(stream, arg.dst, arg.src, (size_t)arg.bytes));
      break;
    }
    case MACUDA_WIRE_MEMSET: {
      if (!fixed_payload(request, sizeof(macuda_wire_memset_t))) break;
      macuda_wire_memset_t arg; memcpy(&arg, input, sizeof(arg));
      if (arg.reserved || arg.value > UINT8_MAX || arg.bytes > SIZE_MAX) break;
      tinynv_stream_t stream = stream_handle(session, arg.stream_id);
      if (!stream) break;
      status = wire_status(tinynv_memset(stream, arg.dst, (int)arg.value, (size_t)arg.bytes));
      break;
    }
    case MACUDA_WIRE_MEM_INFO: {
      if (!fixed_payload(request, 0)) break;
      uint64_t free_bytes = 0, total_bytes = 0;
      tinynv_status_t result = tinynv_mem_info(session->device, &free_bytes, &total_bytes);
      if (result == TINYNV_ERR_NODEV) {
        tinynv_device_props_t props;
        result = tinynv_device_props(session->device, &props);
        if (result == TINYNV_OK) free_bytes = total_bytes = props.total_mem;
      }
      if (result != TINYNV_OK) { status = wire_status(result); break; }
      macuda_wire_mem_info_t reply = {.free_bytes = free_bytes, .total_bytes = total_bytes};
      *output = malloc(sizeof(reply));
      if (!*output) { status = MACUDA_WIRE_OUT_OF_MEMORY; break; }
      memcpy(*output, &reply, sizeof(reply)); *output_bytes = sizeof(reply); status = MACUDA_WIRE_OK;
      break;
    }
    case MACUDA_WIRE_LAUNCH: {
      if (request->payload_bytes < sizeof(macuda_wire_launch_t)) break;
      macuda_wire_launch_t arg; memcpy(&arg, input, sizeof(arg));
      if (arg.params_bytes != request->payload_bytes - sizeof(arg)) break;
      function_t *fn = find_function(session, arg.function_id);
      tinynv_stream_t stream = stream_handle(session, arg.stream_id);
      if (!fn || !stream) break;
      status = wire_status(tinynv_launch(stream, fn->handle,
                                         arg.grid[0], arg.grid[1], arg.grid[2],
                                         arg.block[0], arg.block[1], arg.block[2],
                                         arg.dynamic_smem, input + sizeof(arg), arg.params_bytes));
      break;
    }
    default:
      break;
  }
  return status;
}

int main(int argc, char **argv) {
  if (argc != 2 || strlen(argv[1]) >= sizeof(((struct sockaddr_un *)0)->sun_path)) {
    fprintf(stderr, "usage: %s SOCKET_PATH\n", argv[0]);
    return 2;
  }
  signal(SIGPIPE, SIG_IGN);
  if (tinynv_init() != TINYNV_OK) { fprintf(stderr, "tinynv_init: %s\n", tinynv_last_error()); return 1; }
  session_t session = {0};
  if (tinynv_device_get(&session.device, 0) != TINYNV_OK || tinynv_stream_create(session.device, &session.default_stream) != TINYNV_OK) {
    fprintf(stderr, "tinynv setup: %s\n", tinynv_last_error()); return 1;
  }
  int listener = socket(AF_UNIX, SOCK_STREAM, 0);
  if (listener < 0) { perror("socket"); release_session(&session); return 1; }
  struct sockaddr_un address = {.sun_family = AF_UNIX};
  memcpy(address.sun_path, argv[1], strlen(argv[1]) + 1);
  unlink(argv[1]);
  if (bind(listener, (struct sockaddr *)&address, sizeof(address)) || listen(listener, 1)) {
    perror("bind/listen"); close(listener); unlink(argv[1]); release_session(&session); return 1;
  }
  fprintf(stderr, "macuda remote driver listening at %s (%s)\n", argv[1], tinynv_build_id());
  int client = accept(listener, NULL, NULL);
  close(listener);
  if (client < 0) { perror("accept"); unlink(argv[1]); release_session(&session); return 1; }
  const char *memory_path = getenv("MACUDA_SMI_MEMORY_FILE");
  char temporary[PATH_MAX];
  if (memory_path && (!*memory_path ||
      snprintf(temporary, sizeof(temporary), "%s.%d.tmp", memory_path, getpid()) >= (int)sizeof(temporary)))
    memory_path = NULL;
  int greeted = 0;
  for (;;) {
    macuda_wire_request_t request;
    int read_result = read_full(client, &request, sizeof(request));
    if (read_result <= 0) break;
    if (request.magic != MACUDA_WIRE_MAGIC || request.version != MACUDA_WIRE_VERSION || request.reserved != 0 ||
        request.request_id == 0 || request.payload_bytes > MACUDA_WIRE_MAX_PAYLOAD) break;
    unsigned char *input = request.payload_bytes ? malloc(request.payload_bytes) : NULL;
    if (request.payload_bytes && (!input || read_full(client, input, request.payload_bytes) != 1)) { free(input); break; }
    if (request.opcode != MACUDA_WIRE_HELLO && !greeted) { free(input); break; }
    unsigned char *output = NULL;
    size_t output_bytes = 0;
    int status = dispatch(&session, &request, input, &output, &output_bytes);
    free(input);
    if (request.opcode == MACUDA_WIRE_HELLO && status == MACUDA_WIRE_OK) greeted = 1;
    if (greeted) {
      int memory_changed = status == MACUDA_WIRE_OK && (request.opcode == MACUDA_WIRE_HELLO ||
          request.opcode == MACUDA_WIRE_MEM_ALLOC || request.opcode == MACUDA_WIRE_MEM_FREE);
      publish_memory(&session, memory_path, temporary, memory_changed);
    }
    if (send_response(client, &request, status, output, output_bytes)) { free(output); break; }
    free(output);
  }
  if (memory_path) unlink(memory_path);
  close(client);
  unlink(argv[1]);
  release_session(&session);
  return 0;
}
