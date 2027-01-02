#include "tinynv.h"

#include <inttypes.h>
#include <stdio.h>

int main(void) {
  tinynv_device_t device;
  if (tinynv_device_get(&device, 0) != TINYNV_OK) {
    fprintf(stderr, "Device telemetry is unavailable (%s).\n", tinynv_last_error());
    return 1;
  }

  uint64_t free_bytes, total_bytes;
  tinynv_status_t memory_status = tinynv_mem_info(device, &free_bytes, &total_bytes);
  if (memory_status != TINYNV_OK) {
    fprintf(stderr, "Device memory is unavailable (%s).\n", tinynv_last_error());
    return 1;
  }
  printf("vram_used_bytes %" PRIu64 "\nvram_total_bytes %" PRIu64 "\n", total_bytes - free_bytes, total_bytes);

  tinynv_sensors_t s;
  if (tinynv_sensors(device, &s) != TINYNV_OK) return 0;
  if (s.gpu_temp_ok) printf("gpu_temp_c %.1f\n", s.gpu_temp_c);
  if (s.power_ok) printf("gpu_power_w %.1f\n", s.gpu_power_mw / 1000.0);
  if (s.limit_ok) printf("power_limit_w %.1f\n", s.power_limit_mw / 1000.0);
  if (s.clock_ok) printf("graphics_mhz %u\nmemory_mhz %u\n", s.graphics_mhz, s.memory_mhz);
  if (s.util_ok) printf("gpu_busy_pct %u\nmem_busy_pct %u\n", s.gpu_busy_pct, s.mem_busy_pct);
  if (s.throttle_ok) {
    const char *why[9];
    int count = tinynv_throttle_str(s.throttle, why, 9);
    printf("throttle %s", count ? "" : "none");
    for (int i = 0; i < count; i++) printf("%s%s", i ? ", " : "", why[i]);
    putchar('\n');
  }
  return 0;
}
