extern "C" __global__ void event_timestamp(unsigned long long *output) {
    unsigned long long nanoseconds;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(nanoseconds));
    *output = nanoseconds;
}
