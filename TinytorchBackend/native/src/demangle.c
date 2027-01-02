// Use the macOS C++ ABI for the optional cross-compiler name matching path.
#include <stddef.h>
extern char *__cxa_demangle(const char *, char *, size_t *, int *);
char *tinycudart_demangle(const char *name) { return __cxa_demangle(name, NULL, NULL, NULL); }
