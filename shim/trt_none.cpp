// Stands in for trt.cpp in builds without the "tensorrt" feature: loading an engine fails.
#include <cstddef>
#include <cstdint>

extern "C" {
void* fbt_load(const char*, int, int) {
    static char none;
    return &none;
}
void fbt_free(void*) {}
const char* fbt_error() { return "this build has no TensorRT"; }
int fbt_io_count(const void*) { return 0; }
const char* fbt_io_name(const void*, int) { return ""; }
int fbt_io_is_input(const void*, int) { return 0; }
int fbt_io_ndims(const void*, int) { return 0; }
const int32_t* fbt_io_dims(const void*, int) { return nullptr; }
int fbt_io_is_half(const void*, int) { return 0; }
size_t fbt_io_bytes(const void*, int) { return 0; }
void* fbt_io_host(const void*, int, int) { return nullptr; }
int fbt_submit(void*, int) { return 1; }
int fbt_wait(void*, int) { return 1; }
}
