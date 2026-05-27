#include "median_api.h"
#include "median_host.h"

// API Èë¿Ú
void MedianImpl(const float* input, float* output, int64_t num_elements) { MedianHost(input, output, num_elements); }