/*
 * gh200_allocator.cu — GH200 NVLink-C2C Unified Memory Allocator
 *
 * On GH200, the Grace CPU (480 GB LPDDR5X) and Hopper GPU (96 GB HBM3) share
 * a unified virtual address space via NVLink-C2C at ~900 GB/s.  cudaMallocManaged
 * allocates from this shared pool: when GPU HBM fills up, CUDA's UVM driver
 * automatically migrates pages to CPU DRAM, preventing OOM at the cost of
 * lower (but still high) bandwidth.
 *
 * Usage (via torch.cuda.memory.CUDAPluggableAllocator):
 *   allocator = torch.cuda.memory.CUDAPluggableAllocator(
 *       'gh200_allocator.so', 'gh200_malloc', 'gh200_free'
 *   )
 *   torch.cuda.memory.change_current_allocator(allocator)
 *
 * Compile:
 *   nvcc -shared -o gh200_allocator.so gh200_allocator.cu \
 *        -Xcompiler -fPIC -O2 --generate-code arch=compute_90,code=sm_90
 */

#include <cuda_runtime.h>
#include <stdio.h>

extern "C" {

/*
 * gh200_malloc — allocate via cudaMallocManaged (GPU HBM + CPU DRAM overflow).
 * Falls back to standard cudaMalloc if managed alloc fails.
 */
void* gh200_malloc(ssize_t size, int device, cudaStream_t stream) {
    void* ptr = nullptr;

    /* Primary: managed memory — can overflow to Grace CPU DRAM */
    cudaError_t ret = cudaMallocManaged(&ptr, (size_t)size, cudaMemAttachGlobal);
    if (ret == cudaSuccess) {
        return ptr;
    }

    /* Fallback: standard device allocation */
    cudaMalloc(&ptr, (size_t)size);
    return ptr;
}

/*
 * gh200_free — release managed or device memory.
 */
void gh200_free(void* ptr, ssize_t size, int device, cudaStream_t stream) {
    if (ptr != nullptr) {
        cudaFree(ptr);
    }
}

} /* extern "C" */
