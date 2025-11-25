#pragma once

#include "common.h"



namespace perspire
{


__device__ inline uint64_t tid_1d()
{
    return threadIdx.x + blockDim.x * blockIdx.x;
}


__device__ inline uint16_t wid_1d()
{
    return threadIdx.x / warpSize;
}


__device__ inline uint8_t lid_1d()
{
    return threadIdx.x % warpSize;
}


template <typename T>
__device__ T atomic_read(T * addr)
{
    return atomicAdd(addr, 0);
}


template <typename T>
__device__ T atomic_inc(T * addr)
{
    return atomicAdd(addr, 1);
}

} //perspire
