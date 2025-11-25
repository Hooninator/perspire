#pragma once

#include "common.h"



namespace perspire
{


template <typename In, typename Out>
void cub_sum(In * d_in, Out * d_out, const size_t n)
{
    void * d_tmp = nullptr;
    size_t tmp_size = 0;

    CUDA_CHECK(cub::DeviceReduce::Sum(d_tmp, tmp_size, d_in, d_out, n));
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_size));
    CUDA_CHECK(cub::DeviceReduce::Sum(d_tmp, tmp_size, d_in, d_out, n));
    CUDA_FREE_SAFE(d_tmp);

}


template <typename In, typename Out>
void cub_inclusive_sum(In * d_in, Out * d_out, const size_t n)
{
    void * d_tmp = nullptr;
    size_t tmp_size = 0;

    CUDA_CHECK(cub::DeviceScan::InclusiveSum(d_tmp, tmp_size, d_in, d_out, n));
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_size));
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(d_tmp, tmp_size, d_in, d_out, n));
    CUDA_FREE_SAFE(d_tmp);
}


} //perspire
