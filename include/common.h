#pragma once


#include <cuda.h>
#include <cuda_runtime.h>
#include <cusparse_v2.h>
#include <curand_kernel.h>

#include <nvshmem.h>
#include <nvshmemx.h>

#include <mpi.h>

#include <cub/cub.cuh>
#include <cuda/std/atomic>


#include <vector>
#include <iostream>
#include <cstdlib>
#include <string>
#include <map>
#include <algorithm>
#include <numeric>


#include <ccutils/cuda/cuda_macros.h>
#include <ccutils/cuda/cuda_utils.hpp>
#include <ccutils/colors.h>
#include <ccutils/mpi/mpi_macros.h>
#include <ccutils/timers.h>


#include <mmio/mmio.h>
#include <dmmio/dmmio.h>
#include <dmmio/partitioning.h>

template <typename... Args>
void par_print(const char * str, Args... args)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Barrier(MPI_COMM_WORLD);
    fprintf(stdout, "---Process %d---\n", rank);
    fprintf(stdout, str, args...);
    fprintf(stdout, "----------------\n");
    fflush(stdout);
    sleep(0.1);
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);
}


template <typename T, typename... Args>
void print_h_arr(T * h_arr, const uint32_t n, const char * prefix, Args... args)
{
    static constexpr int limit = 32;
    std::cout<<'\n';
    fprintf(stdout, prefix, args...);
    for (uint32_t i=0; i<n; i++)
    {
        std::cout<<h_arr[i]<<',';
        if (i == limit) i = (n-limit);
    }
    std::cout<<'\n';
    fflush(stdout);
}


template <typename T, typename... Args>
void print_d_arr(T * d_arr, const uint32_t n, const char * prefix, Args... args)
{
    T * h_arr = (T*)d2h_copy(d_arr, n);
    print_h_arr(h_arr, n, prefix, args...);
    free(h_arr);
}






// GLOBALS

