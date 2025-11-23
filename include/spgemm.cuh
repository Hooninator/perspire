#pragma once

#include "common.h"
#include "csr.cuh"
#include "coo.cuh"


namespace perspire
{


struct SpgemmHandle
{

    SpgemmHandle(){}


    ~SpgemmHandle()
    {
        CUDA_FREE_SAFE(d_rowflops);
        CUDA_FREE_SAFE(d_nnzflops);
        CUDA_FREE_SAFE(d_prods);
    }

    size_t flops;
    size_t * d_rowflops;
    size_t * d_nnzflops;

    Triple * d_prods;


};



SpgemmHandle spgemm_symbolic(DistCSR& A, DistCSR& B);
void spgemm_numeric(SpgemmHandle& handle, DistCSR& A, DistCSR& B);
COO spgemm_merge(SpgemmHandle& handle);


DistCSR spgemm_main(DistCSR& A, DistCSR& B);

void test();

} //perspire



