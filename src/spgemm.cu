
#include "spgemm.cuh"


namespace perspire
{


__global__ void spgemm_numeric_kernel(SpgemmHandle& handle, DistCSR&A, DistCSR& B)
{
}


SpgemmHandle spgemm_symbolic(DistCSR& A, DistCSR& B)
{
    SpgemmHandle handle;
}


void spgemm_numeric(SpgemmHandle& handle, DistCSR& A, DistCSR& B)
{

    const size_t nblocks = 1024;
    const size_t nthreads = 1024;

    spgemm_numeric_kernel<<<nblocks, nthreads>>>(handle, A, B);
    CUDA_CHECK(cudaDeviceSynchronize());
}


COO spgemm_merge(SpgemmHandle& handle)
{
}


DistCSR spgemm_main(DistCSR& A, DistCSR& B)
{

    // symbolic
    SpgemmHandle handle = spgemm_symbolic(A, B);
    

    // persistent numeric kernel
    spgemm_numeric(handle, A, B);


    // merge
    COO C_coo = spgemm_merge(handle);


    // convert to CSR, return
}



void test()
{
    std::cout<<"Hello, nvshmem"<<std::endl;
}

} //perspire



