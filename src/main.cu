
#include "spgemm.cuh"

using namespace perspire;



__global__ void test_kernel(int * x, int mype, int npes)
{
    int dst;
    nvshmem_int_get(&dst, x, 1, (mype + 1) % npes);
}


int main(int argc, char ** argv)
{
    
    MPI_Init(&argc, &argv);

    int rank, np;
    MPI_Comm_size(MPI_COMM_WORLD, &np);
    printf("MPI Ranks: %d\n", np);

    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    MPI_Comm comm = MPI_COMM_WORLD;
    attr.mpi_comm = &comm;

    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);

    int devcount = 0;
    cudaGetDeviceCount(&devcount);
    printf("PE %d sees %d CUDA devices\n", nvshmem_my_pe(), devcount);


    int devid = nvshmem_team_my_pe(NVSHMEMX_TEAM_NODE);
    CUDA_CHECK(cudaSetDevice(devid));
    std::cout<< "Hello from GPU "<<devid<<std::endl;
    MPI_Barrier(MPI_COMM_WORLD);

    int * test = (int*)nvshmem_malloc(sizeof(int));

    int npes = nvshmem_n_pes();
    int mype = nvshmem_my_pe();
    test_kernel<<<1, 32>>>(test, mype, npes);

    nvshmem_free(test);
    nvshmem_fence();
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_PRINT_ONCE("Test kernel done\n");


    std::string matpath(argv[1]);
    std::cout << "matpath: " << matpath << std::endl;
    MPI_Barrier(MPI_COMM_WORLD);


    // Read in matrix
    DistCSR A(matpath.c_str());
    DistCSR B(matpath.c_str());
    A.print_info();

    std::cout << "Done IO" << std::endl;
    MPI_Barrier(MPI_COMM_WORLD);


    MPI_Barrier(MPI_COMM_WORLD);
    MPI_PRINT_ONCE("Done with IO\n");

    SpgemmOptions opts;

    // spgemm
    DistCSR C = spgemm_main(opts, A, B);


    // check correctness


    nvshmem_finalize();
    MPI_Finalize();


    return 0;

}





