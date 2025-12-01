
# CMAKE SETUP
cmake_minimum_required(VERSION 3.10)
set(CMAKE_CUDA_ARCHITECTURES "80")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_COMPILER CC)
set(CMAKE_CUDA_COMPILER nvcc)
project(perspire LANGUAGES CXX CUDA)



# CUDAToolkit
find_package(CUDAToolkit REQUIRED)


#MPI
find_package(MPI REQUIRED COMPONENTS CXX)


#NVSHMEM
find_package(NVSHMEM REQUIRED HINTS ${NVSHMEM_HOME}/lib/cmake/nvshmem)
add_library(nvshmem ALIAS nvshmem::nvshmem) 


# CCUTILS SETUP
set(CCUTILS_ENABLE_MPI ON CACHE BOOL "Enable MPI support in ccutils")
set(CCUTILS_ENABLE_CUDA ON CACHE BOOL "Enable CUDA support in ccutils")


# DMMIO SETUP
set(DMMIO_ENABLE_MPI ON CACHE BOOL "Enable MPI support in dmmio")
add_subdirectory(distributed_mmio)

if(NOT TARGET ccutils)
    add_subdirectory(ccutils)
endif()


# ADD INCLUDE DIRECTORY
include_directories(include)


# CUDA FLAGS
set(CMAKE_CUDA_FLAGS "--extended-lambda --expt-relaxed-constexpr -O3")
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)


# Main library
add_library(perspire
            src/spgemm.cu
            src/spgemm_numeric_kernel.cu)
set_target_properties(perspire PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_link_libraries(perspire PUBLIC
                      nvshmem::nvshmem_host
                      nvshmem::nvshmem_device
                      MPI::MPI_CXX
                      CUDA::cusparse
                      CUDA::cudart
                      CUDA::curand
                      dmmio
                      ccutils::ccutils
                      ccutils::ccutils_cuda)



# Main executable
add_executable(main
               src/main.cu)
set_target_properties(main PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_link_libraries(main PUBLIC perspire)


# cuSPARSE driver executable
add_executable(cusparse_driver
               src/cusparse_driver.cu)
set_target_properties(cusparse_driver PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_link_libraries(cusparse_driver PUBLIC
                      nvshmem::nvshmem_host
                      nvshmem::nvshmem_device
                      CUDA::cusparse
                      CUDA::cudart
                      dmmio
                      ccutils::ccutils
                      ccutils::ccutils_cuda)


