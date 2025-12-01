#include "common.h"
#include <cusparse.h>

#define CHECK_CUSPARSE(func)                                                   \
{                                                                              \
    cusparseStatus_t status = (func);                                          \
    if (status != CUSPARSE_STATUS_SUCCESS) {                                   \
        printf("cuSPARSE API failed at line %d with error: %s (%d)\n",         \
               __LINE__, cusparseGetErrorString(status), status);              \
        exit(EXIT_FAILURE);                                                    \
    }                                                                          \
}

int main(int argc, char** argv)
{
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <matrix_market_file>\n", argv[0]);
        return 1;
    }

    const char* filename = argv[1];

    // Define timers
    CPU_TIMER_DEF(read_matrix);
    CPU_TIMER_DEF(h2d_copy);
    CPU_TIMER_DEF(cusparse_spgemm);
    CPU_TIMER_DEF(total);

    CPU_TIMER_START(total);

    // Read matrix from Matrix Market file
    mmio::Matrix_Metadata meta;
    printf("Reading matrix from %s...\n", filename);
    CPU_TIMER_START(read_matrix);
    mmio::CSR<int, float>* h_csr = mmio::CSR_read<int, float>(filename, true, &meta);
    CPU_TIMER_STOP(read_matrix);

    if (!h_csr) {
        fprintf(stderr, "Failed to read matrix from file: %s\n", filename);
        return 1;
    }

    printf("Matrix dimensions: %d x %d, nnz = %d\n",
           h_csr->nrows, h_csr->ncols, h_csr->nnz);

    // Allocate device memory
    int* d_A_rowptrs = nullptr;
    int* d_A_colinds = nullptr;
    float* d_A_vals = nullptr;

    CUDA_CHECK(cudaMalloc(&d_A_rowptrs, sizeof(int) * (h_csr->nrows + 1)));
    CUDA_CHECK(cudaMalloc(&d_A_colinds, sizeof(int) * h_csr->nnz));
    CUDA_CHECK(cudaMalloc(&d_A_vals, sizeof(float) * h_csr->nnz));

    // Copy matrix to device
    CPU_TIMER_START(h2d_copy);
    h2d_copy(d_A_rowptrs, h_csr->nrows + 1, h_csr->row_ptr);
    h2d_copy(d_A_colinds, h_csr->nnz, h_csr->col_idx);
    h2d_copy(d_A_vals, h_csr->nnz, h_csr->val);
    CUDA_CHECK(cudaDeviceSynchronize());
    CPU_TIMER_STOP(h2d_copy);

    int m = h_csr->nrows;
    int n = h_csr->ncols;
    int k = h_csr->ncols;
    int nnz_A = h_csr->nnz;

    // Create cuSPARSE handle
    cusparseHandle_t handle;
    CHECK_CUSPARSE(cusparseCreate(&handle));

    // Create sparse matrix descriptors for A
    cusparseSpMatDescr_t matA;
    CHECK_CUSPARSE(cusparseCreateCsr(&matA, m, k, nnz_A,
                                     d_A_rowptrs, d_A_colinds, d_A_vals,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));

    // Create sparse matrix descriptor for C = A * A
    cusparseSpMatDescr_t matC;
    int* d_C_rowptrs = nullptr;
    int* d_C_colinds = nullptr;
    float* d_C_vals = nullptr;

    CUDA_CHECK(cudaMalloc(&d_C_rowptrs, sizeof(int) * (m + 1)));

    CHECK_CUSPARSE(cusparseCreateCsr(&matC, m, n, 0,
                                     d_C_rowptrs, nullptr, nullptr,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));

    // SpGEMM Descriptor
    cusparseSpGEMMDescr_t spgemmDesc;
    CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&spgemmDesc));

    float alpha = 1.0f;
    float beta = 0.0f;

    // Ask for buffer size for work estimation
    size_t bufferSize1 = 0;
    void* dBuffer1 = nullptr;

    CPU_TIMER_START(cusparse_spgemm);

    CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                 CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                 &alpha, matA, matA, &beta, matC,
                                                 CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT,
                                                 spgemmDesc, &bufferSize1, nullptr));

    CUDA_CHECK(cudaMalloc(&dBuffer1, bufferSize1));

    CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                 CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                 &alpha, matA, matA, &beta, matC,
                                                 CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT,
                                                 spgemmDesc, &bufferSize1, dBuffer1));

    // Compute phase
    size_t bufferSize2 = 0;
    void* dBuffer2 = nullptr;

    CHECK_CUSPARSE(cusparseSpGEMM_compute(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                          CUSPARSE_OPERATION_NON_TRANSPOSE,
                                          &alpha, matA, matA, &beta, matC,
                                          CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT,
                                          spgemmDesc, &bufferSize2, nullptr));

    CUDA_CHECK(cudaMalloc(&dBuffer2, bufferSize2));

    CHECK_CUSPARSE(cusparseSpGEMM_compute(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                          CUSPARSE_OPERATION_NON_TRANSPOSE,
                                          &alpha, matA, matA, &beta, matC,
                                          CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT,
                                          spgemmDesc, &bufferSize2, dBuffer2));

    // Get matrix C size
    int64_t C_num_rows, C_num_cols, C_nnz;
    CHECK_CUSPARSE(cusparseSpMatGetSize(matC, &C_num_rows, &C_num_cols, &C_nnz));

    printf("Result matrix C dimensions: %ld x %ld, nnz = %ld\n",
           C_num_rows, C_num_cols, C_nnz);

    // Allocate matrix C
    CUDA_CHECK(cudaMalloc(&d_C_colinds, sizeof(int) * C_nnz));
    CUDA_CHECK(cudaMalloc(&d_C_vals, sizeof(float) * C_nnz));

    // Update matC with the new pointers
    CHECK_CUSPARSE(cusparseCsrSetPointers(matC, d_C_rowptrs, d_C_colinds, d_C_vals));

    // Copy phase
    CHECK_CUSPARSE(cusparseSpGEMM_copy(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                       CUSPARSE_OPERATION_NON_TRANSPOSE,
                                       &alpha, matA, matA, &beta, matC,
                                       CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, spgemmDesc));

    CUDA_CHECK(cudaDeviceSynchronize());
    CPU_TIMER_STOP(cusparse_spgemm);

    CPU_TIMER_STOP(total);

    // Print timing results
    TIMER_PRINT(read_matrix);
    TIMER_PRINT(h2d_copy);
    TIMER_PRINT(cusparse_spgemm);
    TIMER_PRINT(total);

    // Cleanup
    CHECK_CUSPARSE(cusparseSpGEMM_destroyDescr(spgemmDesc));
    CHECK_CUSPARSE(cusparseDestroySpMat(matA));
    CHECK_CUSPARSE(cusparseDestroySpMat(matC));
    CHECK_CUSPARSE(cusparseDestroy(handle));

    CUDA_FREE_SAFE(d_A_rowptrs);
    CUDA_FREE_SAFE(d_A_colinds);
    CUDA_FREE_SAFE(d_A_vals);
    CUDA_FREE_SAFE(d_C_rowptrs);
    CUDA_FREE_SAFE(d_C_colinds);
    CUDA_FREE_SAFE(d_C_vals);
    CUDA_FREE_SAFE(dBuffer1);
    CUDA_FREE_SAFE(dBuffer2);

    mmio::CSR_destroy(&h_csr);

    printf("Done!\n");
    return 0;
}
