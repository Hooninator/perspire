#pragma once

#include "common.h"
#include "coo.cuh"

using namespace dmmio::partitioning::indextransform;

namespace perspire
{


struct DistCSR
{

    DistCSR(const char * fpath)
    {

        int np, rank;
        MPI_Comm_size(MPI_COMM_WORLD, &np);
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);

        MPI_PRINT_ONCE("Starting dcoo read\n");
        fflush(stdout);
        mmio::Matrix_Metadata * meta = new mmio::Matrix_Metadata();
        dmmio::DCOO<int, float> * dcoo = dmmio::DCOO_read<int, float>(fpath,
                                                                      np, rank,
                                                                      1, 1, np,
                                                                      dmmio::PartitioningType::Naive,
                                                                      dmmio::Operation::None,
                                                                      true, meta, 1);
        this->grid = *(dcoo->partitioning->grid);

        MPI_Barrier(MPI_COMM_WORLD);
        MPI_PRINT_ONCE("Done dcoo\n");
        fflush(stdout);


        loc_nnz = dcoo->coo->nnz;

        glob_ncols = dcoo->coo->ncols;

        loc_ncols = glob_ncols;

        MPI_Allreduce(&loc_nnz, &glob_nnz, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

        while (dcoo->coo->nrows % (dcoo->partitioning->grid->col_size * dcoo->partitioning->grid->node_size ) != 0 &&
                dcoo->coo->nrows % (dcoo->partitioning->grid->row_size ))
        {
            dcoo->coo->nrows++;
        }

        while (dcoo->coo->ncols % (dcoo->partitioning->grid->col_size * dcoo->partitioning->grid->node_size ) != 0 &&
                dcoo->coo->ncols % (dcoo->partitioning->grid->row_size ))
        {
            dcoo->coo->ncols++;
        }

        int max_dim = max(dcoo->coo->ncols, dcoo->coo->nrows);

        glob_nrows = dcoo->coo->nrows;

        dcoo->coo->nrows /= (dcoo->partitioning->grid->col_size * dcoo->partitioning->grid->node_size);
        dcoo->coo->ncols /= dcoo->partitioning->grid->row_size;

        loc_nrows = dcoo->coo->nrows;

        for (int i=0; i<dcoo->coo->nnz; i++)
        {
            dcoo->coo->row[i] = global2local::row(dcoo->partitioning, dcoo->coo->row[i]);
            dcoo->coo->col[i] = global2local::col(dcoo->partitioning, dcoo->coo->col[i]);
        }

        mmio::CSR<int, float> * loc_csr = mmio::COO2CSR(dcoo->coo);

        MPI_Barrier(MPI_COMM_WORLD);
        MPI_PRINT_ONCE("Done loc_csr\n");
        fflush(stdout);

        dmmio::DCOO_destroy<int,float>(&dcoo);

        MPI_Barrier(MPI_COMM_WORLD);
        MPI_PRINT_ONCE("Done DCOO_destroy\n");
        fflush(stdout);

        int max_nnz;
        MPI_Allreduce(&loc_nnz, &max_nnz, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

        std::cout << "loc_nrows: " << loc_nrows << std::endl;

        ds_rowptrs = (int*)nvshmem_malloc(sizeof(int) * (loc_nrows + 1) );
        ds_colinds = (int*)nvshmem_malloc(sizeof(int) * max_nnz);
        ds_vals = (float*)nvshmem_malloc(sizeof(float) * max_nnz);

        nvshmem_fence();

        h2d_copy(loc_csr->row_ptr, loc_nrows + 1, ds_rowptrs);
        h2d_copy(loc_csr->col_idx, loc_nnz, ds_colinds);
        h2d_copy(loc_csr->val, loc_nnz, ds_vals);

        mmio::CSR_destroy<int, float>(&loc_csr);
    }


    ~DistCSR()
    {
        //nvshmem_free(ds_rowptrs);
        //nvshmem_free(ds_colinds);
        //nvshmem_free(ds_vals);
    }


    int * ds_rowptrs;
    int * ds_colinds;
    float * ds_vals;

    int glob_nnz;
    int glob_nrows;
    int glob_ncols;

    int loc_nnz;
    int loc_nrows;
    int loc_ncols;


    dmmio::ProcessGrid grid;

};


struct CSR
{



    CSR(mmio::CSR<int, float> * mmio_csr, int * d_rowptrs, int * d_colinds, float * d_vals):
        nnz(mmio_csr->nnz),
        nrows(mmio_csr->nrows),
        ncols(mmio_csr->ncols),
        d_rowptrs(d_rowptrs),
        d_colinds(d_colinds),
        d_vals(d_vals)
    {

        h2d_copy(mmio_csr->row_ptr, this->nrows+1, this->d_rowptrs);
        h2d_copy(mmio_csr->col_idx,this->nnz, this->d_colinds);
        h2d_copy(mmio_csr->val, this->nnz, this->d_vals);
        
    }


    CSR(CSR& other)
    {
        this->nnz = other.nnz;
        this->nrows = other.nrows;
        this->ncols = other.ncols;

        d2d_copy(&(this->d_rowptrs), other.d_rowptrs, this->nrows+1);
        d2d_copy(&(this->d_colinds), other.d_colinds, this->nnz);
        d2d_copy(&(this->d_vals), other.d_vals, this->nnz);

    }


    CSR(COO& coo)
    {
        //TODO
    }


    ~CSR()
    {
        CUDA_FREE_SAFE(d_rowptrs);
        CUDA_FREE_SAFE(d_colinds);
        CUDA_FREE_SAFE(d_vals);
    }

    int nnz;
    int nrows;
    int ncols;

    int * d_rowptrs;
    int * d_colinds;
    float * d_vals;
};


} //perspire


