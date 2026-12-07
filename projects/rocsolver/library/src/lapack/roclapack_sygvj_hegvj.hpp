/************************************************************************
 * Derived from the BSD3-licensed
 * LAPACK routine (version 3.7.0) --
 *     Univ. of Tennessee, Univ. of California Berkeley,
 *     Univ. of Colorado Denver and NAG Ltd..
 *     December 2016
 * Copyright (C) 2021-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 * *************************************************************************/

#pragma once

#include "lib_device_helpers.hpp"
#include "rocblas.hpp"
#include "roclapack_potrf.hpp"
#include "roclapack_syevj_heevj.hpp"
#include "roclapack_sygst_hegst.hpp"
#include "rocsolver/rocsolver.h"
#include "rocsolver_workspace_helper.hpp"

ROCSOLVER_BEGIN_NAMESPACE

template <bool BATCHED, bool STRIDED, typename T, typename S, typename U>
void rocsolver_sygvj_hegvj_getMemorySize(rocblas_handle handle,
                                         const rocblas_eform itype,
                                         const rocblas_evect evect,
                                         const rocblas_fill uplo,
                                         const rocblas_int n,
                                         U A,
                                         const rocblas_stride shiftA,
                                         const rocblas_int lda,
                                         const rocblas_stride strideA,
                                         U B,
                                         const rocblas_stride shiftB,
                                         const rocblas_int ldb,
                                         const rocblas_stride strideB,
                                         const S abstol,
                                         S* residual,
                                         const rocblas_int max_sweeps,
                                         rocblas_int* n_sweeps,
                                         S* W,
                                         const rocblas_stride strideW,
                                         rocblas_int* info,
                                         const rocblas_int batch_count,
                                         rocsolver_workspace_helper* work_helper)
{
    // quick return
    if(n == 0 || batch_count == 0)
        return;

    work_helper->set_nested_capacity(3);

    // bridge to the unconverted POTRF; replace with a direct call once it is converted
    rocsolver_workspace_helper* potrf_work = work_helper->add_nested("potrf");
    bool opt_potrf;
    {
        size_t size_scalars, size_work1, size_work2, size_work3, size_work4, size_pivots, size_iinfo;
        rocsolver_potrf_getMemorySize<BATCHED, STRIDED, T>(
            n, uplo, batch_count, &size_scalars, &size_work1, &size_work2, &size_work3, &size_work4,
            &size_pivots, &size_iinfo, &opt_potrf);
        potrf_work->add_scalars<T>();
        potrf_work->assign_sizes({{"work1", size_work1},
                                  {"work2", size_work2},
                                  {"work3", size_work3},
                                  {"work4", size_work4},
                                  {"pivots", size_pivots},
                                  {"iinfo", size_iinfo}});
    }

    // bridge to the unconverted SYGST/HEGST; replace with a direct call once it is converted
    rocsolver_workspace_helper* sygst_work = work_helper->add_nested("sygst");
    bool opt_sygst;
    {
        size_t size_scalars, size_work_x_temp, size_workArr_temp_arr, size_store_wcs_invA,
            size_invA_arr;
        rocsolver_sygst_hegst_getMemorySize<BATCHED, STRIDED, T>(
            uplo, itype, n, batch_count, &size_scalars, &size_work_x_temp, &size_workArr_temp_arr,
            &size_store_wcs_invA, &size_invA_arr, &opt_sygst);
        sygst_work->add_scalars<T>();
        sygst_work->assign_sizes({{"work_x_temp", size_work_x_temp},
                                  {"workArr_temp_arr", size_workArr_temp_arr},
                                  {"store_wcs_invA", size_store_wcs_invA},
                                  {"invA_arr", size_invA_arr}});
    }

    // requirements for calling SYEVJ/HEEVJ (iinfo is not known yet)
    rocsolver_workspace_helper* syevj_work = work_helper->add_nested("syevj");
    rocsolver_syevj_heevj_getMemorySize<BATCHED, STRIDED, T>(
        handle, rocblas_esort_ascending, evect, uplo, n, A, shiftA, lda, strideA, abstol, residual,
        max_sweeps, n_sweeps, W, strideW, (rocblas_int*)nullptr, batch_count, syevj_work);

    // workspace for the back-transformation (used after all nested calls)
    size_t size_work1 = 0, size_work2 = 0, size_work3 = 0, size_work4 = 0;
    size_t size_workArr = 0;
    bool opt_trsm = true;

    if(evect == rocblas_evect_original)
    {
        if(itype == rocblas_eform_ax || itype == rocblas_eform_abx)
        {
            // requirements for calling TRSM
            rocblas_operation trans
                = (uplo == rocblas_fill_upper ? rocblas_operation_none
                                              : rocblas_operation_conjugate_transpose);
            rocsolver_trsm_mem<BATCHED, STRIDED, T>(rocblas_side_left, trans, n, n, batch_count,
                                                    &size_work1, &size_work2, &size_work3,
                                                    &size_work4, &opt_trsm);
        }
        else
        {
            // size of array of pointers to workspace (TRMM)
            if(BATCHED)
                size_workArr = sizeof(T*) * batch_count;
        }
    }

    // POTRF, SYGST/HEGST and TRSM used to share the same work arrays; keep ANDing their flags so
    // that the TRSM algorithm selection does not change
    bool const optim_mem = opt_potrf && opt_sygst && opt_trsm;
    potrf_work->set_trsm_optim_mem(optim_mem);
    sygst_work->set_trsm_optim_mem(optim_mem);
    work_helper->set_trsm_optim_mem(optim_mem);

    // iinfo receives the info of the eigensolver and must survive until sygv_update_info;
    // work1..4 and workArr are only used after all nested calls
    work_helper->assign_sizes({{"iinfo", sizeof(rocblas_int) * batch_count}},
                              {{"work1", size_work1},
                               {"work2", size_work2},
                               {"work3", size_work3},
                               {"work4", size_work4},
                               {"workArr", size_workArr}});
}

template <typename T, typename S>
rocblas_status rocsolver_sygvj_hegvj_argCheck(rocblas_handle handle,
                                              const rocblas_eform itype,
                                              const rocblas_evect evect,
                                              const rocblas_fill uplo,
                                              const rocblas_int n,
                                              T A,
                                              const rocblas_int lda,
                                              T B,
                                              const rocblas_int ldb,
                                              S* residual,
                                              const rocblas_int max_sweeps,
                                              rocblas_int* n_sweeps,
                                              S* W,
                                              rocblas_int* info,
                                              const rocblas_int batch_count = 1)
{
    // order is important for unit tests:

    // 1. invalid/non-supported values
    if(itype != rocblas_eform_ax && itype != rocblas_eform_abx && itype != rocblas_eform_bax)
        return rocblas_status_invalid_value;
    if(evect != rocblas_evect_none && evect != rocblas_evect_original)
        return rocblas_status_invalid_value;
    if(uplo != rocblas_fill_upper && uplo != rocblas_fill_lower)
        return rocblas_status_invalid_value;

    // 2. invalid size
    if(n < 0 || lda < n || ldb < n || max_sweeps <= 0 || batch_count < 0)
        return rocblas_status_invalid_size;

    // skip pointer check if querying memory size
    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_status_continue;

    // 3. invalid pointers
    if((n && !A) || (n && !B) || (n && !W) || (batch_count && !residual)
       || (batch_count && !n_sweeps) || (batch_count && !info))
        return rocblas_status_invalid_pointer;

    return rocblas_status_continue;
}

template <bool BATCHED, bool STRIDED, typename T, typename S, typename U, bool COMPLEX = rocblas_is_complex<T>>
rocblas_status rocsolver_sygvj_hegvj_template(rocblas_handle handle,
                                              const rocblas_eform itype,
                                              const rocblas_evect evect,
                                              const rocblas_fill uplo,
                                              const rocblas_int n,
                                              U A,
                                              const rocblas_stride shiftA,
                                              const rocblas_int lda,
                                              const rocblas_stride strideA,
                                              U B,
                                              const rocblas_stride shiftB,
                                              const rocblas_int ldb,
                                              const rocblas_stride strideB,
                                              const S abstol,
                                              S* residual,
                                              const rocblas_int max_sweeps,
                                              rocblas_int* n_sweeps,
                                              S* W,
                                              const rocblas_stride strideW,
                                              rocblas_int* info,
                                              const rocblas_int batch_count,
                                              rocsolver_workspace_helper* work_helper)
{
    ROCSOLVER_ENTER("sygvj_hegvj", "itype:", itype, "evect:", evect, "uplo:", uplo, "n:", n,
                    "shiftA:", shiftA, "lda:", lda, "shiftB:", shiftB, "ldb:", ldb,
                    "abstol:", abstol, "max_sweeps:", max_sweeps, "bc:", batch_count);

    // quick return
    if(batch_count == 0)
        return rocblas_status_success;

    hipStream_t stream;
    rocblas_get_stream(handle, &stream);

    rocblas_int blocksReset = (batch_count - 1) / BS1 + 1;
    dim3 gridReset(blocksReset, 1, 1);
    dim3 threadsReset(BS1, 1, 1);

    // quick return
    if(n == 0)
    {
        ROCSOLVER_LAUNCH_KERNEL(reset_info, gridReset, threadsReset, 0, stream, residual,
                                batch_count, 0);
        ROCSOLVER_LAUNCH_KERNEL(reset_info, gridReset, threadsReset, 0, stream, n_sweeps,
                                batch_count, 0);
        ROCSOLVER_LAUNCH_KERNEL(reset_info, gridReset, threadsReset, 0, stream, info, batch_count, 0);

        return rocblas_status_success;
    }

    // prepare workspace
    bool const optim_mem = work_helper->get_trsm_optim_mem();
    rocblas_int* iinfo = work_helper->at<rocblas_int>("iinfo");
    void* work1 = work_helper->at<void>("work1");
    void* work2 = work_helper->at<void>("work2");
    void* work3 = work_helper->at<void>("work3");
    void* work4 = work_helper->at<void>("work4");
    T** workArr = work_helper->at<T*>("workArr");
    rocsolver_workspace_helper* potrf_work = work_helper->get_nested("potrf");
    rocsolver_workspace_helper* sygst_work = work_helper->get_nested("sygst");
    rocsolver_workspace_helper* syevj_work = work_helper->get_nested("syevj");

    // everything must be executed with scalars on the host
    rocblas_pointer_mode_saver saver(handle, rocblas_pointer_mode_host);

    // constants for rocblas functions calls
    T one = 1;

    // perform Cholesky factorization of B
    // (bridge to the unconverted POTRF)
    rocsolver_potrf_template<BATCHED, STRIDED, T, rocblas_int, rocblas_int, S>(
        handle, uplo, n, B, shiftB, ldb, strideB, info, batch_count, potrf_work->get_scalars<T>(),
        potrf_work->at<void>("work1"), potrf_work->at<void>("work2"), potrf_work->at<void>("work3"),
        potrf_work->at<void>("work4"), potrf_work->at<T>("pivots"),
        potrf_work->at<rocblas_int>("iinfo"), potrf_work->get_trsm_optim_mem());

    /** (TODO: Strictly speaking, computations should stop here is B is not positive definite.
        A should not be modified in this case as no eigenvalues or eigenvectors can be computed.
        Need to find a way to do this efficiently; for now A will be destroyed in the non
        positive-definite case) **/

    // reduce to standard eigenvalue problem and solve
    // (bridge to the unconverted SYGST/HEGST)
    rocsolver_sygst_hegst_template<BATCHED, STRIDED, T, S>(
        handle, itype, uplo, n, A, shiftA, lda, strideA, B, shiftB, ldb, strideB, batch_count,
        sygst_work->get_scalars<T>(), sygst_work->at<void>("work_x_temp"),
        sygst_work->at<void>("workArr_temp_arr"), sygst_work->at<void>("store_wcs_invA"),
        sygst_work->at<void>("invA_arr"), sygst_work->get_trsm_optim_mem());

    rocsolver_syevj_heevj_template<BATCHED, STRIDED, T>(
        handle, rocblas_esort_ascending, evect, uplo, n, A, shiftA, lda, strideA, abstol, residual,
        max_sweeps, n_sweeps, W, strideW, iinfo, batch_count, syevj_work);

    // combine info from POTRF with info from SYEV/HEEV
    ROCSOLVER_LAUNCH_KERNEL(sygv_update_info, gridReset, threadsReset, 0, stream, info, iinfo, n,
                            batch_count);

    /** (TODO: Similarly, if only neig < n eigenvalues converged, TRSM or TRMM below should not
        work with the entire matrix. Need to find a way to do this efficiently; for now we ignore
        iinfo and set neig = n) **/

    rocblas_int neig = n; //number of converged eigenvalues

    // backtransform eigenvectors
    if(evect == rocblas_evect_original)
    {
        if(itype == rocblas_eform_ax || itype == rocblas_eform_abx)
        {
            if(uplo == rocblas_fill_upper)
                rocsolver_trsm_upper<BATCHED, STRIDED, T>(
                    handle, rocblas_side_left, rocblas_operation_none, rocblas_diagonal_non_unit, n,
                    n, B, shiftB, ldb, strideB, A, shiftA, lda, strideA, batch_count, optim_mem,
                    work1, work2, work3, work4);
            else
                rocsolver_trsm_lower<BATCHED, STRIDED, T>(
                    handle, rocblas_side_left, rocblas_operation_conjugate_transpose,
                    rocblas_diagonal_non_unit, n, n, B, shiftB, ldb, strideB, A, shiftA, lda,
                    strideA, batch_count, optim_mem, work1, work2, work3, work4);
        }
        else
        {
            rocblas_operation trans
                = (uplo == rocblas_fill_upper ? rocblas_operation_conjugate_transpose
                                              : rocblas_operation_none);
            rocblasCall_trmm(handle, rocblas_side_left, uplo, trans, rocblas_diagonal_non_unit, n,
                             neig, &one, 0, B, shiftB, ldb, strideB, A, shiftA, lda, strideA,
                             batch_count, workArr);
        }
    }

    return rocblas_status_success;
}

ROCSOLVER_END_NAMESPACE
