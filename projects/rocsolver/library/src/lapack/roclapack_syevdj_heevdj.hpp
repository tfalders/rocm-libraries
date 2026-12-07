/************************************************************************
 * Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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
 * ************************************************************************/

#pragma once

#include "auxiliary/rocauxiliary_ormtr_unmtr.hpp"
#include "auxiliary/rocauxiliary_stedcj.hpp"
#include "lib_device_helpers.hpp"
#include "rocblas.hpp"
#include "roclapack_sytrd_hetrd.hpp"
#include "rocsolver/rocsolver.h"
#include "rocsolver_workspace_helper.hpp"

ROCSOLVER_BEGIN_NAMESPACE

/** Helper to calculate workspace sizes **/
template <bool BATCHED, bool STRIDED, typename T, typename S, typename W>
void rocsolver_syevdj_heevdj_getMemorySize(rocblas_handle handle,
                                           const rocblas_evect evect,
                                           const rocblas_fill uplo,
                                           const rocblas_int n,
                                           W A,
                                           const rocblas_int shiftA,
                                           const rocblas_int lda,
                                           const rocblas_stride strideA,
                                           S* D,
                                           const rocblas_stride strideD,
                                           rocblas_int* info,
                                           const rocblas_int batch_count,
                                           rocsolver_workspace_helper* work_helper)
{
    // quick return
    if(n <= 1 || batch_count == 0)
        return;

    // if size too small or no vectors required
    if(evect != rocblas_evect_original || n < SYEVDJ_MIN_DC_SIZE)
    {
        work_helper->set_nested_capacity(1);

        // requirements for jacobi (residual and n_sweeps are not known yet)
        rocsolver_workspace_helper* syevj_work = work_helper->add_nested("syevj");
        rocsolver_syevj_heevj_getMemorySize<BATCHED, STRIDED, T>(
            handle, rocblas_esort_ascending, evect, uplo, n, A, shiftA, lda, strideA, (S)0,
            (S*)nullptr, 20, (rocblas_int*)nullptr, D, strideD, info, batch_count, syevj_work);

        // space to store the residual and the number of sweeps (written by jacobi)
        work_helper->assign_sizes({{"residual", sizeof(S) * batch_count},
                                   {"n_sweeps", sizeof(rocblas_int) * batch_count}});

        return;
    }

    // the callees below used to share one array of pointers of this size
    size_t const size_workArr_min = BATCHED ? 2 * sizeof(T*) * batch_count : 0;

    work_helper->set_nested_capacity(3);

    // requirements for tridiagonalization (sytrd/hetrd)
    // bridge to the unconverted SYTRD/HETRD; replace with a direct call once it is converted
    rocsolver_workspace_helper* sytrd_work = work_helper->add_nested("sytrd");
    {
        size_t size_scalars, size_work_Acpy, size_norms, size_tmptau_W, size_workArr;
        rocsolver_sytrd_hetrd_getMemorySize<BATCHED, T>(n, batch_count, &size_scalars,
                                                        &size_work_Acpy, &size_norms,
                                                        &size_tmptau_W, &size_workArr, false);
        sytrd_work->add_scalars<T>();
        sytrd_work->assign_sizes({{"work_Acpy", size_work_Acpy},
                                  {"norms", size_norms},
                                  {"tmptau_W", size_tmptau_W},
                                  {"workArr", std::max(size_workArr, size_workArr_min)}});
    }

    // extra requirements for computing eigenvalues and vectors (stedcj)
    // bridge to the unconverted STEDCJ; replace with a direct call once it is converted
    rocsolver_workspace_helper* stedcj_work = work_helper->add_nested("stedcj");
    {
        size_t size_work_stack, size_tempvect, size_tempgemm, size_tmpz, size_splits_map,
            size_workArr;
        rocsolver_stedcj_getMemorySize<BATCHED, T, S>(
            rocblas_evect_tridiagonal, n, batch_count, &size_work_stack, &size_tempvect,
            &size_tempgemm, &size_tmpz, &size_splits_map, &size_workArr);
        stedcj_work->assign_sizes({{"work_stack", size_work_stack},
                                   {"tempvect", size_tempvect},
                                   {"tempgemm", size_tempgemm},
                                   {"tmpz", size_tmpz},
                                   {"splits_map", size_splits_map},
                                   {"workArr", std::max(size_workArr, size_workArr_min)}});
    }

    // extra requirements for ormtr/unmtr
    // bridge to the unconverted ORMTR/UNMTR; replace with a direct call once it is converted
    rocsolver_workspace_helper* ormtr_work = work_helper->add_nested("ormtr");
    {
        size_t size_scalars, size_AbyxORwork, size_diagORtmptr, size_trfact, size_workArr;
        rocsolver_ormtr_unmtr_getMemorySize<BATCHED, T>(
            rocblas_side_left, uplo, n, n, batch_count, &size_scalars, &size_AbyxORwork,
            &size_diagORtmptr, &size_trfact, &size_workArr);
        ormtr_work->add_scalars<T>();
        ormtr_work->assign_sizes({{"AbyxORwork", size_AbyxORwork},
                                  {"diagORtmptr", size_diagORtmptr},
                                  {"trfact", size_trfact},
                                  {"workArr", std::max(size_workArr, size_workArr_min)}});
    }

    // superdiagonal of tridiag form, householder scalars and temp space for eigenvectors;
    // all of them are carried across the nested calls
    work_helper->assign_sizes({{"E", sizeof(S) * n * batch_count},
                               {"tau", sizeof(T) * n * batch_count},
                               {"vec", sizeof(T) * n * n * batch_count}});
}

/** Argument checking **/
template <typename T, typename S>
rocblas_status rocsolver_syevdj_heevdj_argCheck(rocblas_handle handle,
                                                const rocblas_evect evect,
                                                const rocblas_fill uplo,
                                                const rocblas_int n,
                                                T A,
                                                const rocblas_int lda,
                                                S* D,
                                                rocblas_int* info,
                                                const rocblas_int batch_count = 1)
{
    // order is important for unit tests:

    // 1. invalid/non-supported values
    if((evect != rocblas_evect_original && evect != rocblas_evect_none)
       || (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper))
        return rocblas_status_invalid_value;

    // 2. invalid size
    if(n < 0 || lda < n || batch_count < 0)
        return rocblas_status_invalid_size;

    // skip pointer check if querying memory size
    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_status_continue;

    // 3. invalid pointers
    if((n && !A) || (n && !D) || (batch_count && !info))
        return rocblas_status_invalid_pointer;

    return rocblas_status_continue;
}

template <bool BATCHED, bool STRIDED, typename T, typename S, typename W>
rocblas_status rocsolver_syevdj_heevdj_template(rocblas_handle handle,
                                                const rocblas_evect evect,
                                                const rocblas_fill uplo,
                                                const rocblas_int n,
                                                W A,
                                                const rocblas_int shiftA,
                                                const rocblas_int lda,
                                                const rocblas_stride strideA,
                                                S* D,
                                                const rocblas_stride strideD,
                                                rocblas_int* info,
                                                const rocblas_int batch_count,
                                                rocsolver_workspace_helper* work_helper)
{
    ROCSOLVER_ENTER("syevdj_heevdj", "evect:", evect, "uplo:", uplo, "n:", n, "shiftA:", shiftA,
                    "lda:", lda, "bc:", batch_count);

    // quick return
    if(batch_count == 0)
        return rocblas_status_success;

    hipStream_t stream;
    rocblas_get_stream(handle, &stream);

    rocblas_int blocksReset = (batch_count - 1) / BS1 + 1;
    dim3 gridReset(blocksReset, 1, 1);
    dim3 threads(BS1, 1, 1);

    // info = 0
    ROCSOLVER_LAUNCH_KERNEL(reset_info, gridReset, threads, 0, stream, info, batch_count, 0);

    // quick return
    if(n == 0)
        return rocblas_status_success;

    // quick return for n = 1 (scalar case)
    if(n == 1)
    {
        ROCSOLVER_LAUNCH_KERNEL(syev_scalar_case<T>, gridReset, threads, 0, stream, evect, A,
                                strideA, D, strideD, batch_count);
        return rocblas_status_success;
    }

    // TODO: Scale the matrix

    if(evect != rocblas_evect_original || n < SYEVDJ_MIN_DC_SIZE)
    {
        // **** do not use D&C approach ****

        // prepare workspace
        S* residual = work_helper->at<S>("residual");
        rocblas_int* n_sweeps = work_helper->at<rocblas_int>("n_sweeps");
        rocsolver_workspace_helper* syevj_work = work_helper->get_nested("syevj");

        rocsolver_syevj_heevj_template<BATCHED, STRIDED, T>(
            handle, rocblas_esort_ascending, evect, uplo, n, A, shiftA, lda, strideA, (S)0,
            residual, 20, n_sweeps, D, strideD, info, batch_count, syevj_work);
    }
    else
    {
        // **** Use D&C approach ****

        // prepare workspace
        S* workE = work_helper->at<S>("E");
        T* workTau = work_helper->at<T>("tau");
        T* workVec = work_helper->at<T>("vec");
        rocsolver_workspace_helper* sytrd_work = work_helper->get_nested("sytrd");
        rocsolver_workspace_helper* stedcj_work = work_helper->get_nested("stedcj");
        rocsolver_workspace_helper* ormtr_work = work_helper->get_nested("ormtr");

        // reduce A to tridiagonal form
        // (Note: a tridiag form is necessary to apply D&C. To solve the subblocks with Jacobi will
        // require copy D and E into a full tridiag matrix however, given all the zeros above the super diagonal,
        // it is expected that the algorithm converges in fewer sweeps)
        // (bridge to the unconverted SYTRD/HETRD)
        rocsolver_sytrd_hetrd_template<BATCHED>(
            handle, uplo, n, A, shiftA, lda, strideA, D, strideD, workE, n, workTau, n, batch_count,
            sytrd_work->get_scalars<T>(), sytrd_work->at<T>("work_Acpy"), sytrd_work->at<T>("norms"),
            sytrd_work->at<T>("tmptau_W"), sytrd_work->at<T*>("workArr"), false);

        constexpr bool ISBATCHED = BATCHED || STRIDED;
        const rocblas_int ldv = n;
        const rocblas_stride strideV = n * n;

        // solve with Jacobi solver
        // (bridge to the unconverted STEDCJ)
        rocsolver_stedcj_template<false, ISBATCHED, T>(
            handle, rocblas_evect_tridiagonal, n, D, strideD, workE, n, workVec, 0, ldv, strideV,
            info, batch_count, stedcj_work->at<void>("work_stack"), stedcj_work->at<S>("tempvect"),
            stedcj_work->at<S>("tempgemm"), stedcj_work->at<S>("tmpz"),
            stedcj_work->at<rocblas_int>("splits_map"), stedcj_work->at<S*>("workArr"));

        // update vectors
        // (bridge to the unconverted ORMTR/UNMTR)
        rocsolver_ormtr_unmtr_template<BATCHED, STRIDED>(
            handle, rocblas_side_left, uplo, rocblas_operation_none, n, n, A, shiftA, lda, strideA,
            workTau, n, workVec, 0, ldv, strideV, batch_count, ormtr_work->get_scalars<T>(),
            ormtr_work->at<T>("AbyxORwork"), ormtr_work->at<T>("diagORtmptr"),
            ormtr_work->at<T>("trfact"), ormtr_work->at<T*>("workArr"));

        // copy vectors into A
        const rocblas_int copyblocks = (n - 1) / BS2 + 1;
        ROCSOLVER_LAUNCH_KERNEL(copy_mat<T>, dim3(copyblocks, copyblocks, batch_count),
                                dim3(BS2, BS2), 0, stream, n, n, workVec, 0, ldv, strideV, A,
                                shiftA, lda, strideA);
    }

    return rocblas_status_success;
}

ROCSOLVER_END_NAMESPACE
