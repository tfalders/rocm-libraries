/************************************************************************
 * Derived from the BSD3-licensed
 * LAPACK routine (version 3.7.0) --
 *     Univ. of Tennessee, Univ. of California Berkeley,
 *     Univ. of Colorado Denver and NAG Ltd..
 *     April 2012
 * Copyright (C) 2020-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "auxiliary/rocauxiliary_orglq_unglq.hpp"
#include "auxiliary/rocauxiliary_orgqr_ungqr.hpp"
#include "rocblas.hpp"
#include "roclapack_gelqf.hpp"
#include "roclapack_geqrf.hpp"
#include "roclapack_syevj_heevj.hpp"
#include "rocsolver/rocsolver.h"
#include "rocsolver_run_specialized_kernels.hpp"
#include "rocsolver_workspace_helper.hpp"

ROCSOLVER_BEGIN_NAMESPACE

template <typename T, typename SS>
ROCSOLVER_KERNEL void gesvdj_finalize(const rocblas_int n,
                                      SS* SA,
                                      const rocblas_stride strideS,
                                      T* AA,
                                      const rocblas_int lda,
                                      const rocblas_stride strideA,
                                      T* BA,
                                      const rocblas_int ldb,
                                      const rocblas_stride strideB)
{
    rocblas_int tid = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;
    rocblas_int bid = hipBlockIdx_y;

    // array pointers
    SS* S = SA + bid * strideS;
    T* A = AA + bid * strideA;
    T* B = BA + bid * strideB;

    // local variables
    rocblas_int j;
    SS sigma;

    if(tid >= n)
        return;

    for(j = 0; j < n; j++)
    {
        sigma = std::real(A[j + j * lda]);

        if(tid == 0)
            S[j] = std::abs(sigma);

        if(sigma < 0)
            B[tid + j * ldb] = -B[tid + j * ldb];
    }
}

/** Argument checking **/
template <typename T, typename SS, typename W>
rocblas_status rocsolver_gesvdj_argCheck(rocblas_handle handle,
                                         const rocblas_svect left_svect,
                                         const rocblas_svect right_svect,
                                         const rocblas_int m,
                                         const rocblas_int n,
                                         W A,
                                         const rocblas_int lda,
                                         SS* residual,
                                         const rocblas_int max_sweeps,
                                         rocblas_int* n_sweeps,
                                         SS* S,
                                         T* U,
                                         const rocblas_int ldu,
                                         T* V,
                                         const rocblas_int ldv,
                                         rocblas_int* info,
                                         const rocblas_int batch_count = 1)
{
    // order is important for unit tests:

    // 1. invalid/non-supported values
    if(left_svect != rocblas_svect_all && left_svect != rocblas_svect_singular
       && left_svect != rocblas_svect_none)
        return rocblas_status_invalid_value;
    if(right_svect != rocblas_svect_all && right_svect != rocblas_svect_singular
       && right_svect != rocblas_svect_none)
        return rocblas_status_invalid_value;

    // 2. invalid size
    if(n < 0 || m < 0 || lda < m || max_sweeps <= 0 || ldu < 1 || ldv < 1 || batch_count < 0)
        return rocblas_status_invalid_size;
    if((left_svect == rocblas_svect_all || left_svect == rocblas_svect_singular) && ldu < m)
        return rocblas_status_invalid_size;
    if((right_svect == rocblas_svect_all && ldv < n)
       || (right_svect == rocblas_svect_singular && ldv < min(m, n)))
        return rocblas_status_invalid_size;

    // skip pointer check if querying memory size
    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_status_continue;

    // 3. invalid pointers
    if((n * m && !A) || (batch_count && !residual) || (batch_count && !n_sweeps)
       || (min(m, n) && !S) || (batch_count && !info))
        return rocblas_status_invalid_pointer;
    if((left_svect == rocblas_svect_all && m && !U)
       || (left_svect == rocblas_svect_singular && min(m, n) && !U))
        return rocblas_status_invalid_pointer;
    if((right_svect == rocblas_svect_all && n && !V)
       || (right_svect == rocblas_svect_singular && min(m, n) && !V))
        return rocblas_status_invalid_pointer;

    return rocblas_status_continue;
}

/** Helper to calculate workspace sizes **/
template <bool BATCHED, bool STRIDED, typename T, typename SS, typename W>
void rocsolver_gesvdj_getMemorySize(rocblas_handle handle,
                                    const rocblas_svect left_svect,
                                    const rocblas_svect right_svect,
                                    const rocblas_int m,
                                    const rocblas_int n,
                                    W A,
                                    const rocblas_int shiftA,
                                    const rocblas_int lda,
                                    const rocblas_stride strideA,
                                    const SS abstol,
                                    SS* residual,
                                    const rocblas_int max_sweeps,
                                    rocblas_int* n_sweeps,
                                    SS* S,
                                    const rocblas_stride strideS,
                                    T* U,
                                    const rocblas_int ldu,
                                    const rocblas_stride strideU,
                                    T* V,
                                    const rocblas_int ldv,
                                    const rocblas_stride strideV,
                                    rocblas_int* info,
                                    const rocblas_int batch_count,
                                    rocsolver_workspace_helper* work_helper)
{
    // quick return
    if(n == 0 || m == 0 || batch_count == 0)
        return;

    bool leftv = left_svect != rocblas_svect_none;
    bool rightv = right_svect != rocblas_svect_none;
    bool left_full = left_svect == rocblas_svect_all;
    bool right_full = right_svect == rocblas_svect_all;

    // temporary V (m >= n) or U (m < n) storage; used from the first gemm until gesvdj_finalize
    size_t size_VUtmp = 0;
    // temporary U (m >= n) or V (m < n) storage; written after the eigensolver, must survive
    // the QR/LQ factorization
    size_t size_UVtmp = 0;
    // temporary Householder scalars; written by GEQRF/GELQF, read by ORGQR/ORGLQ
    size_t size_tau = sizeof(T) * min(m, n) * batch_count;
    // array of pointers for rocsolver_gemm (batched cases)
    size_t size_workArr = BATCHED ? sizeof(T*) * 2 * batch_count : 0;

    work_helper->set_nested_capacity(2);

    // PHASE 1: Jacobi eigensolver
    rocsolver_workspace_helper* syevj_work = work_helper->add_nested("syevj");

    // PHASE 2: QR/LQ factorization and generation of the orthonormal factor
    rocsolver_workspace_helper* phase2_work = work_helper->add_nested("phase2");
    phase2_work->set_nested_capacity(2);

    if(m >= n)
    {
        // requirements for Jacobi eigensolver (V_gemm = VUtmp is not known yet)
        rocsolver_syevj_heevj_getMemorySize<false, STRIDED, T>(
            handle, rocblas_esort_ascending, rocblas_evect_original, rocblas_fill_upper, n,
            (T*)nullptr, 0, n, n * n, abstol, residual, max_sweeps, n_sweeps, S, strideS, info,
            batch_count, syevj_work);

        // requirements for QR factorization
        // bridge to the unconverted GEQRF; replace with a direct call once it is converted
        rocsolver_workspace_helper* geqrf_work = phase2_work->add_nested("geqrf");
        {
            size_t size_scalars, size_work_workArr, size_Abyx_norms_trfact, size_diag_tmptr,
                size_workArr_qr;
            rocsolver_geqrf_getMemorySize<BATCHED, T>(m, n, batch_count, &size_scalars,
                                                      &size_work_workArr, &size_Abyx_norms_trfact,
                                                      &size_diag_tmptr, &size_workArr_qr);
            geqrf_work->add_scalars<T>();
            geqrf_work->assign_sizes({{"work_workArr", size_work_workArr},
                                      {"Abyx_norms_trfact", size_Abyx_norms_trfact},
                                      {"diag_tmptr", size_diag_tmptr},
                                      {"workArr", size_workArr_qr}});
        }

        // bridge to the unconverted ORGQR/UNGQR; replace with a direct call once it is converted
        rocsolver_workspace_helper* orgqr_work = phase2_work->add_nested("orgqr");
        if(leftv)
        {
            size_t size_scalars, size_work, size_Abyx_tmptr, size_trfact, size_workArr_qr;
            rocsolver_orgqr_ungqr_getMemorySize<BATCHED, T>(
                m, (left_full ? m : n), n, batch_count, &size_scalars, &size_work, &size_Abyx_tmptr,
                &size_trfact, &size_workArr_qr);
            orgqr_work->add_scalars<T>();
            orgqr_work->assign_sizes({{"work", size_work},
                                      {"Abyx_tmptr", size_Abyx_tmptr},
                                      {"trfact", size_trfact},
                                      {"workArr", size_workArr_qr}});
        }

        // extra requirements for temporary V & U storage
        size_VUtmp = sizeof(T) * n * n * batch_count;
        if(!leftv)
            size_UVtmp = sizeof(T) * m * n * batch_count;
    }
    else
    {
        // requirements for Jacobi eigensolver (U_gemm is not known yet)
        rocsolver_syevj_heevj_getMemorySize<false, STRIDED, T>(
            handle, rocblas_esort_ascending, rocblas_evect_original, rocblas_fill_upper, m,
            (T*)nullptr, 0, m, m * m, abstol, residual, max_sweeps, n_sweeps, S, strideS, info,
            batch_count, syevj_work);

        // requirements for LQ factorization
        // bridge to the unconverted GELQF; replace with a direct call once it is converted
        rocsolver_workspace_helper* gelqf_work = phase2_work->add_nested("gelqf");
        {
            size_t size_scalars, size_work_workArr, size_Abyx_norms_trfact, size_diag_tmptr,
                size_workArr_lq;
            rocsolver_gelqf_getMemorySize<BATCHED, T>(m, n, batch_count, &size_scalars,
                                                      &size_work_workArr, &size_Abyx_norms_trfact,
                                                      &size_diag_tmptr, &size_workArr_lq);
            gelqf_work->add_scalars<T>();
            gelqf_work->assign_sizes({{"work_workArr", size_work_workArr},
                                      {"Abyx_norms_trfact", size_Abyx_norms_trfact},
                                      {"diag_tmptr", size_diag_tmptr},
                                      {"workArr", size_workArr_lq}});
        }

        // bridge to the unconverted ORGLQ/UNGLQ; replace with a direct call once it is converted
        rocsolver_workspace_helper* orglq_work = phase2_work->add_nested("orglq");
        if(rightv)
        {
            size_t size_scalars, size_work, size_Abyx_tmptr, size_trfact, size_workArr_lq;
            rocsolver_orglq_unglq_getMemorySize<BATCHED, T>(
                (right_full ? n : m), n, m, batch_count, &size_scalars, &size_work,
                &size_Abyx_tmptr, &size_trfact, &size_workArr_lq);
            orglq_work->add_scalars<T>();
            orglq_work->assign_sizes({{"work", size_work},
                                      {"Abyx_tmptr", size_Abyx_tmptr},
                                      {"trfact", size_trfact},
                                      {"workArr", size_workArr_lq}});
        }

        // extra requirements for temporary U & V storage
        if(!leftv)
            size_VUtmp = sizeof(T) * m * m * batch_count;
        if(!rightv)
            size_UVtmp = sizeof(T) * m * n * batch_count;
    }

    // UVtmp and tau overlap the eigensolver workspace, but not the QR/LQ workspaces
    phase2_work->assign_sizes({{"UVtmp", size_UVtmp}, {"tau", size_tau}});

    // VUtmp lives across all phases; workArr is used by the gemm that writes UVtmp
    work_helper->assign_sizes({{"VUtmp", size_VUtmp}, {"workArr", size_workArr}});
}

template <bool BATCHED, bool STRIDED, typename T, typename SS, typename W>
rocblas_status rocsolver_gesvdj_template(rocblas_handle handle,
                                         const rocblas_svect left_svect,
                                         const rocblas_svect right_svect,
                                         const rocblas_int m,
                                         const rocblas_int n,
                                         W A,
                                         const rocblas_int shiftA,
                                         const rocblas_int lda,
                                         const rocblas_stride strideA,
                                         const SS abstol,
                                         SS* residual,
                                         const rocblas_int max_sweeps,
                                         rocblas_int* n_sweeps,
                                         SS* S,
                                         const rocblas_stride strideS,
                                         T* U,
                                         const rocblas_int ldu,
                                         const rocblas_stride strideU,
                                         T* V,
                                         const rocblas_int ldv,
                                         const rocblas_stride strideV,
                                         rocblas_int* info,
                                         const rocblas_int batch_count,
                                         rocsolver_workspace_helper* work_helper)
{
    ROCSOLVER_ENTER("gesvdj", "leftsv:", left_svect, "rightsv:", right_svect, "m:", m, "n:", n,
                    "shiftA:", shiftA, "lda:", lda, "abstol:", abstol, "max_sweeps:", max_sweeps,
                    "ldu:", ldu, "ldv:", ldv, "bc:", batch_count);

    // quick return
    if(batch_count == 0)
        return rocblas_status_success;

    hipStream_t stream;
    rocblas_get_stream(handle, &stream);

    // quick return
    if(m == 0 || n == 0)
    {
        rocblas_int blocksReset = (batch_count - 1) / BS1 + 1;
        dim3 gridReset(blocksReset, 1, 1);
        dim3 threadsReset(BS1, 1, 1);

        ROCSOLVER_LAUNCH_KERNEL(reset_info, gridReset, threadsReset, 0, stream, residual,
                                batch_count, 0);
        ROCSOLVER_LAUNCH_KERNEL(reset_info, gridReset, threadsReset, 0, stream, n_sweeps,
                                batch_count, 0);
        ROCSOLVER_LAUNCH_KERNEL(reset_info, gridReset, threadsReset, 0, stream, info, batch_count, 0);

        return rocblas_status_success;
    }

    // prepare workspace
    T* VUtmp = work_helper->at<T>("VUtmp");
    T** workArr = work_helper->at<T*>("workArr");
    rocsolver_workspace_helper* syevj_work = work_helper->get_nested("syevj");
    rocsolver_workspace_helper* phase2_work = work_helper->get_nested("phase2");
    T* UVtmp = phase2_work->at<T>("UVtmp");
    T* tau = phase2_work->at<T>("tau");

    // everything must be executed with scalars on the host
    rocblas_pointer_mode_saver saver(handle, rocblas_pointer_mode_host);

    bool leftv = left_svect != rocblas_svect_none;
    bool rightv = right_svect != rocblas_svect_none;
    bool left_full = left_svect == rocblas_svect_all;
    bool right_full = right_svect == rocblas_svect_all;
    T minone = T(-1);
    T one = T(1);
    T zero = T(0);

    if(m >= n)
    {
        // compute -A'A
        T* V_gemm = VUtmp;
        rocblas_int ldv_gemm = n;
        rocblas_int strideV_gemm = n * n;

        rocsolver_gemm(handle, rocblas_operation_conjugate_transpose, rocblas_operation_none, n, n,
                       m, &minone, A, shiftA, lda, strideA, A, shiftA, lda, strideA, &zero, V_gemm,
                       0, ldv_gemm, strideV_gemm, batch_count, workArr);

        // apply eigenvalue decomposition to -A'A, obtaining V as eigenvectors
        rocsolver_syevj_heevj_template<false, STRIDED, T>(
            handle, rocblas_esort_ascending, rocblas_evect_original, rocblas_fill_upper, n, V_gemm,
            0, ldv_gemm, strideV_gemm, abstol, residual, max_sweeps, n_sweeps, S, strideS, info,
            batch_count, syevj_work);

        // compute AV
        T* U_gemm = (leftv ? U : UVtmp);
        rocblas_int ldu_gemm = (leftv ? ldu : m);
        rocblas_int strideU_gemm = (leftv ? strideU : m * n);

        rocsolver_gemm(handle, rocblas_operation_none, rocblas_operation_none, m, n, n, &one, A,
                       shiftA, lda, strideA, V_gemm, 0, ldv_gemm, strideV_gemm, &zero, U_gemm, 0,
                       ldu_gemm, strideU_gemm, batch_count, workArr);

        // apply QR factorization to AV, obtaining U = Q and S = R
        // bridge to the unconverted GEQRF
        rocsolver_workspace_helper* geqrf_work = phase2_work->get_nested("geqrf");
        rocsolver_geqrf_template<false, STRIDED, T>(
            handle, m, n, U_gemm, 0, ldu_gemm, strideU_gemm, tau, n, batch_count,
            geqrf_work->get_scalars<T>(), geqrf_work->at<void>("work_workArr"),
            geqrf_work->at<T>("Abyx_norms_trfact"), geqrf_work->at<T>("diag_tmptr"),
            geqrf_work->at<T*>("workArr"));

        rocblas_int blocks = (n - 1) / BS1 + 1;
        ROCSOLVER_LAUNCH_KERNEL(gesvdj_finalize<T>, dim3(blocks, batch_count, 1), dim3(BS1, 1, 1),
                                0, stream, n, S, strideS, U_gemm, ldu_gemm, strideU_gemm, V_gemm,
                                ldv_gemm, strideV_gemm);

        if(leftv)
        {
            // bridge to the unconverted ORGQR/UNGQR
            rocsolver_workspace_helper* orgqr_work = phase2_work->get_nested("orgqr");
            rocsolver_orgqr_ungqr_template<false, STRIDED, T>(
                handle, m, (left_full ? m : n), n, U_gemm, 0, ldu_gemm, strideU_gemm, tau, n,
                batch_count, orgqr_work->get_scalars<T>(), orgqr_work->at<T>("work"),
                orgqr_work->at<T>("Abyx_tmptr"), orgqr_work->at<T>("trfact"),
                orgqr_work->at<T*>("workArr"));
        }

        // transpose V
        if(rightv)
        {
            rocblas_int blocks_n = (n - 1) / BS2 + 1;
            ROCSOLVER_LAUNCH_KERNEL((copy_trans_mat<T, T>), dim3(blocks_n, blocks_n, batch_count),
                                    dim3(BS2, BS2, 1), 0, stream,
                                    rocblas_operation_conjugate_transpose, n, n, V_gemm, 0,
                                    ldv_gemm, strideV_gemm, V, 0, ldv, strideV);
        }
    }
    else
    {
        // compute -AA'
        T* U_gemm = (leftv ? U : VUtmp);
        rocblas_int ldu_gemm = (leftv ? ldu : m);
        rocblas_int strideU_gemm = (leftv ? strideU : m * m);

        rocsolver_gemm(handle, rocblas_operation_none, rocblas_operation_conjugate_transpose, m, m,
                       n, &minone, A, shiftA, lda, strideA, A, shiftA, lda, strideA, &zero, U_gemm,
                       0, ldu_gemm, strideU_gemm, batch_count, workArr);

        // apply eigenvalue decomposition to -AA', obtaining U as eigenvectors
        rocsolver_syevj_heevj_template<false, STRIDED, T>(
            handle, rocblas_esort_ascending, rocblas_evect_original, rocblas_fill_upper, m, U_gemm,
            0, ldu_gemm, strideU_gemm, abstol, residual, max_sweeps, n_sweeps, S, strideS, info,
            batch_count, syevj_work);

        // compute U'A
        T* V_gemm = (rightv ? V : UVtmp);
        rocblas_int ldv_gemm = (rightv ? ldv : m);
        rocblas_int strideV_gemm = (rightv ? strideV : m * n);

        rocsolver_gemm(handle, rocblas_operation_conjugate_transpose, rocblas_operation_none, m, n,
                       m, &one, U_gemm, 0, ldu_gemm, strideU_gemm, A, shiftA, lda, strideA, &zero,
                       V_gemm, 0, ldv_gemm, strideV_gemm, batch_count, workArr);

        // apply LQ factorization to U'A, obtaining S = L and V' = Q
        // bridge to the unconverted GELQF
        rocsolver_workspace_helper* gelqf_work = phase2_work->get_nested("gelqf");
        rocsolver_gelqf_template<false, STRIDED, T>(
            handle, m, n, V_gemm, 0, ldv_gemm, strideV_gemm, tau, m, batch_count,
            gelqf_work->get_scalars<T>(), gelqf_work->at<void>("work_workArr"),
            gelqf_work->at<T>("Abyx_norms_trfact"), gelqf_work->at<T>("diag_tmptr"),
            gelqf_work->at<T*>("workArr"));

        rocblas_int blocks = (m - 1) / BS1 + 1;
        ROCSOLVER_LAUNCH_KERNEL(gesvdj_finalize<T>, dim3(blocks, batch_count, 1), dim3(BS1, 1, 1),
                                0, stream, m, S, strideS, V_gemm, ldv_gemm, strideV_gemm, U_gemm,
                                ldu_gemm, strideU_gemm);

        if(rightv)
        {
            // bridge to the unconverted ORGLQ/UNGLQ
            rocsolver_workspace_helper* orglq_work = phase2_work->get_nested("orglq");
            rocsolver_orglq_unglq_template<false, STRIDED, T>(
                handle, (right_full ? n : m), n, m, V_gemm, 0, ldv_gemm, strideV_gemm, tau, m,
                batch_count, orglq_work->get_scalars<T>(), orglq_work->at<T>("work"),
                orglq_work->at<T>("Abyx_tmptr"), orglq_work->at<T>("trfact"),
                orglq_work->at<T*>("workArr"));
        }
    }

    return rocblas_status_success;
}

ROCSOLVER_END_NAMESPACE
