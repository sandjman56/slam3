'''
    Initially written by Ming Hsiao in MATLAB
    Rewritten in Python by Wei Dong (weidong@andrew.cmu.edu), 2021
'''

from scipy.sparse import csc_matrix, eye
from scipy.sparse.linalg import inv, splu, spsolve, spsolve_triangular
from sparseqr import rz, permutation_vector_to_matrix, solve as qrsolve
import numpy as np
import matplotlib.pyplot as plt


def solve_default(A, b):
    from scipy.sparse.linalg import spsolve
    x = spsolve(A.T @ A, A.T @ b)
    return x, None


def solve_pinv(A, b):
    # TODO: return x s.t. Ax = b using pseudo inverse.
    # just use lstsq, it's basically pinv under the hood
    A_dense = A.toarray()
    x, _, _, _ = np.linalg.lstsq(A_dense, b, rcond=None)
    return x, None


def solve_lu(A, b):
    # TODO: return x, U s.t. Ax = b, and A = LU with LU decomposition.
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.splu.html
    # build normal equations first, then factor
    AtA = csc_matrix(A.T @ A)
    Atb = A.T @ b
    factor = splu(AtA)
    x = factor.solve(Atb)
    U = factor.U
    return x, U


def solve_lu_colamd(A, b):
    # TODO: return x, U s.t. Ax = b, and Permutation_rows A Permutation_cols = LU with reordered LU decomposition.
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.splu.html
    # same as solve_lu but use COLAMD ordering to exploit sparsity
    AtA = csc_matrix(A.T @ A)
    Atb = A.T @ b
    factor = splu(AtA, permc_spec='COLAMD')
    x = factor.solve(Atb)
    U = factor.U
    return x, U


def solve_qr(A, b):
    # TODO: return x, R s.t. Ax = b, and |Ax - b|^2 = |Rx - d|^2 + |e|^2
    # https://github.com/huangjuite/PySPQR
    # rz gives us Q^T [A|b] = [R|Z], so the reduced system is R*x_perm = Z
    N = A.shape[1]
    Z, R, E, rank = rz(A, b, economy=True)
    # solve the triangular system for the permuted x
    x_perm = spsolve_triangular(R, Z, lower=False)
    # un-permute back to original ordering
    x = np.zeros(N)
    x[E] = x_perm
    return x, R


def solve_qr_colamd(A, b):
    # TODO: return x, R s.t. Ax = b, and |Ax - b|^2 = |R E^T x - d|^2 + |e|^2, with reordered QR decomposition (E is the permutation matrix).
    # https://github.com/huangjuite/PySPQR
    # sparseqr uses COLAMD column ordering by default, so this is the same call
    # but we explicitly pass the ordering flag to be clear about what we're doing
    N = A.shape[1]
    Z, R, E, rank = rz(A, b, economy=True, permc_spec='COLAMD')
    x_perm = spsolve_triangular(R, Z, lower=False)
    x = np.zeros(N)
    x[E] = x_perm
    return x, R


def solve(A, b, method='default'):
    '''
    \param A (M, N) Jacobian matrix
    \param b (M, 1) residual vector
    \return x (N, 1) state vector obtained by solving Ax = b.
    '''
    M, N = A.shape

    fn_map = {
        'default': solve_default,
        'pinv': solve_pinv,
        'lu': solve_lu,
        'qr': solve_qr,
        'lu_colamd': solve_lu_colamd,
        'qr_colamd': solve_qr_colamd,
    }

    return fn_map[method](A, b)
