from numpy import array, zeros, max, dot, matmul, abs, diag, diagflat
from numpy.linalg import norm
from scipy.linalg import solve, lu_factor, lu_solve
from scipy.optimize import newton

# --- MODO USER (Jacobi con funciones vectoriales de NumPy) ---
def jacobi_user(M, V):
    N = len(V)
    x = zeros(N)
    xn = 1.0 + x
    D = diag(M)
    R = M - diagflat(D)
    tolerance = 1e-10
    k, max_iter = 0, 100

    while norm(xn - x) > tolerance and k < max_iter:
        x = xn
        xn = (V - dot(R, x)) / D
        k += 1

    return x


# --- MODO DEVELOPER (Jacobi) ---
def Jacobi(A, b):
    N = len(b)
    x, D, R = zeros(N), zeros(N), zeros((N, N))
    xn = 1.0 + x
    tolerance = 1e-10
    k, max_iter = 0, 100

    for i in range(N):
        for j in range(N):
            if i == j:
                D[i] = A[i, j]
                R[i, j] = 0.0
            else:
                R[i, j] = A[i, j]

    while norm(xn - x) > tolerance and k < max_iter:
        x = xn
        xn = (b - dot(R, x)) / D
        k += 1

    return x


def jacobi_developer(M, V):
    return Jacobi(M, V)