from numpy import array, zeros, max, dot, matmul, abs, diag, diagflat
from numpy.linalg import norm
from scipy.linalg import solve, lu_factor, lu_solve
from scipy.optimize import newton

# --- MODO USER (Gauss) ---
def gauss_user(M, V):
    return solve(M, V)


# --- MODO DEVELOPER (Gauss) ---
def pivoting_row_swapping(A, b, k, N):
    s = zeros(N)
    for i in range(k, N):
        s[i] = max(abs(A[i, k:N]))

    pivot = abs(A[k, k] / s[k])
    l = k
    for j in range(k, N):
        if abs(A[j, k] / s[j]) > pivot:
            pivot = abs(A[j, k] / s[j])
            l = j

    if pivot == 0.0:
        print("No se puede resolver")
        exit()

    if l != k:
        A[[k, l], k:N] = A[[l, k], k:N]
        (b[k], b[l]) = (b[l], b[k])


def Gauss(A, b):
    N = len(b)
    x = zeros(N)

    # Eliminacion hacia adelante
    for i in range(0, N):
        pivoting_row_swapping(A, b, i, N)
        for k in range(i + 1, N):
            c = A[k, i] / A[i, i]
            A[k, :] = A[k, :] - c * A[i, :]
            b[k] = b[k] - c * b[i]

    # Sustitucion regresiva
    for i in range(N - 1, -1, -1):
        x[i] = (b[i] - dot(A[i, i + 1:N], x[i + 1:N])) / A[i, i]

    return x


def gauss_developer(M, V):
    A = M[:, :]
    b = V[:]
    return Gauss(A, b)