from numpy import array, zeros, max, dot, matmul, abs, diag, diagflat
from numpy.linalg import norm
from scipy.linalg import solve, lu_factor, lu_solve
from scipy.optimize import newton

# --- MODO USER (LU) ---
def lu_user(M, V):
    LU, piv = lu_factor(M)
    return lu_solve((LU, piv), V)


# --- MODO DEVELOPER (LU) ---
def my_lu_factor(A):
    N = len(A)
    U = A[:, :]
    L = zeros((N, N))
    piv = [i for i in range(N)]

    for i in range(N):
        # Pivoteo parcial por columna
        pivot = abs(U[i, i])
        l = i
        for j in range(i + 1, N):
            if abs(U[j, i]) > pivot:
                pivot = abs(U[j, i])
                l = j

        if pivot == 0.0:
            print("The matrix is singular")
            exit()

        if l != i:
            U[[i, l], :] = U[[l, i], :]
            L[[i, l], :i] = L[[l, i], :i]
            (piv[i], piv[l]) = (piv[l], piv[i])

        L[i, i] = 1.0
        for k in range(i + 1, N):
            c = U[k, i] / U[i, i]
            L[k, i] = c
            U[k, i:N] = U[k, i:N] - c * U[i, i:N]

    return L, U, piv


def my_lu_solve(L, U, piv, b):
    N = len(b)
    pb = array([b[piv[i]] for i in range(N)])
    y = zeros(N)
    x = zeros(N)

    # Sustitución progresiva: L * y = P * b
    for i in range(N):
        y[i] = pb[i] - dot(L[i, :i], y[:i])

    # Sustitución regresiva: U * x = y
    for i in range(N - 1, -1, -1):
        x[i] = (y[i] - dot(U[i, i + 1:N], x[i + 1:N])) / U[i, i]

    return x


def lu_developer(M, V):
    L, U, piv = my_lu_factor(M)
    return my_lu_solve(L, U, piv, V)