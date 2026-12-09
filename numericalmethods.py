import numpy as np
from scipy.integrate import trapezoid, simpson
from scipy.optimize import newton, bisect
from scipy.linalg import lu_factor, lu_solve, solve, solve_triangular
from scipy.interpolate import lagrange


# region LU

def user_lu(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resuelve A * x = b mediante factorización LU con pivoteo parcial de SciPy."""
    LU, piv = lu_factor(A)
    return lu_solve((LU, piv), b)


def my_lu_factor(A_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula la descomposición P * A = L * U con pivoteo parcial (método de Doolittle)."""
    U = A_in.astype(float).copy()
    N = U.shape[0]
    L = np.eye(N, dtype=float)
    P = np.eye(N, dtype=float)

    for k in range(N - 1):
        pivote_idx = k + int(np.argmax(np.abs(U[k:N, k])))
        if abs(U[pivote_idx, k]) < 1e-15:
            raise ValueError("La matriz es singular y no admite factorización LU única.")

        if pivote_idx != k:
            U[[k, pivote_idx], k:N] = U[[pivote_idx, k], k:N]
            P[[k, pivote_idx], :] = P[[pivote_idx, k], :]
            if k > 0:
                L[[k, pivote_idx], :k] = L[[pivote_idx, k], :k]

        for i in range(k + 1, N):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:N] = U[i, k:N] - L[i, k] * U[k, k:N]

    return P, L, U


def my_lu(A_in: np.ndarray, b_in: np.ndarray) -> np.ndarray:
    """Resuelve el sistema A * x = b utilizando my_lu_factor."""
    P, L, U = my_lu_factor(A_in)
    b_perm = P @ b_in.astype(float)
    N = len(b_perm)

    y = np.zeros(N, dtype=float)
    for i in range(N):
        y[i] = b_perm[i] - np.dot(L[i, :i], y[:i])

    x = np.zeros(N, dtype=float)
    for i in range(N - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i + 1:N], x[i + 1:N])) / U[i, i]

    return x
# endregion


# region GAUSS

def user_gauss(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resuelve el sistema lineal genérico A * x = b usando scipy.linalg.solve."""
    return solve(A, b)


def my_pivoting_row_swapping(A: np.ndarray, b: np.ndarray, k: int, N: int) -> None:
    """Pivoteo parcial escalado en la columna k para garantizar estabilidad numérica."""
    s = np.max(np.abs(A[k:N, k:N]), axis=1)
    if np.any(s < 1e-15):
        raise ValueError("La matriz del sistema es singular (fila nula).")

    ratios = np.abs(A[k:N, k]) / s
    l = k + int(np.argmax(ratios))

    if abs(A[l, k]) < 1e-15:
        raise ValueError("La matriz del sistema es singular (pivote nulo).")

    if l != k:
        A[[k, l], k:N] = A[[l, k], k:N]
        b[k], b[l] = b[l], b[k]


def my_gauss(A_in: np.ndarray, b_in: np.ndarray) -> np.ndarray:
    """Resuelve A * x = b mediante eliminación gaussiana con pivoteo parcial escalado."""
    A = A_in.astype(float).copy()
    b = b_in.astype(float).copy()
    N = len(b)
    x = np.zeros(N, dtype=float)

    # Eliminación hacia adelante
    for i in range(N):
        my_pivoting_row_swapping(A, b, i, N)
        for k in range(i + 1, N):
            factor = A[k, i] / A[i, i]
            A[k, i:N] = A[k, i:N] - factor * A[i, i:N]
            b[k] = b[k] - factor * b[i]

    # Sustitución regresiva
    for i in range(N - 1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i + 1:N], x[i + 1:N])) / A[i, i]

    return x
# endregion


# region GAUSS-SEIDEL

def user_gauss_seidel(
    A: np.ndarray,
    b: np.ndarray,
    tolerancia: float = 1e-10,
    max_iter: int = 1000
) -> np.ndarray:
    """Resuelve A * x = b con Gauss-Seidel matricial usando scipy.linalg.solve_triangular."""
    if np.any(np.abs(np.diag(A)) < 1e-15):
        raise ValueError("La diagonal principal contiene ceros; Gauss-Seidel no es aplicable.")

    L_inf = np.tril(A)       # Parte triangular inferior + diagonal
    U_sup = np.triu(A, k=1)  # Parte triangular superior estricta
    x = np.zeros_like(b, dtype=float)

    for _ in range(max_iter):
        x_nuevo = solve_triangular(L_inf, b - U_sup @ x, lower=True)
        if np.linalg.norm(x_nuevo - x) < tolerancia:
            return x_nuevo
        x = x_nuevo

    raise RuntimeError(f"Gauss-Seidel no convergió en {max_iter} iteraciones.")


def my_gauss_seidel(
    A_in: np.ndarray,
    b_in: np.ndarray,
    tolerancia: float = 1e-10,
    max_iter: int = 1000
) -> np.ndarray:
    """Resuelve A * x = b mediante Gauss-Seidel componente a componente."""
    A = A_in.astype(float)
    b = b_in.astype(float)
    N = len(b)

    if np.any(np.abs(np.diag(A)) < 1e-15):
        raise ValueError("Gauss-Seidel requiere elementos no nulos en la diagonal principal.")

    x = np.zeros(N, dtype=float)

    for _ in range(max_iter):
        x_anterior = x.copy()
        for i in range(N):
            suma_nuevos = np.dot(A[i, :i], x[:i])
            suma_antiguos = np.dot(A[i, i + 1:], x[i + 1:])
            x[i] = (b[i] - suma_nuevos - suma_antiguos) / A[i, i]

        if np.linalg.norm(x - x_anterior) < tolerancia:
            return x

    raise RuntimeError(f"Gauss-Seidel no convergió tras {max_iter} iteraciones.")
# endregion


# region JACOBI

def user_jacobi(
    A: np.ndarray,
    b: np.ndarray,
    tolerancia: float = 1e-10,
    max_iter: int = 1000
) -> np.ndarray:
    """Resuelve A * x = b mediante Jacobi usando las funciones vectoriales de NumPy."""
    d = np.diag(A)
    if np.any(np.abs(d) < 1e-15):
        raise ValueError("La diagonal principal contiene ceros; Jacobi no es aplicable.")

    R = A - np.diagflat(d)
    x = np.zeros_like(b, dtype=float)

    for _ in range(max_iter):
        x_nuevo = (b - R @ x) / d
        if np.linalg.norm(x_nuevo - x) < tolerancia:
            return x_nuevo
        x = x_nuevo

    raise RuntimeError(f"Jacobi no convergió en {max_iter} iteraciones.")


def my_jacobi(
    A_in: np.ndarray,
    b_in: np.ndarray,
    tolerancia: float = 1e-10,
    max_iter: int = 1000
) -> np.ndarray:
    """Resuelve A * x = b mediante el método iterativo vectorizado de Jacobi."""
    A = A_in.astype(float)
    b = b_in.astype(float)
    N = len(b)

    D = np.diag(A)
    if np.any(np.abs(D) < 1e-15):
        raise ValueError("Jacobi requiere elementos no nulos en la diagonal principal.")

    R = A - np.diagflat(D)
    x = np.zeros(N, dtype=float)

    for _ in range(max_iter):
        x_nuevo = (b - np.dot(R, x)) / D
        if np.linalg.norm(x_nuevo - x) < tolerancia:
            return x_nuevo
        x = x_nuevo

    raise RuntimeError(f"Jacobi no convergió tras {max_iter} iteraciones.")
# endregion


# region LINEAL REGRESSION

def user_regresion_lineal(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    m, n = np.polyfit(x, y, 1)
    return float(m), float(n)


def my_regresion_lineal(x, y) -> tuple[float, float]:
    N = len(x)
    sum_x = 0.0
    sum_y = 0.0
    sum_x2 = 0.0
    sum_xy = 0.0

    for i in range(N):
        sum_x += x[i]
        sum_y += y[i]
        sum_x2 += x[i] ** 2
        sum_xy += x[i] * y[i]

    m = (N * sum_xy - sum_x * sum_y) / (N * sum_x2 - sum_x ** 2)
    n = (sum_y - m * sum_x) / N

    return float(m), float(n)
# endregion


# region LAGRANGE INTERPOLATION

def user_lagrange(x_data, y_data, x_eval):
    polinomio = lagrange(x_data, y_data)
    return polinomio(x_eval)


def my_lagrange(x_data, y_data, x_eval):
    n = len(x_data)
    resultado = 0.0

    for j in range(n):
        L_j = 1.0
        for i in range(n):
            if i != j:
                L_j = L_j * (x_eval - x_data[i]) / (x_data[j] - x_data[i])
        resultado = resultado + y_data[j] * L_j

    return resultado
# endregion


# region VANDERMONDE INTERPOLATION

def user_vandermonde(x_data, y_data, x_eval: float) -> float:
    V = np.vander(x_data, increasing=True)
    coeficientes = solve(V, y_data)
    return float(np.polyval(coeficientes[::-1], x_eval))


def my_polyval(coeficientes, x_eval: float) -> float:
    resultado = 0.0
    for k in range(len(coeficientes)):
        resultado += coeficientes[k] * (x_eval ** k)
    return float(resultado)


def my_vandermonde(x_data, y_data, x_eval: float) -> float:
    n = len(x_data)
    V = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            V[i, j] = x_data[i] ** j

    coeficientes = my_gauss(V, np.array(y_data, dtype=float))
    return my_polyval(coeficientes, x_eval)
# endregion


# region DERIVATIVE

def user_derivar(t: np.ndarray, f: np.ndarray) -> np.ndarray:
    return np.gradient(f, t)


def my_derivar(t: np.ndarray, f: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)

    if t.shape != f.shape:
        raise ValueError("Los arrays 't' y 'f' deben tener exactamente el mismo tamaño.")
    if t.size < 3:
        raise ValueError("Se necesitan al menos 2 puntos para calcular la derivada.")

    df_dt = np.zeros_like(f, dtype=float)
    dt = t[1] - t[0]

    # Extremo inicial (diferencia adelantada de 2.º orden)
    df_dt[0] = (-3.0 * f[0] + 4.0 * f[1] - f[2]) / (2.0 * dt)

    # Puntos interiores (diferencia centrada de 2.º orden)
    df_dt[1:-1] = (f[2:] - f[:-2]) / (t[2:] - t[:-2])

    # Extremo final (diferencia atrasada de 2.º orden)
    df_dt[-1] = (3.0 * f[-1] - 4.0 * f[-2] + f[-3]) / (2.0 * dt)

    return df_dt
# endregion


# region TRAPEZOID

def user_trapezoid(x: np.ndarray, y: np.ndarray) -> float:
    return float(trapezoid(y, x=x))


def my_trapezoid(x: np.ndarray, y: np.ndarray) -> float:
    N = len(x)
    dx = (x[-1] - x[0]) / (N - 1)
    return float((dx / 2.0) * (y[0] + y[N - 1] + 2.0 * np.sum(y[1:-1])))
# endregion


# region SIMPSON

def user_simpson(x: np.ndarray, y: np.ndarray) -> float:
    return float(simpson(y, x=x))


def my_simpson(x: np.ndarray, y: np.ndarray) -> float:
    N = len(x) - 1
    if N % 2 != 0:
        raise ValueError("La regla de Simpson requiere de un número par de subintervalos N")
    dx = (x[-1] - x[0]) / N
    return float((dx / 3.0) * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2])))
# endregion


# region NEWTON-RAPHSON FOR ZEROS

def user_newton(f, x0: float, tol: float = 1e-10) -> float:
    return float(newton(f, x0, tol=tol))


def my_derivative(f, x):
    h = 1e-3
    return (f(x + h) - f(x - h)) / (2 * h)


def my_newton(f, x0: float, tol: float = 1e-10, max_iter: int = 100) -> float:
    n_iter = 0
    x = float(x0)
    dx = 1.0
    while abs(dx) > tol and n_iter < max_iter:
        dx = -f(x) / my_derivative(f, x)
        x = x + dx
        n_iter += 1
    return float(x)
# endregion


# region BISECTION METHOD

def user_bisect(f, a: float, b: float, tol: float = 1e-10) -> float:
    return float(bisect(f, a, b, xtol=tol))


def my_bisect(f, a: float, b: float, tol: float = 1e-10) -> float:
    if f(a) * f(b) > 0:
        raise ValueError("La funcion no cambia de signo en [a,b]")
    x1, x2 = float(a), float(b)
    while abs(x2 - x1) > tol:
        xm = 0.5 * (x1 + x2)
        if f(x1) * f(xm) <= 0:
            x2 = xm
        else:
            x1 = xm
    return float(0.5 * (x1 + x2))
# endregion