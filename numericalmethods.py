import numpy as np
from scipy.integrate import trapezoid, simpson
from scipy.optimize import newton, bisect


# region TRAPECIO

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
    return (f(x+h) - f(x-h)) / (2*h)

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
    return float(bisect(f, a, b, xtol = tol))

def my_bisect(f, a: float, b: float, tol: float = 1e-10) -> float:
    if f(a) * f(b) > 0:
        raise ValueError ("La funcion no cambia de signo en [a,b]")
    x1, x2 = float(a), float(b)
    while abs(x2 - x1) > tol:
        xm = 0.5 * (x1 + x2)
        if f(x1) * f(xm) <= 0:
            x2 = xm
        else:
            x1 = xm
    return float(0.5 * (x1 + x2))
# endregion