import numpy as np
from numericalmethods import user_trapezoid, my_trapezoid, user_simpson, my_simpson         #intregration methods
from numericalmethods import user_newton, my_newton, user_bisect, my_bisect                 #zeros methods


# region INTEGRATION VALIDATION

def f(x):
    return x**2

a, b = 0.0, 2.0
N = 100
x = np.linspace(a, b, N + 1)
y = f(x)

I1 = user_trapezoid(x, y)
I2 = my_trapezoid(x, y)
I3 = user_simpson(x, y)
I4 = my_simpson(x, y)

print(I1, " ", I2, " ", I3, " ", I4)
# endregion


# region ZEROS VALIDATION

def g(x):
    return x**2 - 4.0

Z1 = user_newton(g, x0 = 3.0)
Z2 = my_newton(g, x0 = 3.0)
Z3 = user_bisect (g, a = 0.0, b = 3.0)
Z4 = my_bisect (g, a = 0.0, b = 3.0)

print(Z1, " ", Z2, " ", Z3, " ", Z4)
# endregion