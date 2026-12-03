import numpy as np
from data import rho_media, Cd_A, v, t
from numericalmethods import user_trapezoid, my_trapezoid, user_simpson, my_simpson         #intregration methods
from numericalmethods import user_newton, my_newton, user_bisect, my_bisect                 #zeros methods

# region W_DRAG

F_D = 0.5 * rho_media * Cd_A * (v**2)
P_drag = F_D * v
W_drag = my_simpson(t,P_drag)

print("W_drag = {W_drag} J")
# endregion


# region IMPACT PREDICTION

def altura_sonda(t):
    return 400.0 - 35.0 * (t - 5.0) -150.0 * np.exp(-0.2 * (t - 5.0))

tf = my_newton(altura_sonda, x = 15.0)  #Sentido físico de x = 15.0: en t=5 s está a y(5)=250 m y bajando a ~35 m/s tarda ~7 s más (5 + 250/35 ≈ 12 s), se elige 15 s para asegurar

print ("La sonda impacta a los {tf} s de su lanzamiento")
# endregion