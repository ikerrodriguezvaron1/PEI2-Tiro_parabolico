import numpy as np
from data import *
from numericalmethods import *

# region PLATFORM CALIBRATION

def calibrar_acelerometro(M: np.ndarray = M_calib, V: np.ndarray = V_medido) -> np.ndarray:
    """
    Desacopla las lecturas del acelerómetro triaxial resolviendo M * a = V.
    Devuelve el vector de aceleración real inicial en m/s².
    """
    a_inicial = user_gauss(M, V)

    print(
        f"[Ap. 1] Aceleración inicial: ax = {a_inicial[0]:.2f} m/s², "
        f"ay = {a_inicial[1]:.2f} m/s², az = {a_inicial[2]:.2f} m/s² "
        f"(empuje principal en eje vertical Z)."
    )
    return a_inicial
#endregion

# region AERODYNAMIC CHARACTERIZATION

def calcular_Cd_A(q: np.ndarray = q_tunel, F_drag: np.ndarray = F_drag_tunel) -> tuple[float, float]:
    """Obtiene el parámetro aerodinámico Cd·A (pendiente) y el residuo en origen a partir del túnel de viento."""
    Cd_A, offset = my_regresion_lineal(q, F_drag)
    print(f"Cd * A = {Cd_A} m² (ordenada en origen = {offset} N)")
    return Cd_A, offset
# endregion

# region ATMOSPHERIC_INTERPOLATION

def calcular_densidad_apogeo(
    altitudes_isa=altitudes_isa, densidades_isa=densidades_isa, y_tel=y_tel
):
    h_apogeo = float(np.max(y_tel))
    rho_apogeo = float(my_lagrange(altitudes_isa, densidades_isa, h_apogeo))

    h_malla = np.linspace(np.min(altitudes_isa), np.max(altitudes_isa), 200)
    rho_curva = my_lagrange(altitudes_isa, densidades_isa, h_malla)

    print(f"Altitud de apogeo detectada: {h_apogeo:.2f} m")
    print(f"Densidad interpolada (Lagrange): {rho_apogeo:.6f} kg/m^3")
    print(
        f"A {h_apogeo:.1f} m de altitud, la densidad del aire ({rho_apogeo:.4f} kg/m^3) "
        f"es menor que a nivel del mar ({densidades_isa[0]} kg/m^3), reduciendo la resistencia aerodinámica."
    )

    return h_apogeo, rho_apogeo, h_malla, rho_curva
# endregion


# region KINEMATICS

# region KINEMATICS (APARTADO 4)

def calcular_cinematica(
    t: np.ndarray = t_tel, x: np.ndarray = x_tel, y: np.ndarray = y_tel
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calcula vx, vy y el módulo de velocidad v(t) a partir de la telemetría del radar."""
    vx = my_derivar(t, x)
    vy = my_derivar(t, y)
    v = np.sqrt(vx**2 + vy**2)

    print(f"Velocidad inicial: {v[0]:.2f} m/s | Velocidad mínima (apogeo): {np.min(v):.2f} m/s")
    return t, vx, vy, v
# endregion

# region W_DRAG

def calcular_trabajo_drag(t: np.ndarray, v: np.ndarray, rho_media: float, Cd_A: float) -> float:
    """Calcula el trabajo disipado por rozamiento aerodinámico W_drag en Julios (J)."""
    F_D = 0.5 * rho_media * Cd_A * (v ** 2)
    P_drag = F_D * v
    W_drag = my_simpson(t, P_drag)  # O user_simpson(t, P_drag)

    print(f"W_drag = {W_drag} J")
    return float(W_drag)
# endregion


# region IMPACT PREDICTION

def altura_sonda(t):
    return 400.0 - 35.0 * (t - 5.0) -150.0 * np.exp(-0.2 * (t - 5.0))

tf = my_newton(altura_sonda, x = 15.0)  #Sentido físico de x = 15.0: en t=5 s está a y(5)=250 m y bajando a ~35 m/s tarda ~7 s más (5 + 250/35 ≈ 12 s), se elige 15 s para asegurar

print ("La sonda impacta a los {tf} s de su lanzamiento")
# endregion