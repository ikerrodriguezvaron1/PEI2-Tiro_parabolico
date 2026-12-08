import numpy as np
from data import *
from numericalmethods import *


# region PLATFORM CALIBRATION (APARTADO 1)

def calibrar_acelerometro(M: np.ndarray = M_calib, V: np.ndarray = V_medido) -> np.ndarray:
    """
    Desacopla las lecturas del acelerómetro triaxial resolviendo M * a = V.
    Devuelve el vector de aceleración real inicial en m/s².
    """
    a_inicial = my_gauss(M, V)

    print(
        f"[Ap. 1] Aceleración inicial: ax = {a_inicial[0]:.2f} m/s², "
        f"ay = {a_inicial[1]:.2f} m/s², az = {a_inicial[2]:.2f} m/s² "
        f"(empuje principal en eje vertical Z)."
    )
    return a_inicial
# endregion


# region AERODYNAMIC CHARACTERIZATION (APARTADO 2)

def calcular_Cd_A(q: np.ndarray = q_tunel, F_drag: np.ndarray = F_drag_tunel) -> tuple[float, float]:
    """Obtiene el parámetro aerodinámico Cd·A (pendiente) y el residuo en origen a partir del túnel de viento."""
    Cd_A, offset = my_regresion_lineal(q, F_drag)
    print(f"[Ap. 2] Cd * A = {Cd_A:.5f} m² (ordenada en origen = {offset:.4f} N)")
    return Cd_A, offset
# endregion


# region ATMOSPHERIC INTERPOLATION (APARTADO 3)

def calcular_densidad_apogeo(
    altitudes_isa: np.ndarray = altitudes_isa,
    densidades_isa: np.ndarray = densidades_isa,
    y_tel: np.ndarray = y_tel,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Interpola la densidad atmosférica en el apogeo y genera la curva suave ISA mediante Lagrange."""
    h_max = float(np.max(y_tel))
    rho_apogeo = float(my_lagrange(altitudes_isa, densidades_isa, h_max))

    h_malla = np.linspace(np.min(altitudes_isa), np.max(altitudes_isa), 200)
    rho_curva = my_lagrange(altitudes_isa, densidades_isa, h_malla)

    print(f"[Ap. 3] Altitud de apogeo: {h_max:.2f} m | Densidad interpolada: {rho_apogeo:.6f} kg/m³")
    return h_max, rho_apogeo, h_malla, rho_curva
# endregion


# region KINEMATICS (APARTADO 4)

def calcular_cinematica(
    t: np.ndarray = t_tel, x: np.ndarray = x_tel, y: np.ndarray = y_tel
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calcula vx, vy y el módulo de velocidad v(t) a partir de la telemetría del radar."""
    vx = my_derivar(t, x)
    vy = my_derivar(t, y)
    v = np.sqrt(vx**2 + vy**2)

    print(f"[Ap. 4] Velocidad inicial: {v[0]:.2f} m/s | Velocidad mínima (apogeo): {np.min(v):.2f} m/s")
    return t, vx, vy, v
# endregion


# region W_DRAG (APARTADO 5)

def calcular_trabajo_drag(t: np.ndarray, v: np.ndarray, rho_media: float, Cd_A: float) -> tuple[np.ndarray, float]:
    """Calcula la potencia resistente P_drag(t) y el trabajo disipado W_drag en Julios (J)."""
    F_D = 0.5 * rho_media * Cd_A * (v ** 2)
    P_drag = F_D * v
    W_drag = my_simpson(t, P_drag)

    print(f"[Ap. 5] W_drag = {W_drag:.2f} J ({W_drag / 1000.0:.2f} kJ)")
    return P_drag, float(W_drag)
# endregion


# region IMPACT PREDICTION (APARTADO 6)

def altura_sonda(t: float, v_term: float = v_caida) -> float:
    """Modelo analítico de altitud y(t) en la fase final de descenso (t > 5 s)."""
    return y0_caida - v_term * (t - t_transicion) - amp_freno * np.exp(-k_freno * (t - t_transicion))


def predecir_impacto(t0: float = t0_impacto, v_term: float = v_caida) -> float:
    """Calcula el instante de impacto tf (y(tf) = 0) mediante Newton-Raphson."""
    # Semilla física: en t=5 s está a y(5)=250 m y bajando a ~35 m/s tarda ~7 s más (5 + 250/35 ≈ 12 s)
    tf = my_newton(lambda t: altura_sonda(t, v_term=v_term), x0=t0)

    print(f"[Ap. 6] La sonda impacta a los {tf:.4f} s de su lanzamiento")
    return tf
# endregion


# region ORQUESTACIÓN COMPLETA (PARA CONECTAR CON EL DASHBOARD)

def ejecutar_mision_icaro() -> dict:
    """Ejecuta en cadena los 6 apartados físicos y devuelve todos los resultados."""
    a_inicial = calibrar_acelerometro()
    Cd_A, offset_drag = calcular_Cd_A()
    h_max, rho_apogeo, h_malla, rho_curva = calcular_densidad_apogeo()
    t, vx, vy, v = calcular_cinematica()
    P_drag, W_drag = calcular_trabajo_drag(t, v, rho_apogeo, Cd_A)
    tf_impacto = predecir_impacto()

    return {
        "a_inicial": a_inicial,
        "q_tunel": q_tunel,
        "F_drag_tunel": F_drag_tunel,
        "Cd_A": Cd_A,
        "offset_drag": offset_drag,
        "altitudes_isa": altitudes_isa,
        "densidades_isa": densidades_isa,
        "h_apogeo": h_max,
        "rho_apogeo": rho_apogeo,
        "h_malla": h_malla,
        "rho_curva": rho_curva,
        "t_tel": t,
        "vx": vx,
        "vy": vy,
        "v": v,
        "P_drag": P_drag,
        "W_drag": W_drag,
        "tf_impacto": tf_impacto,
        "altura_func": altura_sonda,
        "newton_func": my_newton,
    }


if __name__ == "__main__":
    ejecutar_mision_icaro()
# endregion