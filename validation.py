import numpy as np
from data import *
from numericalmethods import *
from physics import ejecutar_mision_icaro, altura_sonda


def validar_mision_icaro() -> None:
    """
    Compara los resultados obtenidos con las funciones propias (my_*) en physics.py
    frente a las funciones predefinidas de librería (user_*) en los 6 apartados.
    """
    print("=" * 72)
    print("  VALIDACIÓN CRUZADA: DEVELOPER (my_*) vs. USER (SciPy / NumPy)")
    print("=" * 72)

    # 1. Obtenemos todos los resultados calculados con funciones my_* desde physics.py
    print("\n--- Ejecutando physics.py (Modo Developer: my_*) ---")
    res_dev = ejecutar_mision_icaro()

    print("\n--- Ejecutando cálculos equivalentes (Modo User: user_*) ---")

    # APARTADO 1: Calibración del acelerómetro (M * a = V)
    a_user_gauss = user_gauss(M_calib, V_medido)
    a_user_lu = user_lu(M_calib, V_medido)
    a_my_lu = my_lu(M_calib, V_medido)
    a_user_gs = user_gauss_seidel(M_calib, V_medido)
    a_my_gs = my_gauss_seidel(M_calib, V_medido)
    a_user_jac = user_jacobi(M_calib, V_medido)
    a_my_jac = my_jacobi(M_calib, V_medido)

    ok_ap1 = (
        np.allclose(res_dev["a_inicial"], a_user_gauss)
        and np.allclose(a_my_lu, a_user_lu)
        and np.allclose(a_my_gs, a_user_gs)
        and np.allclose(a_my_jac, a_user_jac)
    )
    print(f"[Ap. 1] Gauss my vs user: {np.max(np.abs(res_dev['a_inicial'] - a_user_gauss)):.2e} | OK: {ok_ap1}")

    # APARTADO 2: Caracterización aerodinámica (Regresión lineal)
    Cd_A_user, offset_user = user_regresion_lineal(q_tunel, F_drag_tunel)
    ok_ap2 = np.isclose(res_dev["Cd_A"], Cd_A_user) and np.isclose(res_dev["offset_drag"], offset_user)
    print(f"[Ap. 2] Regresión Cd·A my vs user: {abs(res_dev['Cd_A'] - Cd_A_user):.2e} | OK: {ok_ap2}")

    # APARTADO 3: Interpolación atmosférica ISA en apogeo (Lagrange y Vandermonde)
    h_max = res_dev["h_apogeo"]
    rho_user_lag = float(user_lagrange(altitudes_isa, densidades_isa, h_max))
    rho_user_van = user_vandermonde(altitudes_isa, densidades_isa, h_max)
    rho_my_van = my_vandermonde(altitudes_isa, densidades_isa, h_max)

    ok_ap3 = np.isclose(res_dev["rho_apogeo"], rho_user_lag) and np.isclose(rho_my_van, rho_user_van)
    print(f"[Ap. 3] Lagrange rho my vs user: {abs(res_dev['rho_apogeo'] - rho_user_lag):.2e} | OK: {ok_ap3}")

    # APARTADO 4: Cinemática por telemetría radar (Derivación numérica)
    vx_user = user_derivar(t_tel, x_tel)
    vy_user = user_derivar(t_tel, y_tel)
    v_user = np.sqrt(vx_user**2 + vy_user**2)

    ok_ap4 = np.allclose(res_dev["v"], v_user)
    print(f"[Ap. 4] Velocidad v(t) my vs user: {np.max(np.abs(res_dev['v'] - v_user)):.2e} | OK: {ok_ap4}")

    # APARTADO 5: Energía disipada por rozamiento (Simpson y Trapecio)
    P_drag_user = 0.5 * rho_user_lag * Cd_A_user * (v_user ** 3)
    W_user_simp = user_simpson(t_tel, P_drag_user)
    W_user_trap = user_trapezoid(t_tel, P_drag_user)
    W_my_trap = my_trapezoid(t_tel, res_dev["P_drag"])

    ok_ap5 = np.isclose(res_dev["W_drag"], W_user_simp) and np.isclose(W_my_trap, W_user_trap)
    print(f"[Ap. 5] Simpson W_drag my vs user: {abs(res_dev['W_drag'] - W_user_simp):.2e} | OK: {ok_ap5}")

    # APARTADO 6: Predicción de impacto (Newton-Raphson y Bisección)
    tf_user_newton = user_newton(altura_sonda, x0=t0_impacto)
    a_bis, b_bis = intervalo_biseccion
    tf_user_bisect = user_bisect(altura_sonda, a=a_bis, b=b_bis)
    tf_my_bisect = my_bisect(altura_sonda, a=a_bis, b=b_bis)

    ok_ap6 = np.isclose(res_dev["tf_impacto"], tf_user_newton) and np.isclose(tf_my_bisect, tf_user_bisect)
    print(f"[Ap. 6] Newton tf my vs user: {abs(res_dev['tf_impacto'] - tf_user_newton):.2e} | OK: {ok_ap6}")

    # RESUMEN FINAL
    print("\n" + "=" * 72)
    if all([ok_ap1, ok_ap2, ok_ap3, ok_ap4, ok_ap5, ok_ap6]):
        print("  VALIDACIÓN SUPERADA: Todos los métodos my_* coinciden con user_*.")
    else:
        print("  AVISO: Algún método presenta discrepancias. Revisar salida superior.")
    print("=" * 72)


if __name__ == "__main__":
    validar_mision_icaro()