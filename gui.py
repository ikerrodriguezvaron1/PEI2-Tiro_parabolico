import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider

from data import (
    q_tunel, F_drag_tunel,
    altitudes_isa, densidades_isa,
    t_tel,
)
from numericalmethods import my_newton
from physics import ejecutar_mision_icaro


def lanzar_dashboard() -> None:
    """
    Ejecuta la interfaz gráfica interactiva de ventana única para visualizar
    y analizar los 6 apartados de la Misión ÍCARO.
    """
    # 1. Ejecuta todos los cálculos físicos (con métodos my_*) desde physics.py
    datos = ejecutar_mision_icaro()

    # 2. Configuración de la ventana única y márgenes para los widgets
    fig, ax = plt.subplots(figsize=(11, 6.5))
    plt.subplots_adjust(left=0.28, bottom=0.22, right=0.95, top=0.90)

    # Panel lateral izquierdo: Selector de apartados (RadioButtons)
    ax_radio = plt.axes([0.03, 0.45, 0.20, 0.40], facecolor="#f4f6f8")
    opciones = (
        "1. Calibración",
        "2. Aerodinámica",
        "3. Atmósfera ISA",
        "4. Cinemática",
        "5. Energía Disipada",
        "6. Impacto (Slider)",
    )
    radio = RadioButtons(ax_radio, opciones, active=0)

    # Panel inferior: Deslizador dinámico (Slider) exclusivo del Apartado 6
    ax_slider = plt.axes([0.30, 0.08, 0.60, 0.04], facecolor="#e8ecef")
    slider_vterm = Slider(
        ax=ax_slider,
        label="Vel. caída (m/s) ",
        valmin=20.0,
        valmax=50.0,
        valinit=35.0,
        valstep=0.5,
    )
    ax_slider.set_visible(False)

    estilo_caja = dict(boxstyle="round,pad=0.5", facecolor="#fffdf0", edgecolor="#cccccc", alpha=0.95)

    def dibujar_apartado(seleccion: str) -> None:
        ax.clear()
        ax.grid(True, linestyle="--", alpha=0.6)
        ax_slider.set_visible(seleccion.startswith("6."))

        if seleccion.startswith("1."):
            a = datos["a_inicial"]
            barras = ax.bar(["Eje X", "Eje Y", "Eje Z"], a, color=["#001f41", "#0600b7", "#4079ff"], width=0.5)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_title("Apartado 1: Calibración del Acelerómetro Triaxial")
            ax.set_ylabel("Aceleración real ($m/s^2$)")
            ax.bar_label(barras, fmt="%.2f", padding=3)

            texto = (
                f"Resultado: ax = {a[0]:.2f} m/s², ay = {a[1]:.2f} m/s², az = {a[2]:.2f} m/s²\n"
                f"Interpretación: El empuje inicial domina en el eje vertical Z (~96.5 m/s²),\n"
                f"eliminando el acoplamiento cruzado entre los sensores triaxiales."
            )
            ax.text(0.03, 0.95, texto, transform=ax.transAxes, va="top", fontsize=9.5, bbox=estilo_caja)

        elif seleccion.startswith("2."):
            cda = datos["Cd_A"]
            offset = datos["offset_drag"]
            q_linea = np.linspace(q_tunel[0], q_tunel[-1], 100)

            ax.scatter(q_tunel, F_drag_tunel, color="#d95f02", zorder=5, label="Ensayos túnel de viento")
            ax.plot(
                q_linea,
                cda * q_linea + offset,
                color="#2b5c8f",
                linewidth=2,
                label=f"Ajuste: $F_D = {cda:.5f}q {offset:+.2f}$",
            )
            ax.set_title("Apartado 2: Caracterización Aerodinámica ($C_D A$)")
            ax.set_xlabel("Presión dinámica $q$ ($Pa$)")
            ax.set_ylabel("Fuerza de resistencia $F_D$ ($N$)")
            ax.legend(loc="lower right")

            texto = (
                f"Parámetro aerodinámico: Cd·A = {cda:.5f} m² (ordenada = {offset:.4f} N)\n"
                f"Interpretación: Pendiente lineal constante en régimen subsónico;\n"
                f"confirma un área de arrastre efectiva acorde a una sonda atmosférica."
            )
            ax.text(0.03, 0.95, texto, transform=ax.transAxes, va="top", fontsize=9.5, bbox=estilo_caja)

        elif seleccion.startswith("3."):
            h_apogeo = datos["h_apogeo"]
            rho_apogeo = datos["rho_apogeo"]

            ax.plot(altitudes_isa, densidades_isa, "o-", color="#2b5c8f", label="Tabla Atmósfera Estándar (ISA)")
            ax.scatter([h_apogeo], [rho_apogeo], color="#d95f02", s=80, zorder=6, label=f"Apogeo ({h_apogeo:.0f} m)")
            ax.set_title("Apartado 3: Interpolación de Densidad Atmosférica (ISA)")
            ax.set_xlabel("Altitud $h$ ($m$)")
            ax.set_ylabel("Densidad del aire $\\rho$ ($kg/m^3$)")
            ax.legend(loc="upper right")

            texto = (
                f"Densidad interpolada en h = {h_apogeo:.0f} m: ρ = {rho_apogeo:.6f} kg/m³\n"
                f"Interpretación: Ligeramente inferior al nivel del mar (1.225 kg/m³),\n"
                f"coherente con el descenso barométrico en los primeros 400 m."
            )
            ax.text(0.03, 0.25, texto, transform=ax.transAxes, va="top", fontsize=9.5, bbox=estilo_caja)

        elif seleccion.startswith("4."):
            vx, vy, v = datos["vx"], datos["vy"], datos["v"]

            ax.plot(t_tel, vx, "--", label="$v_x(t)$ Horizontal ($m/s$)")
            ax.plot(t_tel, vy, "--", label="$v_y(t)$ Vertical ($m/s$)")
            ax.plot(t_tel, v, linewidth=2.2, color="#111111", label="$|v(t)|$ Módulo ($m/s$)")
            ax.set_title("Apartado 4: Perfiles de Velocidad por Diferencias Finitas")
            ax.set_xlabel("Tiempo $t$ ($s$)")
            ax.set_ylabel("Velocidad ($m/s$)")
            ax.legend(loc="upper right")

            texto = (
                f"Velocidad inicial: {v[0]:.2f} m/s | Mínima (t=5.0 s): {np.min(v):.2f} m/s\n"
                f"Interpretación: vy se anula en el apogeo (t=4.5 s) y se invierte al caer,\n"
                f"mientras vx decae continuamente por efecto del arrastre aerodinámico."
            )
            ax.text(0.03, 0.28, texto, transform=ax.transAxes, va="top", fontsize=9.5, bbox=estilo_caja)

        elif seleccion.startswith("5."):
            p_drag = datos["P_drag"]
            w_drag = datos["W_drag"]

            ax.plot(t_tel, p_drag / 1000.0, color="#d95f02", linewidth=2, label="Potencia disipada $P_{drag}(t)$")
            ax.fill_between(t_tel, p_drag / 1000.0, color="#d95f02", alpha=0.25, label="Trabajo total $W_{drag}$")
            ax.set_title("Apartado 5: Energía Disipada por la Atmósfera (Simpson)")
            ax.set_xlabel("Tiempo $t$ ($s$)")
            ax.set_ylabel("Potencia aerodinámica ($kW$)")
            ax.legend(loc="upper right")

            texto = (
                f"Energía total disipada (t = 0 a 8 s): W_drag = {w_drag:.2f} J ({w_drag/1000:.2f} kJ)\n"
                f"Interpretación: Al depender de v³, la mayor disipación ocurre en los\n"
                f"primeros segundos tras el lanzamiento cuando la velocidad es máxima."
            )
            ax.text(0.28, 0.65, texto, transform=ax.transAxes, va="top", fontsize=9.5, bbox=estilo_caja)

        elif seleccion.startswith("6."):
            v_term = slider_vterm.val

            def altura_dinamica(t_val: float) -> float:
                return 400.0 - v_term * (t_val - 5.0) - 150.0 * np.exp(-0.2 * (t_val - 5.0))

            t0_semilla = 5.0 + 250.0 / v_term
            t_imp = my_newton(altura_dinamica, x0=t0_semilla)
            t_curva = np.linspace(5.0, t_imp + 1.0, 300)

            ax.plot(t_curva, altura_dinamica(t_curva), color="#2b5c8f", linewidth=2, label="Trayectoria final $y(t)$")
            ax.axhline(0.0, color="black", linewidth=1, linestyle="-.")
            ax.scatter([t_imp], [0.0], color="#d95f02", s=80, zorder=6, label=f"Impacto: $t = {t_imp:.3f}$ s")
            ax.set_ylim(-50, 280)
            ax.set_title("Apartado 6: Predicción de Impacto (Newton-Raphson Interactivo)")
            ax.set_xlabel("Tiempo desde el lanzamiento $t$ ($s$)")
            ax.set_ylabel("Altitud $y(t)$ ($m$)")
            ax.legend(loc="upper right")

            texto = (
                f"Instante de impacto: t_impacto = {t_imp:.4f} s (Semilla t0 = {t0_semilla:.2f} s)\n"
                f"Interpretación: Con v_caída = {v_term:.1f} m/s desde y(5)=250 m, el freno\n"
                f"aerodinámico estabiliza el descenso hasta tocar tierra en {t_imp:.2f} s."
            )
            ax.text(0.03, 0.30, texto, transform=ax.transAxes, va="top", fontsize=9.5, bbox=estilo_caja)

        fig.canvas.draw_idle()

    radio.on_clicked(dibujar_apartado)
    slider_vterm.on_changed(lambda val: dibujar_apartado("6. Impacto (Slider)"))

    dibujar_apartado("1. Calibración")
    plt.show()