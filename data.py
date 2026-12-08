import numpy as np


# region APARTADO 1: CALIBRACIÓN DE LA PLATAFORMA DE LANZAMIENTO

# Matriz de acoplamiento cruzado del acelerómetro triaxial (adimensional)
M_calib = np.array([
    [ 1.05, 0.02, -0.01],
    [ 0.01, 0.98,  0.03],
    [-0.02, 0.01,  1.02]
], dtype=float)

# Vector de aceleraciones/lecturas medidas en los ejes (X, Y, Z) [m/s²]
V_medido = np.array([15.2, 4.5, 98.1], dtype=float)
# endregion


# region APARTADO 2: CARACTERIZACIÓN AERODINÁMICA (TÚNEL DE VIENTO)

# Presión dinámica medida en el túnel de viento [Pa]
q_tunel = np.array([500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0], dtype=float)

# Fuerza de resistencia aerodinámica registrada [N]
F_drag_tunel = np.array([12.1, 25.3, 37.8, 51.0, 62.5, 76.2], dtype=float)
# endregion


# region APARTADO 3: ATMÓSFERA ESTÁNDAR INTERNACIONAL (ISA)

# Tabla de altitudes de referencia [m]
altitudes_isa = np.array([0.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0], dtype=float)

# Densidad del aire correspondiente a cada altitud [kg/m³]
densidades_isa = np.array([1.225, 1.167, 1.112, 1.058, 1.007, 0.957], dtype=float)

# Altitud de apogeo de referencia para evaluar densidad [m]
h_apogeo = 405.0
# endregion


# region APARTADO 4: CINEMÁTICA POR TELEMETRÍA RADAR

# Vector de instantes de muestreo del radar (17 muestras, paso dt = 0.5 s) [s]
t_tel = np.linspace(0.0, 8.0, 17)

# Coordenada horizontal medida por el radar [m]
x_tel = np.array([
    0.0, 48.0, 93.0, 137.0, 178.0, 218.0, 256.0, 292.0, 326.0,
    359.0, 390.0, 419.0, 448.0, 474.0, 500.0, 524.0, 547.0
], dtype=float)

# Coordenada vertical (altitud) medida por el radar [m]
y_tel = np.array([
    0.0, 85.0, 160.0, 225.0, 280.0, 325.0, 360.0, 385.0, 400.0,
    405.0, 400.0, 385.0, 360.0, 325.0, 280.0, 225.0, 160.0
], dtype=float)
# endregion


# region APARTADO 5: ENERGÍA DISIPADA POR ROZAMIENTO (ENTRADAS PENDIENTES DE AP. 2-4)

# Todos los datos para este apartado se extraen mediante cálculos dentro de physics.py
# endregion

# region APARTADO 6: PREDICCIÓN DE IMPACTO (MODELO ANALÍTICO PARA t > 5 s)

# Parámetros de la ecuación de descenso: y(t) = y0_caida - v_caida*(t - t_transicion) - amp_freno*exp(-k_freno*(t - t_transicion))
t_transicion = 5.0   # Instante de inicio de la fase final de caída [s]
y0_caida = 400.0     # Cota base del modelo de descenso [m]
v_caida = 35.0       # Velocidad límite estacionaria de descenso [m/s]
amp_freno = 150.0    # Amplitud del término transitorio de frenado [m]
k_freno = 0.2        # Coeficiente de amortiguamiento aerodinámico [s⁻¹]

# Semilla inicial justificada físicamente: en t = 5 s está a y(5) = 250 m;
# bajando a ~35 m/s tarda ~7 s adicionales en tocar suelo (5 + 250/35 ≈ 12 s)
t0_impacto = 12.0    # Semilla inicial para Newton-Raphson [s]
intervalo_biseccion = (5.0, 25.0)  # Intervalo [a, b] donde y(a) > 0 e y(b) < 0 [s]
# endregion