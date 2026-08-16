# ==============================================================================
# 00_ESTILO_GRAFICOS_Q1.py
# Corre esto PRIMERO, antes que cualquier otro script que genere figuras
# (03, 05, 06). Configura matplotlib con tipografia tipo Times New Roman
# (via Liberation Serif, metricamente identica) y un formato editorial
# tipo revista Q1: ejes finos, ticks hacia adentro, sin cuadro de leyenda,
# alta resolucion.
#
# NOTA: Python/matplotlib no incluye Times New Roman (es una fuente
# propietaria de Microsoft). Liberation Serif es la alternativa libre
# estandar, diseñada para tener el mismo ancho de caracter y espaciado
# -- en la practica es visualmente indistinguible en figuras normales.
# ==============================================================================

# En Colab, instala la fuente sobre Ubuntu (mismo comando funciona ahi)
!apt-get install -y fonts-liberation -qq

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

# Registrar la fuente manualmente (a veces necesario tras instalar via apt
# en el mismo proceso de Colab sin reiniciar el kernel)
RUTA_FUENTE = "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"
try:
    fm.fontManager.addfont(RUTA_FUENTE)
except Exception as e:
    print("Aviso: no se pudo registrar la fuente manualmente:", e)

plt.rcParams.update({
    # --- Tipografia ---
    "font.family": "Liberation Serif",   # equivalente metrico a Times New Roman
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,

    # --- Formato editorial tipo Q1 ---
    "axes.linewidth": 0.8,
    "axes.edgecolor": "black",
    "axes.grid": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.frameon": False,
    "legend.loc": "best",
    "figure.dpi": 150,
    "savefig.dpi": 300,          # alta resolucion para impresion/journal
    "savefig.bbox": "tight",
    "axes.spines.top": False,     # quita el borde superior (estilo limpio)
    "axes.spines.right": False,   # quita el borde derecho
})

print("Estilo Q1 aplicado. Fuente activa:", plt.rcParams["font.family"])
print("Este rcParams queda activo para el resto de la sesion de Colab --")
print("no hace falta repetirlo en los otros scripts, siempre que no")
print("reinicies el entorno de ejecucion entre uno y otro.")

# --------------------------------------------------------------------
# Prueba visual rapida (opcional, borra este bloque si no lo necesitas)
# --------------------------------------------------------------------
import numpy as np
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(np.linspace(0, 10, 50), np.sin(np.linspace(0, 10, 50)))
ax.set_xlabel("Eje X de prueba")
ax.set_ylabel("Eje Y de prueba")
ax.set_title("Verificacion de estilo")
plt.tight_layout()
plt.savefig("00_test_estilo.png")
plt.show()
