# ==============================================================================
# 03_SELECCION_DE_VARIABLES.py
# Diagnostico de las variables predictoras: correlacion (Pearson y
# Spearman), VIF, poder discriminativo individual (AUC univariado) y
# boxplots por clase. No elimina variables (ya se decidio el set final
# en el script 02) -- este script es para DOCUMENTAR el diagnostico
# en el paper (T2, T3, F3, F4).
#
# Requiere: dataset_preprocesado.csv (salida del script 02)
# ==============================================================================

!pip install -q statsmodels matplotlib scikit-learn

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

FEATURES = ["curvatura_perfil", "curvatura_planta", "distancia_agua",
            "elevacion", "pendiente", "tpi", "radiacion_potencial"]

dataset = pd.read_csv("dataset_preprocesado.csv")
X = dataset[FEATURES]
y = dataset["y"]

# --------------------------------------------------------------------
# T2: Correlacion (Pearson y Spearman)
# --------------------------------------------------------------------
corr_pearson = X.corr(method="pearson").round(2)
corr_spearman = X.corr(method="spearman").round(2)
print("=== Correlacion de Pearson ===")
print(corr_pearson)
print("\n=== Correlacion de Spearman ===")
print(corr_spearman)
corr_pearson.to_csv("T2_correlacion_pearson.csv")
corr_spearman.to_csv("T2_correlacion_spearman.csv")

# --------------------------------------------------------------------
# T3: VIF (Variance Inflation Factor)
# --------------------------------------------------------------------
vif_data = pd.DataFrame({
    "variable": FEATURES,
    "VIF": [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
})
print("\n=== VIF (umbral de referencia: VIF < 5) ===")
print(vif_data.round(2))
vif_data.to_csv("T3_vif.csv", index=False)

# --------------------------------------------------------------------
# F4: AUC univariado -- cuanto discrimina cada variable por si sola
# --------------------------------------------------------------------
auc_univariado = {}
for feat in FEATURES:
    auc_univariado[feat] = max(roc_auc_score(y, X[feat]), roc_auc_score(y, -X[feat]))
auc_df = pd.Series(auc_univariado).sort_values(ascending=True)
print("\n=== AUC univariado por variable ===")
print(auc_df.round(3))

fig, ax = plt.subplots(figsize=(8, 5))
auc_df.plot.barh(ax=ax, color="#4c72b0")
ax.set_xlabel("ROC-AUC (variable sola)")
ax.set_title("Poder discriminativo individual de cada variable")
ax.axvline(0.5, color="gray", linestyle="--", label="azar")
ax.legend()
plt.tight_layout()
plt.savefig("F4_auc_univariado.png", dpi=150, bbox_inches="tight")
plt.show()
auc_df.to_csv("F4_auc_univariado.csv")

# --------------------------------------------------------------------
# F3: Boxplots por variable y clase
# --------------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
for i, feat in enumerate(FEATURES):
    ax = axes[i // 4, i % 4]
    dataset.boxplot(column=feat, by="y", ax=ax)
    ax.set_title(feat)
    ax.set_xlabel("y (0=seco, 1=laguna)")
axes[-1, -1].axis("off")
plt.suptitle("")
plt.tight_layout()
plt.savefig("F3_boxplots_variables.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nGuardado: T2_correlacion_*.csv, T3_vif.csv, F3_boxplots_variables.png, F4_auc_univariado.png/csv")
