"""Gráfico de resíduos × valores previstos dos três problemas (graphics/residuos.png)."""
import matplotlib.pyplot as plt

from main import PROBLEMAS
from mmq import carregar_dados, montar_X, resolver_mmq

fig, axs = plt.subplots(1, 3, figsize=(13, 4))
for ax, p in zip(axs, PROBLEMAS):
    dados = carregar_dados(p["arquivo"], p["n_linhas"], p["n_colunas"])
    *explicativas, y = dados.T
    X = montar_X(*explicativas)
    coef, _, _ = resolver_mmq(X, y)
    previsto = X @ coef
    residuo = y - previsto
    ax.scatter(previsto, residuo, color="blue")
    ax.axhline(0, color="red", linestyle="--")
    ax.set_xlabel(f"Previsto ({p['unidade']})")
    ax.set_ylabel(f"Resíduo ({p['unidade']})")
    ax.set_title(p["titulo"])
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("graphics/residuos.png", dpi=300, bbox_inches="tight")
