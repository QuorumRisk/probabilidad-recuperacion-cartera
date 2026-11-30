"""Recuperación de cuentas en mora con datos públicos de UCI.

Uso: python run_recuperacion_uci.py
Resultados en reports/uci/.
"""

from __future__ import annotations

from pathlib import Path

from src.uci.carga import descargar_uci
from src.uci.recuperacion import ejecutar

RAIZ = Path(__file__).resolve().parent

if __name__ == "__main__":
    resultado = ejecutar(descargar_uci(RAIZ / "data"), RAIZ / "reports" / "uci")
    final = resultado["modelos"]["final"]
    print(
        f"AUC {final['roc_auc']:.3f} · KS {final['ks']:.3f} · "
        f"decil 1 {100 * final['tasa_decil_1']:.1f} % · deciles ordenados: {final['deciles_ordenados']}"
    )
