"""Recuperación de cuentas en mora con datos públicos reales (UCI #350).

Universo: las 6.818 cuentas con atraso positivo en septiembre de 2005
(`PAY_0 > 0`). Evento: la cuenta no incumple el mes siguiente, es decir, se
recupera. Partición 75/25 estratificada con semilla 42; hiperparámetros,
bolsa de modelos y peso de la mezcla se eligen solo con predicciones
out-of-fold de desarrollo. La prueba no participa en ninguna decisión.
"""

from __future__ import annotations

import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import roc_curve

from src.uci.carga import SOURCE_DOI, SOURCE_ZIP_SHA256, STATUS_COLS, TARGET
from src.uci.indicadores import construir_variables


def ks_statistic(y: np.ndarray, prob: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, prob)
    return float(np.max(tpr - fpr))

SEMILLA = 42
PARADA = {"early_stopping": True, "validation_fraction": 0.15, "n_iter_no_change": 40}
REJILLA = [
    {"learning_rate": tasa, "max_iter": iteraciones, "max_leaf_nodes": hojas,
     "min_samples_leaf": minimo, "l2_regularization": l2}
    for tasa, iteraciones in ((0.03, 600), (0.05, 400))
    for hojas in (7, 15)
    for minimo in (40, 100)
    for l2 in (1.0, 10.0)
]
DEPENDENCIAS = ("numpy", "pandas", "scikit-learn", "matplotlib")


def construir_matriz(df: pd.DataFrame) -> pd.DataFrame:
    """Indicadores del caso principal más estados mensuales y razones sobre cupo."""
    x = construir_variables(df)
    limite = df["LIMIT_BAL"].to_numpy(dtype=float)
    for columna in STATUS_COLS:
        x[f"estado_{columna.lower()}"] = df[columna].to_numpy(dtype=float)
    for mes in range(1, 7):
        x[f"saldo_sobre_cupo_m{mes}"] = df[f"BILL_AMT{mes}"].to_numpy(dtype=float) / limite
        x[f"pago_sobre_cupo_m{mes}"] = df[f"PAY_AMT{mes}"].to_numpy(dtype=float) / limite
    for mes in range(1, 6):
        saldo_previo = df[f"BILL_AMT{mes + 1}"].to_numpy(dtype=float)
        pago = df[f"PAY_AMT{mes}"].to_numpy(dtype=float)
        x[f"pago_sobre_saldo_previo_m{mes}"] = np.where(
            saldo_previo > 0, pago / np.maximum(saldo_previo, 1.0), np.nan
        )
    x["log_cupo"] = np.log1p(limite)
    return x


def tabla_deciles(y: np.ndarray, prob: np.ndarray, grupos: int = 10) -> pd.DataFrame:
    """Deciles de mayor a menor probabilidad, con tasa, lift y captura acumulada."""
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob, dtype=float)
    if len(y) != len(prob) or len(y) < grupos or y.sum() == 0:
        raise ValueError("Se necesitan probabilidades alineadas y al menos un evento")
    orden = np.argsort(-prob, kind="stable")
    base, total, acumulado, filas = y.mean(), y.sum(), 0, []
    for decil, indices in enumerate(np.array_split(orden, grupos), start=1):
        eventos = int(y[indices].sum())
        acumulado += eventos
        tasa = eventos / len(indices)
        filas.append({
            "decil": decil, "cuentas": len(indices), "incumplimientos": eventos,
            "tasa": tasa, "lift": tasa / base, "captura_acumulada": acumulado / total,
            "prob_media": float(prob[indices].mean()),
        })
    return pd.DataFrame(filas)


def es_monotona(tabla: pd.DataFrame) -> bool:
    tasas = tabla["tasa"].to_numpy()
    return bool(np.all(tasas[:-1] >= tasas[1:]))


def tasa_top(y: np.ndarray, prob: np.ndarray, fraccion: float) -> float:
    n = int(np.ceil(len(y) * fraccion))
    return float(np.asarray(y)[np.argsort(-np.asarray(prob), kind="stable")[:n]].mean())


def captura(y: np.ndarray, prob: np.ndarray, fraccion: float) -> float:
    y = np.asarray(y)
    n = int(np.ceil(len(y) * fraccion))
    return float(y[np.argsort(-np.asarray(prob, dtype=float), kind="stable")[:n]].sum() / y.sum())


def resumen(y: np.ndarray, prob: np.ndarray) -> dict:
    deciles = tabla_deciles(y, prob)
    auc = roc_auc_score(y, prob)
    return {
        "roc_auc": auc, "gini": 2 * auc - 1, "ks": ks_statistic(y, prob),
        "pr_auc": average_precision_score(y, prob), "brier": brier_score_loss(y, prob),
        "tasa_decil_1": float(deciles.loc[0, "tasa"]), "lift_decil_1": float(deciles.loc[0, "lift"]),
        "tasa_top_5_pct": tasa_top(y, prob, 0.05),
        "captura_top_10_pct": captura(y, prob, 0.10), "captura_top_20_pct": captura(y, prob, 0.20),
        "deciles_ordenados": es_monotona(deciles),
        "razon_decil_1_vs_10": float(deciles.loc[0, "tasa"] / max(deciles.iloc[-1]["tasa"], 1e-9)),
    }


def intervalos(y: np.ndarray, prob: np.ndarray, repeticiones: int = 500, semilla: int = 7) -> dict:
    """Intervalos bootstrap al 95 % sobre la muestra de prueba."""
    rng = np.random.default_rng(semilla)
    y, prob = np.asarray(y), np.asarray(prob)
    valores = {"roc_auc": [], "ks": [], "tasa_decil_1": []}
    for _ in range(repeticiones):
        i = rng.integers(0, len(y), len(y))
        yy, pp = y[i], prob[i]
        if yy.min() == yy.max():
            continue
        valores["roc_auc"].append(roc_auc_score(yy, pp))
        valores["ks"].append(ks_statistic(yy, pp))
        valores["tasa_decil_1"].append(tabla_deciles(yy, pp).loc[0, "tasa"])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in valores.items()}


def _gbm(parametros: dict, semilla: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(**parametros, **PARADA, random_state=semilla)


def ejecutar(df: pd.DataFrame, destino: Path) -> dict:
    destino.mkdir(parents=True, exist_ok=True)
    df = df.loc[df["PAY_0"] > 0].reset_index(drop=True)
    y = 1 - df[TARGET].to_numpy(dtype=int)
    x = construir_matriz(df)
    x_des, x_prueba, y_des, y_prueba = train_test_split(
        x, y, test_size=0.25, random_state=SEMILLA, stratify=y
    )
    particiones = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=SEMILLA).split(x_des, y_des))

    mejor = None
    for parametros in REJILLA:
        oof = np.zeros(len(y_des))
        for entrenamiento, validacion in particiones:
            modelo = _gbm(parametros, SEMILLA).fit(x_des.iloc[entrenamiento], y_des[entrenamiento])
            oof[validacion] = modelo.predict_proba(x_des.iloc[validacion])[:, 1]
        auc = roc_auc_score(y_des, oof)
        if mejor is None or auc > mejor["auc_oof"]:
            mejor = {"parametros": parametros, "auc_oof": auc, "oof": oof}
    print(f"Mejor configuración OOF: AUC {mejor['auc_oof']:.4f} · {mejor['parametros']}")

    prob_gbm = np.zeros(len(y_prueba))
    for k, (entrenamiento, _) in enumerate(particiones):
        modelo = _gbm(mejor["parametros"], SEMILLA + k).fit(x_des.iloc[entrenamiento], y_des[entrenamiento])
        prob_gbm += modelo.predict_proba(x_prueba)[:, 1] / len(particiones)

    logistica = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    x_des_lr, x_prueba_lr = x_des.fillna(0.0), x_prueba.fillna(0.0)
    oof_lr = np.zeros(len(y_des))
    for entrenamiento, validacion in particiones:
        ajuste = clone(logistica).fit(x_des_lr.iloc[entrenamiento], y_des[entrenamiento])
        oof_lr[validacion] = ajuste.predict_proba(x_des_lr.iloc[validacion])[:, 1]
    prob_lr = clone(logistica).fit(x_des_lr, y_des).predict_proba(x_prueba_lr)[:, 1]

    pesos = [round(w, 2) for w in np.linspace(0, 1, 11)]
    peso = max(pesos, key=lambda w: roc_auc_score(y_des, w * mejor["oof"] + (1 - w) * oof_lr))
    prob_final = peso * prob_gbm + (1 - peso) * prob_lr

    reglas = {
        "menor_atraso_actual": -10.0 * x_prueba["estado_pay_0"].to_numpy() - x_prueba["max_atraso_6m"].to_numpy(),
        "mayor_pago_reciente": x_prueba["pago_sobre_cupo_m1"].to_numpy(),
    }
    referencia = {
        nombre: {"captura_top_10_pct": captura(y_prueba, orden, 0.10),
                 "captura_top_20_pct": captura(y_prueba, orden, 0.20),
                 "tasa_top_10_pct": tasa_top(y_prueba, orden, 0.10)}
        for nombre, orden in reglas.items()
    }

    probabilidades = {"final": prob_final, "gradient_boosting": prob_gbm, "logistica": prob_lr}
    modelos = {nombre: resumen(y_prueba, p) for nombre, p in probabilidades.items()}
    modelos["final"]["intervalos_95"] = intervalos(y_prueba, prob_final)
    tablas = pd.concat(
        [tabla_deciles(y_prueba, p).assign(modelo=n) for n, p in probabilidades.items()], ignore_index=True
    )
    tablas.to_csv(destino / "tabla_deciles.csv", index=False, float_format="%.6f")

    resultado = {
        "aviso": "Datos públicos de UCI, no de clientes. Evaluación transversal de un solo corte.",
        "universo": "cuentas con PAY_0 > 0", "evento": "no incumple el mes siguiente (se recupera)",
        "dataset": {"doi": SOURCE_DOI, "sha256_zip": SOURCE_ZIP_SHA256, "cuentas": int(len(y)),
                    "tasa_recuperacion": float(y.mean())},
        "validacion": {"particion": "75/25 estratificada, semilla 42", "cv": "4 folds estratificados",
                       "n_desarrollo": int(len(y_des)), "n_prueba": int(len(y_prueba)),
                       "tasa_prueba": float(y_prueba.mean())},
        "modelo_final": {"descripcion": "Bolsa de 4 gradient boosting y regresión logística",
                         "peso_gradient_boosting": peso, "parametros": mejor["parametros"],
                         "auc_oof_desarrollo": mejor["auc_oof"], "variables": int(x.shape[1])},
        "modelos": modelos,
        "reglas_sin_ml": referencia,
        "entorno": {"python": platform.python_version(),
                    "librerias": {p: version(p) for p in DEPENDENCIAS}},
    }
    (destino / "metricas.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    guardar_figuras(y_prueba, probabilidades, reglas, destino / "figuras")
    return resultado


def _pct(valor: float, decimales: int = 0) -> str:
    return f"{100 * valor:.{decimales}f}".replace(".", ",") + " %"


def guardar_figuras(y: np.ndarray, probabilidades: dict, reglas: dict, destino: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destino.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"})
    pino, dorado, gris = "#276653", "#c98c22", "#8a949c"

    deciles = tabla_deciles(y, probabilidades["final"])
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    barras = ax.bar(deciles["decil"], deciles["tasa"], color=pino, width=0.72)
    for barra, tasa in zip(barras, deciles["tasa"]):
        ax.text(barra.get_x() + barra.get_width() / 2, tasa + 0.012, _pct(tasa, 1), ha="center", fontsize=9)
    ax.axhline(y.mean(), color=dorado, ls="--", lw=1.6)
    ax.text(10.45, y.mean() + 0.012, f"Promedio {_pct(y.mean(), 1)}", ha="right", color=dorado, fontsize=9)
    ax.set_xticks(deciles["decil"])
    ax.set_xticklabels([f"D{d}" for d in deciles["decil"]])
    ax.set_ylim(0, max(deciles["tasa"]) * 1.15)
    ax.yaxis.set_major_formatter(lambda v, _: _pct(v))
    ax.set(xlabel="Decil (D1 = 10 % de cuentas con mayor probabilidad de recuperarse)", ylabel="Se recuperan el mes siguiente",
           title="Recuperación observada por decil, muestra de prueba")
    fig.tight_layout()
    fig.savefig(destino / "deciles.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    eje = np.linspace(0, 1, 101)
    curvas = [("Modelo final", probabilidades["final"], pino, "-"),
              ("Regresión logística", probabilidades["logistica"], gris, "-"),
              ("Regla: menor atraso actual", reglas["menor_atraso_actual"], dorado, "--")]
    for etiqueta, prob, color, estilo in curvas:
        ax.plot(eje, [0] + [captura(y, prob, f) for f in eje[1:]], color=color, ls=estilo, lw=2, label=etiqueta)
    ax.plot([0, 1], [0, 1], color="#c3c8cc", ls=":", lw=1.4, label="Orden al azar")
    ax.xaxis.set_major_formatter(lambda v, _: _pct(v))
    ax.yaxis.set_major_formatter(lambda v, _: _pct(v))
    ax.set(xlabel="Cuentas gestionadas, de mayor a menor probabilidad", ylabel="Recuperaciones capturadas",
           title="Curva de captura acumulada")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(destino / "captura.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.plot([0, 1], [0, 1], color="#c3c8cc", ls=":", lw=1.4)
    ax.scatter(deciles["prob_media"], deciles["tasa"], color=pino, s=46, zorder=3)
    ax.xaxis.set_major_formatter(lambda v, _: _pct(v))
    ax.yaxis.set_major_formatter(lambda v, _: _pct(v))
    ax.set(xlabel="Probabilidad media estimada por decil", ylabel="Tasa observada",
           title="Calibración por decil, muestra de prueba")
    fig.tight_layout()
    fig.savefig(destino / "calibracion.png", dpi=160)
    plt.close(fig)
