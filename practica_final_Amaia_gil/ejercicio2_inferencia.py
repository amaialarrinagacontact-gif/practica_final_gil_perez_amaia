"""
ejercicio2_inferencia.py
========================
Ejercicio 2 — Inferencia con Scikit-Learn
Asignatura: Estadística para Data Science

Dataset: Real_estate.csv  (414 registros, 8 columnas)
Variable objetivo (Y): 'Y house price of unit area'

Ejecución:
    python ejercicio2_inferencia.py

Salidas en output/:
    ej2_metricas_regresion.txt
    ej2_coeficientes.png
    ej2_residuos.png
    ej2_matriz_confusion.png
    ej2_metricas_logistica.txt
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # backend sin pantalla (entorno de servidor)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# ─── Reproducibilidad ────────────────────────────────────────────────────────
np.random.seed(42)

# ─── Rutas ────────────────────────────────────────────────────────────────────
DATA_PATH   = "data/Real_estate.csv"
OUTPUT_DIR  = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# 2.1  PREPROCESAMIENTO
# =============================================================================

def cargar_y_preprocesar(ruta: str) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """
    Carga el CSV, elimina columnas no informativas, escala las features
    y devuelve (X_scaled_df, y, feature_names).

    Parámetros
    ----------
    ruta : str
        Ruta al fichero CSV.

    Retorna
    -------
    X_scaled : pd.DataFrame
        Features escaladas listas para modelado.
    y : pd.Series
        Variable objetivo continua.
    feature_names : list[str]
        Nombres de las columnas de X.
    """
    df = pd.read_csv(ruta)

    # ── Decisiones de preprocesamiento ────────────────────────────────────────
    # 1. 'No' es un índice secuencial (1-414) → no aporta información predictiva.
    #    Se elimina para evitar que el modelo aprenda un artefacto del orden de los datos.
    df = df.drop(columns=["No"])

    # 2. No hay variables categóricas en este dataset (todo es numérico),
    #    por lo que no se necesita LabelEncoder ni OneHotEncoder.

    # 3. Separar features (X) y target (y).
    #    Target: 'Y house price of unit area' (precio por unidad de área).
    target_col = "Y house price of unit area"
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # 4. Escalado con StandardScaler.
    #    Justificación: las features tienen escalas muy distintas
    #    (p.ej. latitud ~25, distancia MRT ~1000).
    #    El escalado es especialmente importante para la Regresión Logística
    #    (convergencia del solver) y beneficioso para la Lineal (comparar coeficientes).
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    feature_names = X.columns.tolist()
    X_scaled_df = pd.DataFrame(X_scaled, columns=feature_names)

    print("── Preprocesamiento ──────────────────────────────────")
    print(f"  Shape original (sin 'No'): {X_scaled_df.shape}")
    print(f"  Features: {feature_names}")
    print(f"  Rango y: [{y.min():.2f}, {y.max():.2f}]")
    print()

    return X_scaled_df, y, feature_names


def dividir_datos(X: pd.DataFrame, y: pd.Series) -> tuple:
    """
    Divide features y target en conjuntos de entrenamiento (80 %) y test (20 %).

    Parámetros
    ----------
    X : pd.DataFrame  — Features escaladas.
    y : pd.Series     — Variable objetivo.

    Retorna
    -------
    X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=0.20, random_state=42)


# =============================================================================
# 2.2  MODELO A — REGRESIÓN LINEAL
# =============================================================================

def entrenar_regresion_lineal(X_train, y_train) -> LinearRegression:
    """
    Instancia y entrena un modelo LinearRegression.

    Parámetros
    ----------
    X_train : array-like — Features de entrenamiento.
    y_train : array-like — Target de entrenamiento.

    Retorna
    -------
    model : LinearRegression entrenado.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def evaluar_regresion(model: LinearRegression, X_test, y_test) -> dict:
    """
    Calcula MAE, RMSE y R² sobre el conjunto de test.

    Parámetros
    ----------
    model   : LinearRegression entrenado.
    X_test  : array-like — Features de test.
    y_test  : array-like — Target real de test.

    Retorna
    -------
    metricas : dict con claves 'MAE', 'RMSE', 'R2'.
    """
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "y_pred": y_pred}


def guardar_metricas_regresion(metricas: dict, ruta: str) -> None:
    """
    Guarda MAE, RMSE y R² en un fichero de texto.

    Parámetros
    ----------
    metricas : dict — Resultado de evaluar_regresion().
    ruta     : str  — Ruta del fichero de salida.
    """
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("=== Métricas — Regresión Lineal ===\n\n")
        f.write(f"MAE  (Mean Absolute Error):      {metricas['MAE']:.4f}\n")
        f.write(f"RMSE (Root Mean Squared Error):  {metricas['RMSE']:.4f}\n")
        f.write(f"R²   (Coeficiente de det.):      {metricas['R2']:.4f}\n")
    print(f"  [✓] Métricas regresión guardadas en '{ruta}'")


def graficar_coeficientes(model: LinearRegression, feature_names: list, ruta: str) -> None:
    """
    Genera y guarda un bar chart horizontal con los 10 coeficientes de mayor
    peso absoluto del modelo de regresión lineal.

    Parámetros
    ----------
    model         : LinearRegression entrenado.
    feature_names : list[str] — Nombres de las features.
    ruta          : str       — Ruta del fichero PNG de salida.
    """
    coef_series = pd.Series(model.coef_, index=feature_names)
    top10 = coef_series.reindex(coef_series.abs().nlargest(10).index)
    top10_sorted = top10.sort_values()

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#e74c3c" if v > 0 else "#2980b9" for v in top10_sorted.values]
    bars = ax.barh(top10_sorted.index, top10_sorted.values, color=colors, edgecolor="white")

    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Coeficiente (datos escalados)", fontsize=11)
    ax.set_title("Top-10 coeficientes por peso absoluto\nRegresión Lineal", fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # Etiquetas de valor
    for bar, val in zip(bars, top10_sorted.values):
        ax.text(val + (0.05 if val >= 0 else -0.05),
                bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center",
                ha="left" if val >= 0 else "right", fontsize=9)

    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()
    print(f"  [✓] Gráfico coeficientes guardado en '{ruta}'")


def graficar_residuos(y_test, y_pred, ruta: str) -> None:
    """
    Genera y guarda el gráfico de residuos: valores predichos en X, residuos en Y.

    Parámetros
    ----------
    y_test  : array-like — Valores reales del test.
    y_pred  : array-like — Valores predichos.
    ruta    : str        — Ruta del fichero PNG de salida.
    """
    residuos = np.array(y_test) - np.array(y_pred)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_pred, residuos, alpha=0.55, edgecolors="white", linewidth=0.3,
               color="#2ecc71", s=50)
    ax.axhline(0, color="red", linewidth=1.2, linestyle="--")

    ax.set_xlabel("Valores predichos (Ŷ)", fontsize=11)
    ax.set_ylabel("Residuos (Y − Ŷ)", fontsize=11)
    ax.set_title("Gráfico de residuos — Regresión Lineal", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()
    print(f"  [✓] Gráfico residuos guardado en '{ruta}'")


# =============================================================================
# 2.3  MODELO B — REGRESIÓN LOGÍSTICA
# =============================================================================

def discretizar_target(y: pd.Series) -> pd.Series:
    """
    Transforma la variable continua 'precio por m²' en 4 categorías ordinales
    mediante discretización por cuartiles (pd.qcut).

    Etiquetas: 'bajo', 'medio-bajo', 'medio-alto', 'alto'

    Parámetros
    ----------
    y : pd.Series — Variable objetivo continua.

    Retorna
    -------
    y_cat : pd.Series — Variable objetivo categórica con 4 clases.
    """
    y_cat = pd.qcut(y, q=4, labels=["bajo", "medio-bajo", "medio-alto", "alto"])
    print("  Distribución de clases tras discretización:")
    print(y_cat.value_counts().sort_index().to_string())
    print()
    return y_cat


def entrenar_regresion_logistica(X_train, y_train) -> LogisticRegression:
    """
    Instancia y entrena un modelo LogisticRegression con solver lbfgs.

    Parámetros
    ----------
    X_train : array-like — Features de entrenamiento.
    y_train : array-like — Target categórico de entrenamiento.

    Retorna
    -------
    model : LogisticRegression entrenado.
    """
    model = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluar_logistica(model: LogisticRegression, X_test, y_test) -> dict:
    """
    Calcula Accuracy, Precision, Recall y F1-score (weighted) sobre el test.

    Parámetros
    ----------
    model   : LogisticRegression entrenado.
    X_test  : array-like — Features de test.
    y_test  : array-like — Target categórico real.

    Retorna
    -------
    metricas : dict con métricas de clasificación.
    """
    y_pred = model.predict(X_test)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    return {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1, "y_pred": y_pred}


def guardar_metricas_logistica(metricas: dict, ruta: str) -> None:
    """
    Guarda Accuracy, Precision, Recall y F1 en un fichero de texto.

    Parámetros
    ----------
    metricas : dict — Resultado de evaluar_logistica().
    ruta     : str  — Ruta del fichero de salida.
    """
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("=== Métricas — Regresión Logística (weighted) ===\n\n")
        f.write(f"Accuracy :  {metricas['Accuracy']:.4f}\n")
        f.write(f"Precision:  {metricas['Precision']:.4f}\n")
        f.write(f"Recall   :  {metricas['Recall']:.4f}\n")
        f.write(f"F1-score :  {metricas['F1']:.4f}\n")
    print(f"  [✓] Métricas logística guardadas en '{ruta}'")


def graficar_matriz_confusion(model: LogisticRegression, y_test, y_pred, ruta: str) -> None:
    """
    Genera y guarda la matriz de confusión del modelo logístico.

    Parámetros
    ----------
    model   : LogisticRegression entrenado.
    y_test  : array-like — Target real.
    y_pred  : array-like — Target predicho.
    ruta    : str        — Ruta del fichero PNG de salida.
    """
    clases = model.classes_
    cm = confusion_matrix(y_test, y_pred, labels=clases)

    fig, ax = plt.subplots(figsize=(7, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clases)
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title("Matriz de Confusión — Regresión Logística", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()
    print(f"  [✓] Matriz de confusión guardada en '{ruta}'")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    """Orquesta todo el flujo del Ejercicio 2."""

    print("\n" + "═" * 55)
    print("  EJERCICIO 2 — Inferencia con Scikit-Learn")
    print("═" * 55 + "\n")

    # ── 2.1 Preprocesamiento ──────────────────────────────────
    print("── 2.1  Preprocesamiento ─────────────────────────────")
    X, y, feature_names = cargar_y_preprocesar(DATA_PATH)
    X_train, X_test, y_train, y_test = dividir_datos(X, y)
    print(f"  Train: {X_train.shape[0]} filas  |  Test: {X_test.shape[0]} filas\n")

    # ── 2.2 Modelo A — Regresión Lineal ───────────────────────
    print("── 2.2  Modelo A — Regresión Lineal ──────────────────")
    lr_model = entrenar_regresion_lineal(X_train, y_train)
    metricas_lr = evaluar_regresion(lr_model, X_test, y_test)

    print(f"  MAE  = {metricas_lr['MAE']:.4f}")
    print(f"  RMSE = {metricas_lr['RMSE']:.4f}")
    print(f"  R²   = {metricas_lr['R2']:.4f}\n")

    guardar_metricas_regresion(metricas_lr, os.path.join(OUTPUT_DIR, "ej2_metricas_regresion.txt"))
    graficar_coeficientes(lr_model, feature_names, os.path.join(OUTPUT_DIR, "ej2_coeficientes.png"))
    graficar_residuos(y_test.values, metricas_lr["y_pred"], os.path.join(OUTPUT_DIR, "ej2_residuos.png"))
    print()

    # ── 2.3 Modelo B — Regresión Logística ────────────────────
    print("── 2.3  Modelo B — Regresión Logística ───────────────")
    y_cat = discretizar_target(y)
    _, _, y_train_cat, y_test_cat = train_test_split(X, y_cat, test_size=0.20, random_state=42)

    log_model = entrenar_regresion_logistica(X_train, y_train_cat)
    metricas_log = evaluar_logistica(log_model, X_test, y_test_cat)

    print(f"  Accuracy  = {metricas_log['Accuracy']:.4f}")
    print(f"  Precision = {metricas_log['Precision']:.4f}")
    print(f"  Recall    = {metricas_log['Recall']:.4f}")
    print(f"  F1-score  = {metricas_log['F1']:.4f}\n")

    guardar_metricas_logistica(metricas_log, os.path.join(OUTPUT_DIR, "ej2_metricas_logistica.txt"))
    graficar_matriz_confusion(log_model, y_test_cat, metricas_log["y_pred"],
                              os.path.join(OUTPUT_DIR, "ej2_matriz_confusion.png"))

    print("\n── Todos los ficheros generados en 'output/' ─────────")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if f.startswith("ej2"):
            print(f"  • {f}")
    print()


if __name__ == "__main__":
    main()