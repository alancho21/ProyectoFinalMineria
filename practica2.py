# -*- coding: utf-8 -*-
"""
Regresión lineal múltiple sobre Life Expectancy (WHO):
- Limpieza y conversión a numérico
- Relleno de faltantes con MEDIANA (por columna, calculada del dataset)
- Codificación de 'Status' (Developing=0, Developed=1) y drop de 'Country'
- Selección de variables con Algoritmo Genético (R² ajustado) [ON por defecto]
- Entrenamiento / métricas y 4 gráficos de diagnóstico
- Ingreso de datos por teclado (Enter = usa mediana aprendida)

Requiere:
    pandas, numpy, scikit-learn, matplotlib
"""

import os
import math
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split

# ----------------- CONFIGURACIÓN -----------------
RUN_GA = True             # GA activo por defecto
RANDOM_SEED = 42
TEST_SIZE = 0.20
CSV_CANDIDATES = ["Life Expectancy Data.csv", "dataset.csv"]  # orden de búsqueda
GA_POP = 14               # tamaño de población
GA_GENS = 25              # generaciones (se puede cambiar por teclado más abajo)
GA_P_CROSS = 0.80         # prob. cruce
GA_P_MUT = 0.02           # prob. mutación
GA_TOURNAMENT_K = 3       # tamaño de torneo
GA_ELITISM = 1            # número de élites

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ----------------- UTILIDADES -----------------
def find_csv(candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        "No encontré el CSV. Coloca tu archivo como "
        "'Life Expectancy Data.csv' o 'dataset.csv' junto a este script."
    )

def adjusted_r2(y_true, y_pred, p):
    """R² ajustado (fitness)."""
    n = len(y_true)
    if n - p - 1 <= 0:
        return -np.inf
    r2 = r2_score(y_true, y_pred)
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)

def pedir_datos_por_teclado(nombres, sugerencias=None):
    """
    Pide valores por teclado para cada feature en 'nombres'.
    Si se deja vacío, toma la mediana (sugerencias).
    Devuelve shape (1, n_features).
    """
    valores = []
    for name in nombres:
        sug = None if sugerencias is None else sugerencias.get(name, None)
        prompt = f"Ingrese {name}"
        if sug is not None and not (isinstance(sug, float) and math.isnan(sug)):
            try:
                prompt += f" (Enter=mediana {float(sug):.4f})"
            except Exception:
                prompt += " (Enter=mediana)"
        prompt += ": "
        s = input(prompt)
        if s.strip() == "":
            if sug is None or (isinstance(sug, float) and math.isnan(sug)):
                valores.append(0.0)
            else:
                valores.append(float(sug))
        else:
            try:
                valores.append(float(s))
            except ValueError:
                valores.append(float(sug) if sug is not None else 0.0)
    return np.array(valores, dtype=float).reshape(1, -1)

# ----------------- CARGA Y PREPROCESO -----------------
csv_path = find_csv(CSV_CANDIDATES)
print(f"Usando CSV: {csv_path}")
df = pd.read_csv(csv_path)
df.columns = [c.strip() for c in df.columns]  # limpiar espacios en encabezados

# Columna objetivo (a veces viene con espacio extra)
TARGET = "Life expectancy"
if TARGET not in df.columns:
    cand = [c for c in df.columns if c.lower().startswith("life expectancy")]
    if not cand:
        raise KeyError("No se encontró la columna objetivo 'Life expectancy'.")
    TARGET = cand[0]

# Quitar columnas categóricas de alta cardinalidad
if "Country" in df.columns:
    df = df.drop(columns=["Country"])

# Codificar 'Status' si existe
if "Status" in df.columns:
    df["Status"] = df["Status"].astype(str).str.strip().map({"Developing": 0, "Developed": 1})

# y y X
y = pd.to_numeric(df[TARGET], errors="coerce")
X_df = df.drop(columns=[TARGET], errors="ignore")

# Conservar solo numéricas y rellenar faltantes con MEDIANA de cada columna
for col in X_df.columns:
    X_df[col] = pd.to_numeric(X_df[col], errors="coerce")
X_df = X_df.fillna(X_df.median(numeric_only=True))  # <-- mediana por columna (del dataset)

# Eliminar filas sin y
mask = ~y.isna()
X_df = X_df.loc[mask].reset_index(drop=True)
y = y.loc[mask].reset_index(drop=True)

feature_names = list(X_df.columns)
X = X_df.values
y_vals = y.values

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_vals, test_size=TEST_SIZE, random_state=RANDOM_SEED
)

print(f"Dataset listo. X shape: {X.shape}, y len: {len(y_vals)}")
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ----------------- PREGUNTAR GENS POR TECLADO -----------------
try:
    s_gens = input(f"Ingrese número de generaciones del GA (Enter={GA_GENS}): ").strip()
    if s_gens:
        GA_GENS = max(1, int(float(s_gens)))
        print(f"Usando GA_GENS = {GA_GENS}")
except Exception:
    pass

# ----------------- ALGORITMO GENÉTICO -----------------
def run_ga_feature_selection(X_train, y_train, feature_names, verbose=True):
    """
    Selección de variables con GA maximizando R² ajustado (train).
    Imprime:
      - Mejor individuo por generación (bits, variables, fitness)
      - Mejor global (generación, variables, fitness)
    Devuelve (idx_best, names_best).
    """
    L = X_train.shape[1]

    def init_pop(n, L):
        P = []
        for _ in range(n):
            ch = [random.randint(0, 1) for _ in range(L)]
            if not any(ch):
                ch[random.randrange(L)] = 1
            P.append(ch)
        return P

    fitness_cache = {}

    def key_of(ind):
        return tuple(ind)

    def fitness(ind):
        k = key_of(ind)
        if k in fitness_cache:
            return fitness_cache[k]
        idx = [i for i, b in enumerate(ind) if b == 1]
        if not idx:
            fitness_cache[k] = -np.inf
            return -np.inf
        Xsel = X_train[:, idx]
        try:
            m = LinearRegression().fit(Xsel, y_train)
            pred = m.predict(Xsel)
            score = adjusted_r2(y_train, pred, p=len(idx))
        except Exception:
            score = -np.inf
        fitness_cache[k] = score
        return score

    def torneo(P, k=GA_TOURNAMENT_K):
        winners = []
        for _ in range(len(P)):
            comp = random.sample(P, k)
            best = max(comp, key=fitness)
            winners.append(best[:])
        return winners

    def cruzar(P, pc=GA_P_CROSS):
        out = []
        for i in range(0, len(P), 2):
            a = P[i][:]
            b = P[i + 1][:] if i + 1 < len(P) else P[0][:]
            if random.random() < pc and len(a) > 2:
                x, y = sorted(random.sample(range(1, len(a)), 2))
                h1 = a[:x] + b[x:y] + a[y:]
                h2 = b[:x] + a[x:y] + b[y:]
            else:
                h1, h2 = a, b
            if not any(h1):
                h1[random.randrange(len(h1))] = 1
            if not any(h2):
                h2[random.randrange(len(h2))] = 1
            out.extend([h1, h2])
        return out[:len(P)]

    def mutar(P, pm=GA_P_MUT):
        for ind in P:
            for i in range(len(ind)):
                if random.random() < pm:
                    ind[i] = 1 - ind[i]
            if not any(ind):
                ind[random.randrange(len(ind))] = 1
        return P

    # Ejecutar GA y loggear por generación
    P = init_pop(GA_POP, L)
    history = []  # para recordar el mejor de cada generación

    if verbose:
        print("\n=== Evolución GA (fitness = R² ajustado en TRAIN) ===")

    for g in range(GA_GENS):
        elite = sorted(P, key=fitness, reverse=True)[:GA_ELITISM]
        sel = torneo(P)
        cruz = cruzar(sel)
        mut = mutar(cruz)
        mut = sorted(mut, key=fitness, reverse=True)
        for i in range(GA_ELITISM):
            mut[-(i + 1)] = elite[i][:]

        P = mut
        best_gen = max(P, key=fitness)
        fit_gen = fitness(best_gen)
        idx_gen = [i for i, b in enumerate(best_gen) if b == 1]
        names_gen = [feature_names[i] for i in idx_gen]
        history.append({
            "gen": g + 1,
            "bits": best_gen[:],
            "idx": idx_gen,
            "names": names_gen,
            "fitness": float(fit_gen),
        })
        if verbose:
            bits_str = "".join(map(str, best_gen))
            print(f"Generación {g+1:>3} | Mejor fitness: {fit_gen:>7.4f} | Bits: {bits_str} | Vars: {names_gen}")

    # Mejor global
    best_all = max(history, key=lambda h: h["fitness"])
    if verbose:
        print("\n=== Mejor de TODAS las generaciones ===")
        bits_str = "".join(map(str, best_all["bits"]))
        print(f"Generación {best_all['gen']} | Fitness: {best_all['fitness']:.4f} | Bits: {bits_str}")
        print(f"Variables seleccionadas: {best_all['names']}")

    return best_all["idx"], best_all["names"]

# ----------------- ENTRENAMIENTO -----------------
if RUN_GA:
    try:
        idx_best, names_best = run_ga_feature_selection(X_train, y_train, feature_names, verbose=True)
        if len(idx_best) == 0:
            idx_best = list(range(X_train.shape[1]))
            names_best = [feature_names[i] for i in idx_best]
            print("[GA] Advertencia: sin selección válida, se usan todas las variables.")
    except Exception as e:
        print(f"[GA] Error durante selección: {e}\nSe usarán todas las variables.")
        idx_best = list(range(X_train.shape[1]))
        names_best = [feature_names[i] for i in idx_best]
else:
    idx_best = list(range(X_train.shape[1]))
    names_best = [feature_names[i] for i in idx_best]

Xtr, Xte = X_train[:, idx_best], X_test[:, idx_best]
model = LinearRegression().fit(Xtr, y_train)
yhat_tr = model.predict(Xtr)
yhat_te = model.predict(Xte)

r2_tr = r2_score(y_train, yhat_tr)
r2_te = r2_score(y_test, yhat_te)
r2a_tr = adjusted_r2(y_train, yhat_tr, p=len(idx_best))
r2a_te = adjusted_r2(y_test,  yhat_te, p=len(idx_best))

# RMSE compatible con todas las versiones de sklearn
mse_te = mean_squared_error(y_test, yhat_te)  # sin 'squared'
rmse_te = float(np.sqrt(mse_te))

print("\n=== MÉTRICAS (Test) ===")
print(f"R² test : {r2_te:.4f} | R² ajustado test : {r2a_te:.4f}")
print(f"RMSE test: {rmse_te:.4f}")

# ----------------- GRÁFICOS -----------------
os.makedirs("lm_outputs", exist_ok=True)

# 1) Real vs Predicho (Test)
plt.figure(figsize=(7, 5))
plt.scatter(y_test, yhat_te, alpha=0.7)
plt.xlabel("Real (Life expectancy)")
plt.ylabel("Predicho")
plt.title("Real vs. Predicho (Test)")
plt.tight_layout()
plt.savefig("lm_outputs/real_vs_pred.png", dpi=120)
plt.show()

# 2) Residuos vs Predicho (Test)
res = y_test - yhat_te
plt.figure(figsize=(7, 5))
plt.scatter(yhat_te, res, alpha=0.7)
plt.axhline(0, linestyle="--")
plt.xlabel("Predicho")
plt.ylabel("Residuos")
plt.title("Residuos vs. Predicho (Test)")
plt.tight_layout()
plt.savefig("lm_outputs/residuos_vs_pred.png", dpi=120)
plt.show()

# 3) Histograma de residuos (Test)
plt.figure(figsize=(7, 5))
plt.hist(res, bins=20)
plt.xlabel("Error")
plt.ylabel("Frecuencia")
plt.title("Histograma de residuos (Test)")
plt.tight_layout()
plt.savefig("lm_outputs/hist_residuos.png", dpi=120)
plt.show()

# 4) Coeficientes del modelo (solo features seleccionadas)
plt.figure(figsize=(max(8, len(names_best) * 0.5), 5))
plt.bar(range(len(model.coef_)), model.coef_)
plt.xticks(range(len(model.coef_)), names_best, rotation=90)
plt.ylabel("Coeficiente")
plt.title("Coeficientes - Modelo final")
plt.tight_layout()
plt.savefig("lm_outputs/coeficientes.png", dpi=120)
plt.show()

print("\nGráficos guardados en la carpeta 'lm_outputs'.")

# ----------------- PREDICCIÓN POR TECLADO -----------------
try:
    ans = input("\n¿Quieres ingresar valores para predecir? (s/n): ").strip().lower()
except Exception:
    ans = "n"

# Medianas aprendidas del dataset (para rellenar faltantes y como sugerencia de input)
medianas = X_df.median(numeric_only=True).to_dict()

if ans == "s":
    print("\nIntroduce valores para las variables seleccionadas:")
    entrada = pedir_datos_por_teclado(names_best, sugerencias=medianas)
    pred = float(model.predict(entrada)[0])
    print(f"Predicción (Life expectancy): {pred:.3f} años")
else:
    demo_vec = np.array([medianas[f] for f in names_best], dtype=float).reshape(1, -1)
    pred_demo = float(model.predict(demo_vec)[0])
    print(f"\nPredicción demo usando MEDIANAS: {pred_demo:.3f} años")
