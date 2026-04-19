import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titlesize': 11,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'figure.facecolor': '#F8F9FA',
    'axes.facecolor': '#FFFFFF',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})

PALETA = sns.color_palette("husl", 8)
OUTPUT = "output/"
ARCHIVO = "data/Real_estate.csv"   # ← ruta correcta (CSV dentro de data/)

# ── CARGA Y PREPARACIÓN ───────────────────────────────────
df = pd.read_csv(ARCHIVO)
df.columns = [
    'No', 'transaction_date', 'house_age',
    'dist_MRT', 'convenience_stores',
    'latitude', 'longitude', 'price'
]
df = df.drop(columns=['No'])
TARGET = 'price'

df['age_group'] = pd.cut(
    df['house_age'],
    bins=[-1, 10, 20, 35, df['house_age'].max()],
    labels=['0-10 años', '11-20 años', '21-35 años', '36+ años']
)
df['mrt_zone'] = pd.cut(
    df['dist_MRT'],
    bins=[-1, 500, 1500, 3000, df['dist_MRT'].max()],
    labels=['Muy cerca\n(<500m)', 'Cerca\n(500-1500m)',
            'Lejos\n(1500-3000m)', 'Muy lejos\n(>3000m)']
)

num_cols = df.select_dtypes(include='number').columns.tolist()
cat_cols = ['age_group', 'mrt_zone']

import os
os.makedirs(OUTPUT, exist_ok=True)

# ── ESTADÍSTICOS Y OUTLIERS ───────────────────────────────
desc = df[num_cols].describe().T
desc['variance'] = df[num_cols].var()
desc['skewness'] = df[num_cols].skew()
desc['kurtosis'] = df[num_cols].kurt()
desc['IQR']      = desc['75%'] - desc['25%']
desc['mode']     = df[num_cols].mode().iloc[0]
desc.to_csv(f"{OUTPUT}ej1_descriptivo.csv")

lines = ["MÉTODO: IQR\nCriterio: fuera de [Q1 - 1.5·IQR , Q3 + 1.5·IQR]\n\n"]
for col in num_cols:
    q1_c  = df[col].quantile(0.25)
    q3_c  = df[col].quantile(0.75)
    iqr_c = q3_c - q1_c
    n_out = ((df[col] < q1_c - 1.5*iqr_c) | (df[col] > q3_c + 1.5*iqr_c)).sum()
    lines.append(f"{col}: {n_out} outliers ({n_out/len(df)*100:.1f}%)\n")
with open(f"{OUTPUT}ej1_outliers.txt", 'w', encoding='utf-8') as f:
    f.writelines(lines)

print("✅ ej1_descriptivo.csv y ej1_outliers.txt guardados")

# ══════════════════════════════════════════════════════════
# FIGURA 1 — HISTOGRAMAS  →  ej1_histogramas.png
# ══════════════════════════════════════════════════════════
titulos = {
    'transaction_date': 'Fecha Transacción',
    'house_age': 'Antigüedad (años)',
    'dist_MRT': 'Distancia MRT (m)',
    'convenience_stores': 'Tiendas Cercanas',
    'latitude': 'Latitud',
    'longitude': 'Longitud',
    'price': 'Precio por Área ⭐'
}

fig, axes = plt.subplots(3, 3, figsize=(16, 12), facecolor='#F8F9FA')
fig.suptitle('Distribuciones — Histogramas con KDE', fontsize=16,
             fontweight='bold', color='#2C3E50', y=1.01)

for i, col in enumerate(num_cols):
    ax = axes[i // 3, i % 3]
    data = df[col].dropna()
    color = PALETA[i]

    ax.hist(data, bins=28, density=True, alpha=0.45,
            color=color, edgecolor='white', linewidth=0.5)

    kde_x = np.linspace(data.min(), data.max(), 300)
    kde_y = stats.gaussian_kde(data)(kde_x)
    ax.plot(kde_x, kde_y, color=color, linewidth=2.5, alpha=0.9)
    ax.fill_between(kde_x, kde_y, alpha=0.08, color=color)

    ax.axvline(data.mean(), color='#E74C3C', linestyle='--',
               linewidth=1.4, label=f'μ={data.mean():.1f}')
    ax.axvline(data.median(), color='#2C3E50', linestyle=':',
               linewidth=1.4, label=f'M={data.median():.1f}')

    ax.set_title(titulos.get(col, col), pad=8)
    ax.legend(fontsize=7, framealpha=0.7, loc='upper right')
    ax.set_ylabel('Densidad', fontsize=7)

# Ocultar subplots vacíos si hay menos de 9 variables
for j in range(len(num_cols), 9):
    axes[j // 3, j % 3].set_visible(False)

plt.tight_layout()
plt.savefig(f"{OUTPUT}ej1_histogramas.png", dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
plt.close()
print("✅ ej1_histogramas.png guardado")

# ══════════════════════════════════════════════════════════
# FIGURA 2 — BOXPLOTS  →  ej1_boxplots.png
# ══════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor='#F8F9FA')
fig.suptitle('Boxplots — Precio por variable categórica', fontsize=14,
             fontweight='bold', color='#2C3E50')

for i, cat in enumerate(cat_cols):
    order = df[cat].cat.categories.tolist()
    sns.boxplot(data=df, x=cat, y=TARGET, order=order,
                palette=['Blues', 'Greens'][i], ax=axes[i],
                linewidth=1.3, width=0.55,
                flierprops=dict(marker='o', markersize=3, alpha=0.4, color='gray'))
    axes[i].set_title(f'Precio según {["Antigüedad", "Zona MRT"][i]}', pad=8)
    axes[i].set_xlabel('')
    axes[i].set_ylabel('Precio por unidad de área', fontsize=9)
    axes[i].tick_params(axis='x', rotation=0, labelsize=8)

plt.tight_layout()
plt.savefig(f"{OUTPUT}ej1_boxplots.png", dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
plt.close()
print("✅ ej1_boxplots.png guardado")

# ══════════════════════════════════════════════════════════
# FIGURA 3 — HEATMAP CORRELACIONES  →  ej1_heatmap_correlacion.png
# ══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 8), facecolor='#F8F9FA')
corr = df[num_cols].corr(method='pearson')

mask = np.zeros_like(corr, dtype=bool)
mask[np.triu_indices_from(mask, k=1)] = True

sns.heatmap(
    corr, mask=mask, annot=True, fmt='.2f',
    cmap='RdYlGn', center=0,
    linewidths=1, linecolor='#F8F9FA',
    ax=ax, vmin=-1, vmax=1,
    annot_kws={'size': 11, 'weight': 'bold'},
    square=True,
    cbar_kws={'shrink': 0.5, 'label': 'Correlación r'}
)

etiquetas = ['Fecha Trans.', 'Antigüedad', 'Dist. MRT',
             'Tiendas', 'Latitud', 'Longitud', 'Precio ⭐']
ax.set_xticklabels(etiquetas, rotation=35, ha='right', fontsize=10)
ax.set_yticklabels(etiquetas, rotation=0, fontsize=10)
ax.set_title('Correlaciones de Pearson entre Variables Numéricas',
             pad=15, fontsize=14, fontweight='bold', color='#2C3E50')

plt.tight_layout()
plt.savefig(f"{OUTPUT}ej1_heatmap_correlacion.png", dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
plt.close()
print("✅ ej1_heatmap_correlacion.png guardado")

# ══════════════════════════════════════════════════════════
# FIGURA 4 — VARIABLES CATEGÓRICAS  →  ej1_categoricas.png
# ══════════════════════════════════════════════════════════
colores_cat = [
    sns.color_palette("Blues_d", 4),
    sns.color_palette("Greens_d", 4)
]

fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor='#F8F9FA')
fig.suptitle('Variables Categóricas — Frecuencia y Distribución',
             fontsize=14, fontweight='bold', color='#2C3E50')

for i, cat in enumerate(cat_cols):
    freq = df[cat].value_counts(sort=False)
    colores = colores_cat[i]

    # Barras
    ax_bar = axes[i, 0]
    bars = ax_bar.bar(range(len(freq)), freq.values,
                      color=colores, edgecolor='white', linewidth=0.8, width=0.65)
    ax_bar.set_xticks(range(len(freq)))
    ax_bar.set_xticklabels([str(x) for x in freq.index], fontsize=8, rotation=15, ha='right')
    for bar, v in zip(bars, freq.values):
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                    str(v), ha='center', fontsize=9, fontweight='bold', color='#2C3E50')
    ax_bar.set_title(f'{["Antigüedad", "Zona MRT"][i]} — Frecuencia Absoluta', pad=6)
    ax_bar.set_ylabel('Nº viviendas', fontsize=9)

    # Pie
    ax_pie = axes[i, 1]
    wedges, texts, autotexts = ax_pie.pie(
        freq.values, labels=None,
        autopct='%1.1f%%', startangle=90,
        colors=colores, pctdistance=0.75,
        wedgeprops=dict(linewidth=1.5, edgecolor='white')
    )
    for at in autotexts:
        at.set_fontsize(9)
        at.set_fontweight('bold')
    ax_pie.legend(wedges, [str(x) for x in freq.index],
                  loc='lower center', bbox_to_anchor=(0.5, -0.18),
                  ncol=2, fontsize=8, framealpha=0.5)
    ax_pie.set_title(f'{["Antigüedad", "Zona MRT"][i]} — Distribución %', pad=6)

plt.tight_layout()
plt.savefig(f"{OUTPUT}ej1_categoricas.png", dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
plt.close()
print("✅ ej1_categoricas.png guardado")

print("\n✅ Ejercicio 1 completado. Ficheros en output/:")
for f in sorted(os.listdir(OUTPUT)):
    if f.startswith('ej1'):
        print(f"  • {f}")