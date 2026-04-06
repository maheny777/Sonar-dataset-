"""
=================================================================
  SONAR — Classification Mines vs Rochers
  Gorman & Sejnowski (1988)
  208 échantillons · 60 features · labels R / M
=================================================================
  Étape 1  — Chargement des données
  Étape 2  — Exploration (EDA)
  Étape 3  — Prétraitement
  Étape 4  — Entraînement de plusieurs modèles
  Étape 5  — Évaluation détaillée
  Étape 6  — Optimisation (GridSearchCV)
  Étape 7  — Sauvegarde & prédiction finale
=================================================================
  Usage :
      pip install numpy pandas matplotlib seaborn scikit-learn joblib
      python sonar_classification.py
  Le fichier sonar_all-data.csv doit être dans le même dossier.
=================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # pas besoin d'écran (compatible serveur)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import (
    train_test_split, cross_val_score,
    GridSearchCV, learning_curve,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_curve, auc,
    ConfusionMatrixDisplay,
)

# ── Couleurs cohérentes avec la présentation ──────────────────
C_MINE  = "#D85A30"
C_ROCK  = "#1D9E75"
C_BLUE  = "#378ADD"
C_AMBER = "#BA7517"

OUTDIR = "sonar_outputs"
os.makedirs(OUTDIR, exist_ok=True)

def savefig(name):
    path = os.path.join(OUTDIR, name)
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"      → sauvegardé : {path}")


# ══════════════════════════════════════════════════════════════
#  ÉTAPE 1 — CHARGEMENT DES DONNÉES
# ══════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════
#  ÉTAPE 1 — CHARGEMENT DES DONNÉES
# ══════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  ÉTAPE 1 — Chargement des données")
print("="*60)

# ✅ Définir le dossier du script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ✅ Chemin vers le fichier (car il est dans /data)
DATA_PATH = os.path.join(BASE_DIR, "data", "sonar_all-data.csv")

print(f"  Chemin utilisé : {DATA_PATH}")

# ✅ Vérification
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"❌ Fichier introuvable : {DATA_PATH}")

# ✅ Chargement
col_names = [f"F{i}" for i in range(1, 61)] + ["Label"]
df = pd.read_csv(DATA_PATH, header=None, names=col_names)
# ══════════════════════════════════════════════════════════════
#  ÉTAPE 2 — EXPLORATION (EDA)
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  ÉTAPE 2 — Exploration des données (EDA)")
print("="*60)

mines = df[df["Label"] == "M"].iloc[:, :-1]
rocks = df[df["Label"] == "R"].iloc[:, :-1]
mine_mean = mines.mean()
rock_mean = rocks.mean()

fig = plt.figure(figsize=(16, 12))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)
fig.suptitle("Sonar — Exploration des données (EDA)", fontsize=15, fontweight="bold", y=0.98)

# 2a — Distribution des classes
ax1 = fig.add_subplot(gs[0, 0])
counts = df["Label"].value_counts()
bars = ax1.bar(
    ["Rocher (R)", "Mine (M)"], counts[["R", "M"]].values,
    color=[C_ROCK, C_MINE], edgecolor="white", width=0.5, linewidth=1.5,
)
for bar, val in zip(bars, counts[["R", "M"]].values):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 1.5,
             str(val), ha="center", fontsize=12, fontweight="bold")
ax1.set_title("Distribution des classes", fontsize=12, pad=10)
ax1.set_ylabel("Nombre d'échantillons")
ax1.set_ylim(0, 135)
ax1.spines[["top", "right"]].set_visible(False)
ax1.tick_params(axis="x", length=0)

# 2b — Signal moyen par classe
ax2 = fig.add_subplot(gs[0, 1])
x = range(1, 61)
ax2.plot(x, mine_mean.values, label="Mine (M)",   color=C_MINE, linewidth=2.0, alpha=0.9)
ax2.plot(x, rock_mean.values, label="Rocher (R)", color=C_ROCK, linewidth=2.0, alpha=0.9)
ax2.fill_between(x, mine_mean.values, rock_mean.values, alpha=0.12, color=C_AMBER)
ax2.set_title("Signal moyen par classe", fontsize=12, pad=10)
ax2.set_xlabel("Bande de fréquence (F1 → F60)")
ax2.set_ylabel("Énergie moyenne")
ax2.legend(frameon=False)
ax2.spines[["top", "right"]].set_visible(False)
ax2.set_xlim(1, 60)
# Annoter la zone de divergence
ax2.axvspan(20, 40, alpha=0.08, color=C_AMBER)
ax2.text(30, ax2.get_ylim()[1]*0.92, "zone discriminante",
         ha="center", fontsize=8, color=C_AMBER)

# 2c — Histogramme F30
ax3 = fig.add_subplot(gs[1, 0])
ax3.hist(mines["F30"], bins=18, alpha=0.65, color=C_MINE, label="Mine",   edgecolor="white")
ax3.hist(rocks["F30"], bins=18, alpha=0.65, color=C_ROCK, label="Rocher", edgecolor="white")
ax3.set_title("Distribution de la feature F30", fontsize=12, pad=10)
ax3.set_xlabel("Valeur de F30")
ax3.set_ylabel("Fréquence")
ax3.legend(frameon=False)
ax3.spines[["top", "right"]].set_visible(False)

# 2d — Corrélation entre features (heatmap 60×60 trop dense → top 20)
ax4 = fig.add_subplot(gs[1, 1])
top20 = [f"F{i}" for i in range(1, 21)]
corr = df[top20].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, ax=ax4,
    cmap="RdYlGn", center=0, vmin=-1, vmax=1,
    linewidths=0.3, linecolor="white",
    cbar_kws={"shrink": 0.7, "label": "corrélation"},
    xticklabels=False, yticklabels=False,
)
ax4.set_title("Corrélations F1–F20 (triangle inférieur)", fontsize=12, pad=10)

savefig("01_eda.png")
print("  EDA terminée.")


# ══════════════════════════════════════════════════════════════
#  ÉTAPE 3 — PRÉTRAITEMENT
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  ÉTAPE 3 — Prétraitement")
print("="*60)

X     = df.iloc[:, :-1].values          # shape (208, 60)
y_raw = df["Label"].values

# 3a — Encodage des labels
le = LabelEncoder()
y  = le.fit_transform(y_raw)            # M→1, R→0
print(f"\n  Encodage : { {k: int(v) for k, v in zip(le.classes_, le.transform(le.classes_))} }")

# 3b — Normalisation (fit sur tout X ici pour simplicité ;
#      en production : fit sur X_train uniquement après le split)
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"  Après StandardScaler — moyenne : {X_scaled.mean():.4f}  std : {X_scaled.std():.4f}")

# 3c — Split stratifié 80 / 20
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Train : {X_train.shape[0]} échantillons  "
      f"(M={y_train.sum()}, R={len(y_train)-y_train.sum()})")
print(f"  Test  : {X_test.shape[0]}  échantillons  "
      f"(M={y_test.sum()}, R={len(y_test)-y_test.sum()})")


# ══════════════════════════════════════════════════════════════
#  ÉTAPE 4 — ENTRAÎNEMENT DES MODÈLES
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  ÉTAPE 4 — Entraînement des modèles")
print("="*60)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "KNN (k=5)":           KNeighborsClassifier(n_neighbors=5),
    "SVM (RBF)":           SVC(kernel="rbf", probability=True, random_state=42, C=1, gamma="scale"),
    "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
    "MLP Neural Net":      MLPClassifier(
                               hidden_layer_sizes=(128, 64, 32),
                               activation="relu", max_iter=800,
                               early_stopping=True, random_state=42,
                           ),
}

results = {}
print(f"\n  {'Modèle':<22}  {'Test':>6}  {'CV mean':>8}  {'CV std':>7}")
print("  " + "-"*50)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred   = model.predict(X_test)
    acc_test = accuracy_score(y_test, y_pred)
    cv_sc    = cross_val_score(model, X_scaled, y, cv=5, scoring="accuracy", n_jobs=-1)
    results[name] = {
        "model":    model,
        "accuracy": acc_test,
        "cv_mean":  cv_sc.mean(),
        "cv_std":   cv_sc.std(),
        "y_pred":   y_pred,
    }
    print(f"  {name:<22}  {acc_test:>6.3f}  {cv_sc.mean():>8.3f}  {cv_sc.std():>7.3f}")


# ══════════════════════════════════════════════════════════════
#  ÉTAPE 5 — ÉVALUATION DÉTAILLÉE
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  ÉTAPE 5 — Évaluation détaillée")
print("="*60)

best_name = max(results, key=lambda k: results[k]["accuracy"])
best      = results[best_name]
print(f"\n  Meilleur modèle (avant tuning) : {best_name}")
print(f"  Accuracy test                  : {best['accuracy']:.4f}")
print(f"\n  Rapport de classification :\n")
print(classification_report(
    y_test, best["y_pred"],
    target_names=["Rocher (R)", "Mine (M)"], digits=3,
))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Évaluation des modèles", fontsize=14, fontweight="bold")

# 5a — Comparaison accuracy test vs CV
ax = axes[0]
names_short = [n.split("(")[0].strip() for n in results]
test_vals   = [results[n]["accuracy"] for n in results]
cv_vals     = [results[n]["cv_mean"]  for n in results]
cv_stds     = [results[n]["cv_std"]   for n in results]
x_pos = np.arange(len(names_short))
ax.barh(x_pos + 0.18, test_vals, 0.32, label="Test",       color=C_MINE,  alpha=0.85)
ax.barh(x_pos - 0.18, cv_vals,   0.32, label="CV 5-fold",  color=C_BLUE,  alpha=0.85,
        xerr=cv_stds, error_kw=dict(elinewidth=0.8, capsize=3, ecolor="#555"))
ax.set_yticks(x_pos)
ax.set_yticklabels(names_short, fontsize=9)
ax.set_xlabel("Accuracy")
ax.set_xlim(0.6, 1.02)
ax.axvline(0.827, color=C_AMBER, linewidth=1, linestyle="--", alpha=0.7)
ax.text(0.829, 4.3, "référence KNN\n82.7%", fontsize=7, color=C_AMBER)
ax.set_title("Accuracy test vs CV 5-fold")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)

# 5b — Matrice de confusion du meilleur modèle
ax = axes[1]
cm = confusion_matrix(y_test, best["y_pred"])
disp = ConfusionMatrixDisplay(cm, display_labels=["Rocher (R)", "Mine (M)"])
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Matrice de confusion\n{best_name}", fontsize=10)
ax.tick_params(axis="x", rotation=15)

# 5c — Courbes ROC superposées
ax = axes[2]
for name, res in results.items():
    model = res["model"]
    prob  = (model.predict_proba(X_test)[:, 1]
             if hasattr(model, "predict_proba")
             else model.decision_function(X_test))
    fpr, tpr, _ = roc_curve(y_test, prob)
    roc_auc = auc(fpr, tpr)
    lw = 2.5 if name == best_name else 1.2
    ax.plot(fpr, tpr, linewidth=lw,
            label=f"{name.split('(')[0].strip()} (AUC={roc_auc:.2f})")
ax.plot([0, 1], [0, 1], "k--", linewidth=0.7)
ax.set_xlabel("Taux de faux positifs")
ax.set_ylabel("Taux de vrais positifs")
ax.set_title("Courbes ROC")
ax.legend(fontsize=7, frameon=False)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
savefig("02_evaluation.png")


# ══════════════════════════════════════════════════════════════
#  ÉTAPE 6 — OPTIMISATION (GridSearchCV)
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  ÉTAPE 6 — Optimisation par GridSearchCV")
print("="*60)

param_grid = {
    "C":      [0.1, 1, 10, 50, 100],
    "gamma":  ["scale", "auto", 0.01, 0.001],
    "kernel": ["rbf", "linear"],
}
print(f"\n  Grille : {len(param_grid['C'])} × {len(param_grid['gamma'])} × "
      f"{len(param_grid['kernel'])} = "
      f"{len(param_grid['C'])*len(param_grid['gamma'])*len(param_grid['kernel'])} "
      f"combinaisons × 5 folds")

grid_search = GridSearchCV(
    SVC(probability=True, random_state=42),
    param_grid, cv=5, scoring="accuracy",
    n_jobs=-1, verbose=0, return_train_score=True,
)
grid_search.fit(X_train, y_train)

best_svm     = grid_search.best_estimator_
y_pred_best  = best_svm.predict(X_test)
acc_best     = accuracy_score(y_test, y_pred_best)

print(f"\n  Meilleurs paramètres  : {grid_search.best_params_}")
print(f"  Meilleur score CV     : {grid_search.best_score_:.4f}")
print(f"  Accuracy test (tuned) : {acc_best:.4f}")
print(f"\n  Rapport (SVM optimisé) :\n")
print(classification_report(
    y_test, y_pred_best,
    target_names=["Rocher (R)", "Mine (M)"], digits=3,
))

# Courbe d'apprentissage sur le SVM optimisé
print("  Calcul de la courbe d'apprentissage...")
train_sizes, train_scores, val_scores = learning_curve(
    best_svm, X_scaled, y,
    train_sizes=np.linspace(0.15, 1.0, 10),
    cv=5, scoring="accuracy", n_jobs=-1,
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("GridSearchCV & courbe d'apprentissage — SVM optimisé",
             fontsize=13, fontweight="bold")

# 6a — Heatmap des scores CV (C vs gamma pour kernel=RBF)
ax = axes[0]
cv_results = pd.DataFrame(grid_search.cv_results_)
rbf_results = cv_results[cv_results["param_kernel"] == "rbf"].copy()
rbf_results["param_C"]     = rbf_results["param_C"].astype(float)
rbf_results["param_gamma"] = rbf_results["param_gamma"].astype(str)
pivot = rbf_results.pivot_table(
    index="param_C", columns="param_gamma", values="mean_test_score"
)
sns.heatmap(
    pivot, ax=ax, annot=True, fmt=".3f",
    cmap="YlGn", vmin=0.75, vmax=1.0,
    linewidths=0.5, linecolor="white",
    cbar_kws={"label": "CV accuracy"},
)
ax.set_title("Scores CV — SVM RBF (C × gamma)")
ax.set_xlabel("gamma")
ax.set_ylabel("C")
ax.tick_params(axis="x", rotation=20)

# 6b — Courbe d'apprentissage
ax = axes[1]
train_mean = train_scores.mean(axis=1)
train_std  = train_scores.std(axis=1)
val_mean   = val_scores.mean(axis=1)
val_std    = val_scores.std(axis=1)
ax.plot(train_sizes, train_mean, "o-", color=C_MINE, linewidth=2, label="Train")
ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                alpha=0.15, color=C_MINE)
ax.plot(train_sizes, val_mean, "s-", color=C_ROCK, linewidth=2, label="Validation (CV)")
ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                alpha=0.15, color=C_ROCK)
ax.set_xlabel("Taille du jeu d'entraînement")
ax.set_ylabel("Accuracy")
ax.set_title("Courbe d'apprentissage")
ax.set_ylim(0.6, 1.05)
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(alpha=0.3, linewidth=0.5)

plt.tight_layout()
savefig("03_gridsearch.png")


# ══════════════════════════════════════════════════════════════
#  ÉTAPE 7 — SAUVEGARDE & PRÉDICTION FINALE
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  ÉTAPE 7 — Sauvegarde & prédiction finale")
print("="*60)

model_path   = os.path.join(OUTDIR, "sonar_svm_model.pkl")
scaler_path  = os.path.join(OUTDIR, "sonar_scaler.pkl")
encoder_path = os.path.join(OUTDIR, "sonar_label_encoder.pkl")

joblib.dump(best_svm, model_path)
joblib.dump(scaler,   scaler_path)
joblib.dump(le,       encoder_path)
print(f"\n  Modèle sauvegardé   : {model_path}")
print(f"  Scaler sauvegardé   : {scaler_path}")
print(f"  Encodeur sauvegardé : {encoder_path}")


def predict_signal(raw_signal: list, verbose: bool = True) -> dict:
    """
    Prédit si un signal sonar brut correspond à une Mine ou un Rocher.

    Paramètres
    ----------
    raw_signal : list[float]
        60 valeurs entre 0.0 et 1.0 représentant l'énergie par bande.
    verbose : bool
        Affiche le résultat si True.

    Retourne
    --------
    dict avec les clés 'label', 'probability_mine', 'probability_rock'
    """
    if len(raw_signal) != 60:
        raise ValueError(f"Le signal doit contenir 60 valeurs, reçu {len(raw_signal)}.")

    model_   = joblib.load(model_path)
    scaler_  = joblib.load(scaler_path)
    encoder_ = joblib.load(encoder_path)

    x        = np.array(raw_signal, dtype=float).reshape(1, -1)
    x_scaled = scaler_.transform(x)
    pred     = model_.predict(x_scaled)[0]
    proba    = model_.predict_proba(x_scaled)[0]
    label    = encoder_.inverse_transform([pred])[0]

    prob_mine = proba[1] * 100
    prob_rock = proba[0] * 100

    if verbose:
        icon = "M" if label == "M" else "R"
        name = "Mine (M)" if label == "M" else "Rocher (R)"
        print(f"\n  [{icon}]  {name}  —  "
              f"mine={prob_mine:.1f}%  rocher={prob_rock:.1f}%")

    return {
        "label":            label,
        "probability_mine": prob_mine,
        "probability_rock": prob_rock,
    }


# Test sur 3 exemples du jeu de test
print(f"\n  Prédictions sur 3 exemples du jeu de test :\n")
for i in [0, 1, 5]:
    raw = scaler.inverse_transform(X_test[i].reshape(1, -1))[0].tolist()
    true_label = le.inverse_transform([y_test[i]])[0]
    result     = predict_signal(raw, verbose=False)
    status     = "OK" if result["label"] == true_label else "ERREUR"
    print(f"  Exemple #{i:2d}  vrai={true_label}  prédit={result['label']}  "
          f"mine={result['probability_mine']:.1f}%  "
          f"rocher={result['probability_rock']:.1f}%  [{status}]")


# ══════════════════════════════════════════════════════════════
#  RAPPORT FINAL
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  RAPPORT FINAL")
print("="*60)

print(f"""
  Dataset           : 208 échantillons · 60 features
  Split             : 166 train / 42 test (stratifié)
  Modèles testés    : {len(models)}
  Meilleur modèle   : SVM optimisé
  Paramètres        : {grid_search.best_params_}
  Accuracy test     : {acc_best:.4f}  ({acc_best*100:.1f}%)
  Score CV (5-fold) : {grid_search.best_score_:.4f}

  Fichiers générés dans ./{OUTDIR}/ :
    01_eda.png
    02_evaluation.png
    03_gridsearch.png
    sonar_svm_model.pkl
    sonar_scaler.pkl
    sonar_label_encoder.pkl

  Référence Gorman & Sejnowski (1988) :
    KNN               : 82.7%
    Réseau 12 unités  : 84.7% (angle-independent)
    Notre SVM optimisé: {acc_best*100:.1f}%
""")
print("="*60)
print("  Terminé avec succès !")
print("="*60 + "\n")
