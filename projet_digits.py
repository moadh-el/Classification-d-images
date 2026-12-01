import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

from optimisation import GradientDescent

# Fixer la graine aléatoire pour la reproductibilité des résultats
np.random.seed(42)


# ==============================================================================
# FONCTIONS MATHÉMATIQUES DU MODÈLE LOGISTIQUE MULTI-CLASSES (Chapitre 5)
# ==============================================================================
def softmax(Z):
    """Fonction softmax (Déf. 2.4) stabilisée numériquement."""
    Z_shift = Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(Z_shift)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)


def add_bias(X):
    """Ajoute une colonne de 1 en première position : x^i = (1, x_1^i, ..., x_p^i)."""
    return np.hstack((np.ones((X.shape[0], 1)), X))


def cross_entropy_loss(Theta, data):
    """Entropie croisée moyenne (pour comparer train et test sur la même échelle)."""
    X_b = data[:, :65]
    Y = data[:, 65:]
    G = softmax(X_b @ Theta.T)
    eps = 1e-15
    return -np.sum(Y * np.log(np.clip(G, eps, 1.0))) / len(X_b)


def gradient_ce(Theta, batch):
    """
    Gradient de l'entropie croisée (Chapitre 5, Proposition 4.2) :
    grad E(Theta) = sum_{i in batch} (g_Theta(x^i) - y_i) * ^t(x^i)
    """
    X_b = batch[:, :65]
    Y_b = batch[:, 65:]
    G_b = softmax(X_b @ Theta.T)
    return (G_b - Y_b).T @ X_b


def predict_proba(Theta, X_b):
    """Retourne la matrice des probabilités P(Y=c | X=x^i) de taille (N, 10)."""
    return softmax(X_b @ Theta.T)


def predict(Theta, X_b):
    """Règle de décision (Chapitre 5, Déf. 4.2) : argmax_c (^t theta^c x^i)."""
    return np.argmax(X_b @ Theta.T, axis=1)


# ==============================================================================
# PRÉPARATION DES DONNÉES (Chapitre 3 & TD5)
# ==============================================================================
digits = load_digits()
X, y = digits.data, digits.target  # 1797 images, 64 pixels (valeurs 0 à 16)
C = 10

# Découpage 80% entraînement / 20% test stratifié
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardisation (fit uniquement sur le train)
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.transform(X_test)

# Matrices augmentées du biais (N, 65) et encodage one-hot (N, 10)
X_train_b = add_bias(X_train_norm)
X_test_b = add_bias(X_test_norm)
Y_train_oh = np.eye(C)[y_train]
Y_test_oh = np.eye(C)[y_test]

data_train = np.hstack((X_train_b, Y_train_oh))
data_test = np.hstack((X_test_b, Y_test_oh))


# ==============================================================================
# ÉTAPE 1 : IMPLÉMENTATION FROM SCRATCH & COURBES D'APPRENTISSAGE
# ==============================================================================
print("=== ÉTAPE 1 : ENTRAÎNEMENT DU MODÈLE FROM SCRATCH ===")
Theta_init = np.zeros((C, 65))

t0 = time.time()
gd_main = GradientDescent(
    gradient=gradient_ce,
    learning_rate=0.01,
    max_iterations=250,
    epsilon=1e-4,
    batch_size=32,
    momentum=0.5,
    loss_fn=cross_entropy_loss,
)
Theta_opt = gd_main.descent(Theta_init, data=data_train.copy(), val_data=data_test)
t_scratch = time.time() - t0

y_pred_train = predict(Theta_opt, X_train_b)
y_pred_test = predict(Theta_opt, X_test_b)

acc_train_scratch = accuracy_score(y_train, y_pred_train)
acc_test_scratch = accuracy_score(y_test, y_pred_test)

print(f"Temps d'entraînement : {t_scratch:.3f} s (époques : {gd_main.num_iterations})")
print(f"Accuracy Train (From Scratch) : {acc_train_scratch:.4f}")
print(f"Accuracy Test  (From Scratch) : {acc_test_scratch:.4f}\n")

# Figure 1 : Évolution de l'entropie croisée Train vs Test (Chapitre 3, Fig. 3)
losses = np.array(gd_main.loss_history)
plt.figure(figsize=(7, 4.5))
plt.plot(losses[:, 0], label="Erreur d'entraînement ($\\mathcal{E}_{train}$)", linewidth=2)
plt.plot(losses[:, 1], label="Erreur de test ($\\mathcal{E}_{test}$)", linewidth=2, linestyle="--")
plt.xlabel("Époques")
plt.ylabel("Entropie croisée moyenne")
plt.title("Convergence et généralisation (Mini-batch $K=32$, moment $\\mu=0.5$)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fig1_courbe_convergence.png", dpi=200)
plt.close()


# ==============================================================================
# ÉTAPE 2 : COMPARAISON AVEC SCIKIT-LEARN
# ==============================================================================
print("=== ÉTAPE 2 : COMPARAISON AVEC SCIKIT-LEARN ===")
t0 = time.time()
clf_sk = LogisticRegression(penalty=None, max_iter=1000, random_state=42)
clf_sk.fit(X_train_norm, y_train)
t_sk = time.time() - t0

y_pred_sk_train = clf_sk.predict(X_train_norm)
y_pred_sk_test = clf_sk.predict(X_test_norm)

print(f"Temps d'entraînement : {t_sk:.3f} s")
print(f"Accuracy Train (Scikit-Learn) : {accuracy_score(y_train, y_pred_sk_train):.4f}")
print(f"Accuracy Test  (Scikit-Learn) : {accuracy_score(y_test, y_pred_sk_test):.4f}")
print("\nRapport de classification (jeu de test - From Scratch) :")
print(classification_report(y_test, y_pred_test))


# ==============================================================================
# ÉTAPE 3 : ANALYSE DES HYPERPARAMÈTRES, POIDS APPRIS ET ERREURS
# ==============================================================================
print("=== ÉTAPE 3 : ANALYSE DES VARIANTES DE DESCENTE ET NORMALISATION ===")

# 3a. Comparaison Classique vs Mini-batch vs Stochastique vs Moment (Chapitre 1)
configs = [
    ("Classique (K=N, lr=0.001)", dict(batch_size=len(data_train), learning_rate=0.001, momentum=0.0)),
    ("Mini-batch (K=32, lr=0.01)", dict(batch_size=32, learning_rate=0.01, momentum=0.0)),
    ("Mini-batch + Moment (mu=0.5)", dict(batch_size=32, learning_rate=0.01, momentum=0.5)),
    ("Stochastique (K=1, lr=0.01)", dict(batch_size=1, learning_rate=0.01, momentum=0.0)),
]

plt.figure(figsize=(8, 4.5))
for label, params in configs:
    gd_exp = GradientDescent(
        gradient=gradient_ce,
        max_iterations=150,
        epsilon=1e-5,
        loss_fn=cross_entropy_loss,
        **params,
    )
    Theta_exp = gd_exp.descent(np.zeros((C, 65)), data=data_train.copy())
    acc = accuracy_score(y_test, predict(Theta_exp, X_test_b))
    print(f"  {label:<32} -> Accuracy Test = {acc:.4f}")
    plt.plot(gd_exp.loss_history, label=f"{label} (acc={acc:.3f})", linewidth=1.8)

plt.xlabel("Époques")
plt.ylabel("Entropie croisée (Train)")
plt.title("Comparaison des variantes de descente de gradient (Chapitre 1)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fig2_comparaison_descentes.png", dpi=200)
plt.close()

# 3b. Effet de la normalisation (Chapitre 3, Section 1)
X_train_raw_b = add_bias(X_train)
X_test_raw_b = add_bias(X_test)
data_train_raw = np.hstack((X_train_raw_b, Y_train_oh))

gd_raw = GradientDescent(gradient=gradient_ce, learning_rate=0.01, max_iterations=150, batch_size=32)
Theta_raw = gd_raw.descent(np.zeros((C, 65)), data=data_train_raw.copy())
print(f"  Sans normalisation (données brutes) -> Accuracy Test = {accuracy_score(y_test, predict(Theta_raw, X_test_raw_b)):.4f}\n")

# 3c. Visualisation des coefficients appris (poids 8x8 de chaque classe)
fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
vmax = np.max(np.abs(Theta_opt[:, 1:]))
for c, ax in enumerate(axes.flat):
    poids_image = Theta_opt[c, 1:].reshape(8, 8)
    im = ax.imshow(poids_image, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_title(f"Classe {c}")
    ax.axis("off")
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="Valeur du poids $\\theta_j^c$")
plt.suptitle("Interprétation des coefficients appris par classe (sans le biais)", y=1.02)
plt.savefig("fig3_poids_classes.png", dpi=200, bbox_inches="tight")
plt.close()

# 3d. Matrice de confusion et analyse des erreurs
fig, ax = plt.subplots(figsize=(6.5, 5.5))
cm = confusion_matrix(y_test, y_pred_test)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=digits.target_names)
disp.plot(ax=ax, cmap="Blues", colorbar=False)
plt.title("Matrice de confusion (Jeu de test - From Scratch)")
plt.tight_layout()
plt.savefig("fig4_matrice_confusion.png", dpi=200)
plt.close()

# Affichage des 5 premières erreurs avec leurs probabilités softmax
erreurs_idx = np.where(y_pred_test != y_test)[0]
probas_test = predict_proba(Theta_opt, X_test_b)

fig, axes = plt.subplots(1, min(5, len(erreurs_idx)), figsize=(10, 2.8))
for ax, idx in zip(axes, erreurs_idx[:5]):
    ax.imshow(X_test[idx].reshape(8, 8), cmap="gray_r")
    vrai = y_test[idx]
    pred = y_pred_test[idx]
    p_pred = probas_test[idx, pred]
    p_vrai = probas_test[idx, vrai]
    ax.set_title(f"Vrai: {vrai} ({p_vrai:.2f})\nPrédit: {pred} ({p_pred:.2f})", fontsize=9)
    ax.axis("off")
plt.suptitle("Exemples d'erreurs de classification et probabilités softmax associées", y=1.05)
plt.tight_layout()
plt.savefig("fig5_analyse_erreurs.png", dpi=200, bbox_inches="tight")
plt.close()


# ==============================================================================
# ÉTAPE 4 (COMPLÉMENT) : RÉGULARISATION RIDGE & PERCEPTRON MULTICOUCHE
# ==============================================================================
print("=== ÉTAPE 4 : COMPLÉMENTS (RIDGE & PERCEPTRON MULTICOUCHE) ===")

# 4a. Régularisation Ridge (Chapitre 3, Déf. 4.1) : E_reg(Theta) = E(Theta) + lambda * ||Theta||^2
for lam in [0.0, 0.01, 0.1, 1.0]:
    def gradient_ce_ridge(Theta, batch, l=lam):
        # On ne pénalise pas le biais (colonne 0)
        reg = 2 * l * Theta
        reg[:, 0] = 0.0
        return gradient_ce(Theta, batch) + reg

    gd_ridge = GradientDescent(gradient=gradient_ce_ridge, learning_rate=0.01, max_iterations=250, batch_size=32, momentum=0.5)
    Theta_r = gd_ridge.descent(np.zeros((C, 65)), data=data_train.copy())
    acc_tr = accuracy_score(y_train, predict(Theta_r, X_train_b))
    acc_te = accuracy_score(y_test, predict(Theta_r, X_test_b))
    print(f"  Ridge lambda={lam:<4} -> Train Acc = {acc_tr:.4f} | Test Acc = {acc_te:.4f} | Norme ||Theta|| = {np.linalg.norm(Theta_r):.2f}")

# 4b. Comparaison avec un Perceptron Multicouche (Chapitre 6)
mlp = MLPClassifier(hidden_layer_sizes=(64,), activation="relu", max_iter=500, random_state=42)
mlp.fit(X_train_norm, y_train)
print(f"  Perceptron Multicouche (1 couche cachée 64 neurones ReLU) -> Test Acc = {mlp.score(X_test_norm, y_test):.4f}")





# ==============================================================================
# DÉMONSTRATION : PRÉDICTION SUR 10 IMAGES ALÉATOIRES DU JEU DE TEST (1 PAGE)
# ==============================================================================
rng = np.random.default_rng()
indices_alea = rng.choice(len(X_test), size=10, replace=False)

print("\n=== DÉMONSTRATION SUR 10 IMAGES ALÉATOIRES ===")
print(f"{'N°':<4} | {'Index Test':<10} | {'Vrai':<6} | {'Prédit':<6} | {'Confiance':<10} | {'Résultat'}")
print("-" * 62)

# Grille 5 lignes x 4 colonnes (2 paires [Image + Graphique] par ligne sur une seule page)
fig, axes = plt.subplots(
    5, 4, figsize=(16, 11), gridspec_kw={"width_ratios": [1, 2.4, 1, 2.4]}
)

for k, idx in enumerate(indices_alea):
    row = k % 5
    col_img = (k // 5) * 2
    col_bar = col_img + 1

    ax_img = axes[row, col_img]
    ax_bar = axes[row, col_bar]

    image_brut = X_test[idx].reshape(8, 8)
    x_vecteur_b = X_test_b[idx : idx + 1]
    vrai_chiffre = y_test[idx]

    # Calcul des probabilités softmax et de la classe prédite (Chapitre 5)
    probas = predict_proba(Theta_opt, x_vecteur_b)[0]
    chiffre_devine = predict(Theta_opt, x_vecteur_b)[0]
    confiance = probas[chiffre_devine] * 100
    est_correct = chiffre_devine == vrai_chiffre

    # Affichage ligne par ligne dans le terminal
    statut = "OK" if est_correct else "ERREUR"
    print(
        f"{k+1:<4} | {idx:<10} | {vrai_chiffre:<6} | {chiffre_devine:<6} | {confiance:>7.2f} % | {statut}"
    )

    # 1. Affichage de l'image 8x8
    ax_img.imshow(image_brut, cmap="gray_r")
    couleur = "green" if est_correct else "red"
    ax_img.set_title(
        f"Prédit : {chiffre_devine} | Vrai : {vrai_chiffre}",
        color=couleur,
        fontsize=10,
        fontweight="bold",
    )
    ax_img.axis("off")

    # 2. Diagramme des probabilités softmax par classe (0 à 9)
    couleurs_barres = [
        ("tab:green" if est_correct else "tab:red") if c == chiffre_devine else "steelblue"
        for c in range(C)
    ]
    ax_bar.bar(range(C), probas, color=couleurs_barres)
    ax_bar.set_xticks(range(C))
    ax_bar.set_ylim(0, 1.18)
    ax_bar.tick_params(axis="both", labelsize=8)
    ax_bar.grid(axis="y", alpha=0.3)

    # Affichage du pourcentage au-dessus de la barre prédite
    ax_bar.text(
        chiffre_devine,
        min(probas[chiffre_devine] + 0.04, 1.02),
        f"{confiance:.1f}%",
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        color=couleur,
    )

    if row == 4:
        ax_bar.set_xlabel("Classe (0 à 9)", fontsize=9)
    if col_bar == 1:
        ax_bar.set_ylabel("Probabilité", fontsize=8)

plt.suptitle(
    "Démonstration : prédiction sur 10 images aléatoires du jeu de test",
    fontsize=14,
    fontweight="bold",
    y=0.99,
)
plt.tight_layout(rect=[0, 0, 1, 0.97], h_pad=1.2, w_pad=0.8)
plt.savefig("fig6_demo_10_predictions.png", dpi=200)
plt.show()






# ==============================================================================
# ANALYSE COMPLÈTE : PRÉDICTION SUR TOUTE LA DATA (1 797 IMAGES) PAR CHIFFRE
# ==============================================================================
# Standardisation avec le scaler appris sur le train + ajout du biais
X_all_norm = scaler.transform(X)
X_all_b = add_bias(X_all_norm)
y_pred_all = predict(Theta_opt, X_all_b)

acc_globale = accuracy_score(y, y_pred_all)
total_reussites = np.sum(y_pred_all == y)
total_echecs = len(y) - total_reussites

print("\n=== ANALYSE DES PRÉDICTIONS SUR TOUTE LA DATA (1 797 IMAGES) ===")
print(f"Bilan global : {total_reussites} réussites / {total_echecs} échecs (Accuracy = {acc_globale*100:.2f} %)\n")
print(f"{'Chiffre':<8} | {'Total':<6} | {'Réussites':<10} | {'Échecs':<7} | {'Réussite (%)':<13} | {'Confusion principale'}")
print("-" * 76)

chiffres = np.arange(C)
reussites_par_chiffre = []
echecs_par_chiffre = []

for c in chiffres:
    mask_c = (y == c)
    total_c = int(np.sum(mask_c))
    reussites_c = int(np.sum(y_pred_all[mask_c] == c))
    echecs_c = total_c - reussites_c
    taux_c = (reussites_c / total_c) * 100

    reussites_par_chiffre.append(reussites_c)
    echecs_par_chiffre.append(echecs_c)

    # Identification du chiffre le plus souvent prédit à tort à la place de c
    if echecs_c > 0:
        erreurs_preds = y_pred_all[mask_c & (y_pred_all != c)]
        vals, counts = np.unique(erreurs_preds, return_counts=True)
        idx_max = np.argmax(counts)
        confusion_str = f"confondu avec {vals[idx_max]} ({counts[idx_max]} fois)"
    else:
        confusion_str = "Aucune erreur"

    print(
        f"{c:<8} | {total_c:<6} | {reussites_c:<10} | {echecs_c:<7} | {taux_c:>10.2f} % | {confusion_str}"
    )

# Graphique récapitulatif (barres empilées Réussites / Échecs par chiffre)
fig, ax = plt.subplots(figsize=(10, 5))

bars_ok = ax.bar(chiffres, reussites_par_chiffre, label="Réussites", color="tab:green", alpha=0.88)
bars_err = ax.bar(
    chiffres,
    echecs_par_chiffre,
    bottom=reussites_par_chiffre,
    label="Échecs",
    color="tab:red",
    alpha=0.88,
)

for c in chiffres:
    ok = reussites_par_chiffre[c]
    err = echecs_par_chiffre[c]
    tot = ok + err
    # Nombre de réussites au centre de la barre verte
    ax.text(c, ok / 2, f"{ok}", ha="center", va="center", color="white", fontweight="bold", fontsize=10)
    # Nombre d'échecs au-dessus de la barre si > 0
    if err > 0:
        ax.text(c, tot + 2, f"-{err}", ha="center", va="bottom", color="tab:red", fontweight="bold", fontsize=10)

ax.set_xticks(chiffres)
ax.set_ylim(0, max(np.array(reussites_par_chiffre) + np.array(echecs_par_chiffre)) + 18)
ax.set_xlabel("Chiffre réel (0 à 9)", fontsize=11)
ax.set_ylabel("Nombre d'images", fontsize=11)
ax.set_title(
    f"Bilan des prédictions par chiffre sur l'ensemble du dataset ({len(y)} images — {acc_globale*100:.2f} % de réussite)",
    fontsize=12,
    fontweight="bold",
)
ax.legend(loc="upper right")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("fig7_analyse_par_chiffre.png", dpi=200)
plt.show()