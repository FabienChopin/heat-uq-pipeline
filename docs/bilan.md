# Bilan : surrogate MLP et calibration bayésienne

Branches `mlp-surrogate` puis `bayesian-calibration` (décembre 2026). Carte des pistes : [pistes.md](pistes.md).

## En bref

- Des MLP JAX sur GPU apprennent le champ final (101 × 101) à partir des 5 paramètres, jusqu'à un JTS de 1,3e-6 (unités normalisées).
- NUTS (NumPyro) calibre les 5 paramètres sur des données synthétiques, avec le solveur et avec trois surrogates.
- Le surrogate à JTS 1,3e-6 reproduit le posterior du solveur (écarts ≤ 0,07 écart-type) en 65 s au lieu de 736 s.
- Le surrogate à JTS 1,4e-3 donne un posterior faux de 2 écarts-types, avec des diagnostics NUTS parfaits.
- Le cas test actuel diffuse peu : un seul instantané identifie bien la position de la source, beaucoup moins α, A et σ séparément.

## 1. Surrogate MLP

| Réseau | Entraînement | JTS (normalisé) |
|---|---|---|
| `jts_1e-3` : 2×128 | 200 epochs, cosinus | 1,4e-3 |
| `jts_1e-4` : 3×256 | 350 epochs | 1,0e-4 |
| `jts_1e-5` : 3×512 | 800 epochs | 1,4e-5 |
| `jts_1e-6` : 4×1024 | 4 000 epochs, lr 5e-4 | 1,3e-6 |
| `2x128_seed0` | au plateau, 71 500 epochs (64 min) | 5,9e-5 |
| `2x128_seed1` | au plateau, 116 000 epochs (101 min) | 6,4e-5 |

- **Critère** : `JTS = |MSE train − MSE val| + MSE val`, sur un découpage train/validation de 16k/4k.
- **Entraînement au plateau** : lr divisé par 2 après 1 000 epochs sans record du MSE train, arrêt après 3 000 epochs sans record du JTS. Un 2×128 passe de 1,4e-3 à 5,9e-5.
- **JTS 1e-7** : non atteint. À 16k échantillons, l'écart train/val atteint déjà ≈ 5e-7 pour `jts_1e-6`.

## 2. Calibration NUTS

**Cas test** : θ_true = (α 0,012 ; A 6 ; x0 0,45 ; y0 0,55 ; σ 0,05), champ à t_end = 0,5 sur 81 capteurs (grille 9 × 9), bruit gaussien σ_obs = 0,01, prior uniforme sur les bornes du jeu de données. 4 chaînes, 500 warmup + 1 000 tirages.

**Reparamétrisation** : le posterior suit une crête amplitude/σ (corrélation −0,99). Les données fixent la puissance P = A·σ² à 1,3 % près. NUTS tire désormais P, puis σ sachant P, avec le jacobien qui garde le prior inchangé.

| Solveur | sans reparam. | avec |
|---|---|---|
| divergences | 111 | 0 |
| r̂ max | 1,04 | 1,002 |
| durée | 27 min | 12 min |

**Surrogates** : décalage de la moyenne a posteriori par rapport au solveur, en écarts-types du posterior du solveur. Erreur du surrogate mesurée en repassant 200 échantillons de son posterior dans le solveur.

| Surrogate | JTS | α | A | x0 | y0 | σ | RMSE capteurs / σ_obs (médiane) |
|---|---|---|---|---|---|---|---|
| `jts_1e-6` | 1,3e-6 | −0,01 | −0,02 | 0,02 | 0,07 | 0,02 | 0,006 |
| `2x128_seed0` | 5,9e-5 | 0,30 | 0,31 | −0,14 | 0,05 | −0,33 | 0,07 |
| `jts_1e-3` | 1,4e-3 | **−2,06** | **−1,67** | −0,16 | 0,59 | **2,02** | 0,31 |

![Marginales a posteriori](figures/calibration_power.png)

**Pourquoi `jts_1e-3` se trompe** : son erreur reste sous σ_obs à chaque capteur, mais elle forme de grands lobes de même signe qui couvrent beaucoup de capteurs. Sur 81 capteurs, le biais du χ² est d'environ 81 × 0,31² ≈ 8 : de quoi déplacer un posterior étroit le long de la crête. L'erreur de `2x128` est lisse et concentrée au pic de la source.

![Champs MLP et solveur sur des échantillons a posteriori](figures/posterior_fields.png)

## 3. Le cas test

![T à t = 0, 0,25, 0,5](figures/snapshots.png)

- **Diffusion faible** : √(α·t_end) ≈ 0,08 pour un domaine de 1. Le temps de diffusion du domaine, 1/(2π²α) ≈ 4,2, vaut 8 fois t_end. Le profil final n'est guère plus large que la source (√(σ² + 2αt) ≈ 0,12 contre σ = 0,05).
- **Signal localisé** : 24 capteurs sur 81 voient T > σ_obs.
- **Identifiabilité** (écart-type a posteriori / largeur du prior) : x0 et y0 0,002, α 0,09, σ 0,09, A 0,16. α, A et σ sont corrélés deux à deux à 0,95 ou plus (α–A 0,95, α–σ −0,96, A–σ −0,99).
- **Posterior tronqué par le prior** : la marginale de A s'arrête sur la borne A = 10 ; le long de la crête, cette borne coupe aussi σ vers 0,04 (sa borne propre est 0,03). Sur cette crête, le prior décide.

## 4. Limites

- **Une seule réalisation du bruit** et un seul θ_true : les décalages mesurés ne sont pas des moyennes.
- **Règle « erreur du surrogate ≤ 10 % du bruit »** : insuffisante sur les directions mal identifiées. `jts_1e-3` la respecte presque (0,31) et biaise le posterior de 2 écarts-types.
- **Les diagnostics NUTS** (divergences, r̂) ne détectent pas le biais d'un surrogate : `jts_1e-3` a 0 divergence et r̂ = 1,003.
- **Erreur du surrogate absente de la vraisemblance** : le posterior d'un surrogate est celui d'un modèle supposé exact.
- **Queues du champ** : sous T ≈ 1e-3, les MLP donnent des valeurs négatives (11 à 22 % des pixels). C'est sans effet sur la vraisemblance, avec un bruit additif de 0,01.
- **`dt` fixe** pour toute l'étude : l'erreur de discrétisation varie avec α (voir le README).

## 5. Suites proposées

1. **Factoriser l'amplitude** : T est exactement linéaire en A. Le surrogate devient A·f_NN(α, x0, y0, σ) : A reste calibré, mais sa dépendance est exacte et le réseau n'a plus que 4 entrées. L'erreur restante porte sur σ, qui fait aussi partie de la crête P = A·σ² : cela ne corrige pas seul le biais de `jts_1e-3`.
2. **Cas test plus informatif** : plusieurs instants aux capteurs (sépare α de σ via l'élargissement), ou une diffusion plus marquée.
3. **Erreur du surrogate dans la vraisemblance** : σ² = σ_obs² + J, ou une covariance spatiale de l'erreur.
4. **Répéter la calibration** sur plusieurs θ_true et réalisations du bruit pour mesurer la couverture des intervalles.
