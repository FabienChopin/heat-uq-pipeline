# Pistes de recherche

Bilan des résultats : [bilan.md](bilan.md).

✅ fait · 🔄 en cours · ❓ ouvert

```mermaid
flowchart LR
    root((heat-uq-pipeline))

    root --> D[Données]
    D --> D1["✅ 20k tirages MC, champ final"]
    D --> D2["❓ Snapshots en temps : sépareraient α de σ"]
    D --> D6["✅ Cas test : diffusion faible, √(αt) ≈ 0,08"]
    D --> D7["❓ Cas test plus diffusif / capteurs plus denses"]
    D --> D3["❓ Bruit de discrétisation dû au dt fixe"]
    D --> D4["❓ Conductivité hétérogène"]
    D --> D5["❓ Taille du jeu vs surapprentissage"]

    root --> S[Surrogate MLP]
    S --> S1["✅ Entraînement GPU"]
    S --> S2["✅ Réseaux à JTS 1e-3 … 1e-6"]
    S --> S6["❓ JTS 1e-7 : plus de données ?"]
    S --> S3["✅ Graines en parallèle (vmap) : inutile, le GPU est déjà saturé"]
    S --> S4["❓ Plancher de précision float32"]
    S --> S5["❓ Régularité : weight decay, courbure"]
    S --> S7["❓ Sortie en base réduite : POD + MLP"]
    S --> S8["❓ Décodeur convolutif, DeepONet, FNO"]
    S --> S9["❓ Recherche d'hyperparamètres : aléatoire, bayésienne, ASHA"]
    S --> S10["❓ Lois d'échelle : extrapoler depuis des petits modèles"]
    S --> S11["✅ Entraînement au plateau : 2×128 à 5,9e-5"]
    S --> S12["❓ Factoriser T = A·f(α, x0, y0, σ)"]
    S --> S13["❓ Sortie positive (softplus)"]

    root --> J[Critère JTS]
    J --> J1["✅ JTS ≥ max(J_train, J_val)"]
    J --> J2["❓ Borne : JTS + IC Monte Carlo"]
    J --> J3["❓ Sélection parmi K : Bonferroni"]
    J --> J4["❓ Sélection adaptative (reusable holdout)"]
    J --> J5["❓ IC asymptotique (TCL) vs Hoeffding"]
    J --> J6["❓ Note méthodologique / publication"]

    root --> G[Dérivées du surrogate]
    G --> G1["✅ Écart train/val ≠ erreur sur dérivées"]
    G --> G2["✅ Grille paire/impaire : aliasing"]
    G --> G3["❓ ‖e'‖ ≤ J^¼ √‖e''‖ : contrôler e''"]
    G --> G4["❓ Différences finies sur le vrai code"]

    root --> C[Calibration bayésienne]
    C --> C1["✅ JTS cible vs σ_obs² : la règle des 10 % ne suffit pas"]
    C --> C2["✅ NUTS (NumPyro), solveur et surrogates"]
    C --> C6["✅ Reparam. P = A·σ² : 0 divergence"]
    C --> C3["❓ Erreur du surrogate dans la vraisemblance"]
    C --> C4["✅ Erreur locale là où est le posterior"]
    C --> C5["✅ Vérification : posterior → vrai code"]
    C --> C7["❓ Plusieurs θ_true et bruits : couverture"]

    S2 --> C1
    J2 --> C1
    S5 --> G3
    S7 --> S3
    G3 --> C2
    D5 --> S2
    C6 --> S12
    D6 --> D2
    D6 --> D7
    C4 --> C3
```

## Données

- **Snapshots en temps** : on ne stocke que le champ à `t_end`. Calibrer sur une série temporelle demanderait de stocker plusieurs instants. L'élargissement √(σ² + 2αt) au cours du temps séparerait α de σ.
- **Cas test actuel** : √(α·t_end) ≈ 0,08, temps de diffusion du domaine ≈ 8 t_end ; 24 capteurs sur 81 voient un signal au-dessus du bruit.
- **Bruit de discrétisation** : `dt` est fixé pour toute l'étude, donc l'erreur numérique varie avec `alpha` (voir le README). Il faudrait la comparer au JTS visé : inutile de viser un JTS plus petit que l'erreur du solveur.
- **Taille du jeu** : à 16k, l'écart train/val passe de 2 % (JTS 1e-4) à x2,3 (JTS 1,3e-6) ; l'écart seul dépasse déjà 1e-7.
- **Seuil de taille** : à partir de quelle taille de réseau le JTS cesse de descendre pour n_train = 16k, et comment ce seuil bouge avec n_train.

## Surrogate MLP

- **Entraînement au plateau** : learning rate divisé par 2 après 1 000 epochs sans record du MSE train, arrêt après 3 000 epochs sans record du JTS. Un 2×128 atteint 5,9e-5 (graine 0 : 71 500 epochs, 64 min) et 6,4e-5 (graine 1 : 116 000 epochs, 101 min), contre 1,4e-3 en 200 epochs avec un cosinus.
- **Règle d'amélioration** : tout record, même minuscule, remet les compteurs à zéro. Un seuil relatif (par exemple 0,1 %) raccourcirait fortement les runs.
- **Couche de sortie** : la couche dense vers 10 201 pixels domine le coût et sature le GPU dès un petit réseau.
  - *POD + MLP* : prédire les coefficients de quelques dizaines de modes POD (SVD des champs d'entraînement) au lieu des 10 201 valeurs. Le réseau est plus petit et plus rapide, et la sortie est lisse par construction. L'erreur de troncature POD fixe un plancher au JTS.
  - *Décodeur convolutif* : exploite la structure spatiale du champ.
  - *Opérateurs neuronaux* : DeepONet (Lu et al. 2021), FNO (Li et al. 2021).
- **Choix d'architecture dans l'industrie** :
  - on part d'architectures connues et on choisit à la loss de validation, avec un jeu de test évalué une seule fois ;
  - recherche aléatoire (Bergstra & Bengio 2012), optimisation bayésienne (Vizier, Optuna), arrêt précoce des mauvais essais (Hyperband, ASHA), Population-Based Training ;
  - pour les très gros modèles : lois d'échelle (Kaplan et al. 2020, Hoffmann et al. 2022) ;
  - recherche automatique d'architecture (NAS) : coûteuse, de moins en moins utilisée.

## Critère JTS

`JTS = |J_train − J_val| + J_val ≥ max(J_train, J_val)`

- **Borne probabiliste** : J_vrai ≤ JTS + z·σ/√n_val, où σ est l'écart-type de l'erreur d'un échantillon à l'autre.
- **Choisir parmi K réseaux** : prendre z au niveau α/K (Bonferroni). La borne reste valable pour le réseau retenu, sans jeu de test.
- **Limites** :
  - Bonferroni suppose des candidats fixés à l'avance. Une recherche guidée par la validation relève de l'« adaptive data analysis » (Dwork et al., *Science* 2015).
  - L'IC en σ/√n est asymptotique. Une borne exacte passe par Hoeffding, avec une erreur bornée.
- **Références** : Langford, *Tutorial on Practical Prediction Theory for Classification*, JMLR 2005 (test set bound).
- **Publication** : plutôt un paragraphe de méthode dans un papier sur la chaîne surrogate + calibration qu'une contribution à part entière.

## Dérivées du surrogate

- **Pas de lien garanti** : JTS → 0 n'implique pas que l'erreur sur les dérivées → 0. Contre-exemple : e = ε sin(θ/ε²).
- **Choix des points** : aucun placement des points ne suffit, à cause de l'aliasing (e = A sin(πθ/h) s'annule sur toute la grille).
- **Ce qui marche** : ‖e'‖ ≤ J^¼ √‖e''‖ (Gagliardo–Nirenberg). Il faut donc contrôler la courbure de l'erreur.
- **Pour HMC, la question disparaît** : HMC échantillonne le posterior du surrogate avec le gradient exact du réseau, donc seule l'erreur sur les valeurs compte. La régularité joue seulement sur l'efficacité de NUTS (divergences).

## Calibration bayésienne

- **JTS cible** : viser à peu près J_vrai ≲ 0,1 σ_obs². C'est une règle empirique, à vérifier.
- **Erreur du surrogate** : l'ajouter au bruit dans la vraisemblance, σ² = σ_obs² + J.
- **Erreur structurée** : l'erreur du réseau est corrélée dans l'espace. Un MSE petit ne garantit pas l'absence de biais sur le posterior.
- **Vérification finale** : passer les échantillons du posterior dans le vrai code (déjà fait avec succès sur un cas à 64 paramètres).
- **Résultats** (détails dans [bilan.md](bilan.md)) :
  - le posterior a une crête amplitude/σ ; tirer P = A·σ² supprime les divergences et divise le temps par 2 ;
  - `jts_1e-6` reproduit le solveur (≤ 0,07 écart-type), 11 fois plus vite ;
  - `jts_1e-3` est décalé de 2 écarts-types, avec des diagnostics NUTS parfaits : son erreur aux capteurs vaut 0,31 σ_obs, en grands lobes de même signe ;
  - les marginales de A et σ touchent les bornes du prior.
- **Factoriser l'amplitude** : T est linéaire en A, donc T = A·f(α, x0, y0, σ). Le réseau n'apprend que f et A reste un paramètre calibré, multiplié exactement. L'erreur restante porte sur σ, qui intervient aussi dans la crête P = A·σ².
