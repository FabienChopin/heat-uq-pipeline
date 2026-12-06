# Pistes de recherche

✅ fait · 🔄 en cours · ❓ ouvert

```mermaid
flowchart LR
    root((heat-uq-pipeline))

    root --> D[Données]
    D --> D1["✅ 20k tirages MC, champ final"]
    D --> D2["❓ Snapshots en temps"]
    D --> D3["❓ Bruit de discrétisation dû au dt fixe"]
    D --> D4["❓ Conductivité hétérogène"]
    D --> D5["❓ Taille du jeu vs surapprentissage"]

    root --> S[Surrogate MLP]
    S --> S1["✅ Entraînement GPU"]
    S --> S2["✅ Réseaux à JTS 1e-3 … 1e-6"]
    S --> S6["❓ JTS 1e-7 : plus de données ?"]
    S --> S3["❓ Plusieurs MLP en parallèle (vmap)"]
    S --> S4["❓ Plancher de précision float32"]
    S --> S5["❓ Régularité : weight decay, courbure"]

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
    C --> C1["❓ JTS cible vs bruit de mesure σ_obs²"]
    C --> C2["❓ HMC/NUTS (NumPyro, BlackJAX)"]
    C --> C3["❓ Erreur du surrogate dans la vraisemblance"]
    C --> C4["❓ Erreur locale là où est le posterior"]
    C --> C5["❓ Vérification : posterior → vrai code"]

    S2 --> C1
    J2 --> C1
    S5 --> G3
    G3 --> C2
    D5 --> S2
```

## Données

- **Snapshots en temps** : on ne stocke que le champ à `t_end`. Calibrer sur une série temporelle demanderait de stocker plusieurs instants.
- **Bruit de discrétisation** : `dt` est fixé pour toute l'étude, donc l'erreur numérique varie avec `alpha` (voir le README). Il faudrait la comparer au JTS visé : inutile de viser un JTS plus petit que l'erreur du solveur.
- **Taille du jeu** : à 16k, l'écart train/val passe de 2 % (JTS 1e-4) à x2,3 (JTS 1,3e-6) ; l'écart seul dépasse déjà 1e-7.
- **Seuil de taille** : à partir de quelle taille de réseau le JTS cesse de descendre pour n_train = 16k, et comment ce seuil bouge avec n_train.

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
