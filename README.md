# 🛡️ NIDS-ML — Network Intrusion Detection System avec Machine Learning

Système de détection d'intrusion réseau basé sur le dataset **NSL-KDD**, avec classification multi-classe des attaques, explicabilité SHAP, et une interface web interactive permettant de comparer plusieurs modèles de machine learning en temps réel.

🔗🔗 **Démo en ligne :** [nids-ml-ggzqvmklamrbukaj5q7frm.streamlit.app](https://nids-ml-ggzqvmklamrbukaj5q7frm.streamlit.app/)

---

## 📁 Structure du projet

```
nids-ml/
├── data/
│   ├── KDDTrain+.txt / KDDTest+.txt   # dataset brut NSL-KDD
│   └── processed/                     # données prétraitées (train/val, binaire + multi-classe)
├── notebooks/
│   ├── 01_exploration.ipynb           # EDA
│   ├── 02_preprocessing.ipynb         # nettoyage, encodage, normalisation (binaire)
│   ├── 03_models.ipynb                # comparaison RF / XGBoost / MLP (binaire)
│   ├── 04_multiclass.ipynb            # classification multi-classe (DoS/Probe/R2L/U2R)
│   └── 05_shap.ipynb                  # explicabilité SHAP (summary plots, force plots)
├── models/                            # modèles entraînés (.pkl) + visuels SHAP exportés
├── app/
│   └── app.py                         # interface Streamlit (multi-modèles + SHAP + fiabilité)
├── requirements.txt
└── README.md
```

---

## 🚀 Étapes du projet

| Étape | Contenu |
|---|---|
| 1 — Exploration (EDA) | Analyse du dataset NSL-KDD, distribution des classes, features. |
| 2 — Preprocessing | Encodage des variables catégorielles (`protocol_type`, `service`, `flag`), normalisation MinMax, split train/val. |
| 3 — Modélisation binaire | Comparaison Random Forest / XGBoost / MLP sur la détection normal vs attaque. |
| 4 — Interface Streamlit | Prédiction en direct à partir d'un fichier CSV. |
| 5 — Classification multi-classe | Regroupement des attaques en 4 familles (**DoS, Probe, R2L, U2R**) au lieu d'une simple détection binaire, sur les 3 modèles (RF, XGBoost, MLP). |
| 6 — SHAP explainability | Explicabilité des prédictions avec `shap.TreeExplainer`, en notebook et intégrée dans l'app. |
| 7 — Refonte de l'app Streamlit | Interface multi-onglets avec sélection du modèle, comparaison des performances, et fiches causes/conséquences/solutions par type d'attaque. |

---

## 📊 Résultats — comparaison des modèles (multi-classe)

Random Forest utilise `class_weight='balanced'` pour gérer le déséquilibre extrême des classes (ex: seulement 10 exemples U2R en validation sur plus de 25 000 lignes).

| Classe | Precision (RF) | Recall (RF) | F1 (RF) | Support |
|---|---|---|---|---|
| DoS | 1.00 | 1.00 | 1.00 | 9186 |
| Normal | 1.00 | 1.00 | 1.00 | 13469 |
| Probe | 0.99 | 0.99 | 0.99 | 2331 |
| R2L | 0.98 | 0.96 | 0.97 | 199 |
| U2R | 0.75 | 0.90 | 0.82 | 10 |

**Point fort :** un recall de 90% sur U2R malgré seulement 10 exemples de validation, obtenu sans sur-échantillonnage artificiel (SMOTE), uniquement via le rééquilibrage des poids de classes.

L'app permet de comparer en direct Random Forest, XGBoost et MLP sur ces mêmes métriques pour aider à choisir le modèle le plus adapté selon le besoin (ex: prioriser le recall sur les attaques rares).

---

## 🖥️ Fonctionnalités de l'interface Streamlit

- **Comparaison des modèles** : tableau de performance (accuracy, recall par classe, f1) pour aider à choisir entre Random Forest, XGBoost et MLP avant l'analyse.
- **Vue d'ensemble** : statistiques globales sur l'ensemble du fichier uploadé, détection automatique du type d'attaque dominant, solutions recommandées par type d'attaque détecté.
- **Détail des connexions** : tableau ligne par ligne avec code couleur (normal / attaque).
- **Explication SHAP** : sélection d'une connexion précise et explication de la décision du modèle (features qui ont le plus influencé la prédiction), avec description en français : cause, conséquence, solution recommandée.
- **Fiabilité du modèle** : métriques precision/recall/f1 par classe et matrice de confusion, calculées sur les données de validation.

---

## 🛠️ Stack technique

**Langage :** Python

**Machine learning :** scikit-learn, XGBoost, SHAP

**Traitement de données :** pandas, numpy

**Interface :** Streamlit

**Visualisation :** matplotlib

---

## 📸 Captures d'écran
![Vue d'ensemble](screenshots/vue_ensemble.png)

![Comparaison des modèles](screenshots/comparaison_modeles.png)

![Détail des connexions](screenshots/details%20de%20cnx.png)

![Explication SHAP](screenshots/explication%20du%20prediction.png)

![Matrice de confusion](screenshots/matrice%20de%20confusion.png)

![Analyse Random Forest](screenshots/analyse%20avec%20le%20modele%20Random%20Forest.png)
---

## ⚙️ Installation locale

```bash
git clone https://github.com/ranimmrabet714-byte/nids-ml.git
cd nids-ml
pip install -r requirements.txt
streamlit run app/app.py
```

