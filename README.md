NIDS-ML — Network Intrusion Detection System avec Machine Learning

Système de détection d'intrusion réseau basé sur le dataset NSL-KDD, avec classification binaire et multi-classe des attaques, et une interface web pour tester le modèle en temps réel.


etape 1 — Exploration (EDA) : analyse du dataset NSL-KDD, distribution des classes, features.

etape 2 — Preprocessing : encodage des variables catégorielles (protocol_type, service, flag), normalisation MinMax, split train/val.

etape 3 — Modélisation binaire : comparaison Random Forest / XGBoost / MLP sur la détection normal vs attaque. Random Forest retenu comme meilleur compromis performance/simplicité.

etape 4 — Interface Streamlit : prédiction en direct à partir d'un fichier ou de valeurs saisies.

etape 5 — Classification multi-classe : regroupement des attaques en 4 familles (DoS, Probe, R2L, U2R) au lieu d'une simple détection binaire. Random Forest avec class_weight='balanced' pour gérer le déséquilibre extrême (ex: seulement 10 exemples U2R en validation).


Résultats — Random Forest multi-classe
Point fort : un recall de 90% sur U2R malgré seulement 10 exemples de validation, obtenu sans sur-échantillonnage artificiel (SMOTE), uniquement via class_weight='balanced'.

etape 6 — SHAP explainability : explicabilité des prédictions avec shap.TreeExplainer, à la fois en notebook (summary plots, force plots) et intégrée directement dans l'app Streamlit.

etape 7— Refonte de l'app Streamlit : interface organisée en 4 onglets (vue d'ensemble, détail des connexions, explication SHAP par ligne, fiabilité du modèle). Ajout d'une analyse globale du trafic (type d'attaque dominant, pourcentage de trafic suspect), de fiches causes/conséquences/solutions par type d'attaque, et d'une page de fiabilité avec matrice de confusion et métriques par classe.

Fonctionnalités de l'interface Streamlit


Vue d'ensemble : statistiques globales sur l'ensemble du fichier uploadé (pas un échantillon), détection automatique du type d'attaque dominant, solutions recommandées par type d'attaque détecté.

Détail des connexions : tableau ligne par ligne avec code couleur.

Explication : sélection d'une connexion précise et explication SHAP (features qui ont le plus influencé la décision, en français, avec cause/conséquence/solution).

Fiabilité du modèle : métriques precision/recall/f1 par classe et matrice de confusion, calculées sur les données de validation.


Stack technique Python, scik , XGBoost, pandas, Streamlit, SHAP, matplotlib.
