NIDS-ML — Network Intrusion Detection System avec Machine Learning

Système de détection d'intrusion réseau basé sur le dataset NSL-KDD, avec classification binaire et multi-classe des attaques, et une interface web pour tester le modèle en temps réel.


Jour 1 — Exploration (EDA) : analyse du dataset NSL-KDD, distribution des classes, features.

Jour 2 — Preprocessing : encodage des variables catégorielles (protocol_type, service, flag), normalisation MinMax, split train/val.

Jour 3 — Modélisation binaire : comparaison Random Forest / XGBoost / MLP sur la détection normal vs attaque. Random Forest retenu comme meilleur compromis performance/simplicité.

Jour 4 — Interface Streamlit : prédiction en direct à partir d'un fichier ou de valeurs saisies.

Jour 5-6 — Classification multi-classe : regroupement des attaques en 4 familles (DoS, Probe, R2L, U2R) au lieu d'une simple détection binaire. Random Forest avec class_weight='balanced' pour gérer le déséquilibre extrême (ex: seulement 10 exemples U2R en validation).


Résultats — Random Forest multi-classe
Point fort : un recall de 90% sur U2R malgré seulement 10 exemples de validation, obtenu sans sur-échantillonnage artificiel (SMOTE), uniquement via class_weight='balanced'.
