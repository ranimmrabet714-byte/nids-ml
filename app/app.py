import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

st.set_page_config(
    page_title="NIDS - Detection d'intrusion",
    page_icon="🛡️",
    layout="wide"
)

# ============================================================
# definition des modeles disponibles
# ============================================================

MODELS_INFO = {
    "Random Forest": {
        "path": "models/random_forest_multiclass.pkl",
        "type": "sklearn",
        "shap_compatible": True
    },
    "XGBoost": {
        "path": "models/xgboost_multiclass.pkl",
        "type": "xgboost",
        "encoder_path": "models/label_encoder_xgb.pkl",
        "shap_compatible": True
    },
    "MLP (reseau de neurones)": {
        "path": "models/mlp_multiclass.pkl",
        "type": "sklearn",
        "shap_compatible": False
    }
}

@st.cache_resource
def load_model(nom_modele):
    info = MODELS_INFO[nom_modele]
    model = joblib.load(info["path"])
    encoder = joblib.load(info["encoder_path"]) if "encoder_path" in info else None
    return model, encoder

@st.cache_data
def get_feature_columns():
    X_train = pd.read_csv('data/processed/X_train_multi.csv')
    return X_train.columns.tolist()

@st.cache_resource
def get_explainer(_model, nom_modele):
    return shap.TreeExplainer(_model)

def predict_with_model(nom_modele, model, encoder, X):
    """gere la difference xgboost (labels encodes en chiffres) vs sklearn (labels texte directs)"""
    if encoder is not None:
        preds_encoded = model.predict(X)
        return encoder.inverse_transform(preds_encoded)
    return model.predict(X)

# calcule le rapport de performance pour UN modele donne, sur les donnees de validation
@st.cache_data
def evaluate_model(nom_modele):
    model, encoder = load_model(nom_modele)
    X_val = pd.read_csv('data/processed/X_val_multi.csv')
    y_val = pd.read_csv('data/processed/y_val_multi.csv').squeeze()

    preds = predict_with_model(nom_modele, model, encoder, X_val)
    report = classification_report(y_val, preds, output_dict=True)

    classes = sorted(y_val.unique())
    cm = confusion_matrix(y_val, preds, labels=classes)

    return report, cm, classes

feature_columns = get_feature_columns()

attack_descriptions = {
    'Normal': {
        'effet': "trafic reseau normal, sans comportement suspect.",
        'causes': "utilisation habituelle du reseau (navigation, mail, transferts de fichiers).",
        'consequences': "aucune action necessaire.",
        'solutions': "aucune action requise."
    },
    'DoS': {
        'effet': "denial of service : l'attaquant sature le systeme cible pour le rendre indisponible.",
        'causes': "envoi massif de requetes (flood), exploitation d'une faille qui bloque le service.",
        'consequences': "service inaccessible pour les utilisateurs legitimes, perte de disponibilite, parfois interruption d'activite complete.",
        'solutions': "limiter le taux de requetes par ip (rate limiting), utiliser un pare-feu ou un service anti-ddos, filtrer le trafic suspect en amont."
    },
    'Probe': {
        'effet': "reconnaissance reseau : l'attaquant scanne le systeme pour trouver des vulnerabilites.",
        'causes': "scan de ports, balayage d'adresses ip (nmap, portsweep...).",
        'consequences': "en soi peu dangereux, mais souvent l'etape 1 avant une vraie attaque cible.",
        'solutions': "fermer les ports inutilises, mettre en place un ids/ips pour detecter les scans, limiter les informations exposees (bannieres de services)."
    },
    'R2L': {
        'effet': "remote to local : l'attaquant tente d'obtenir un acces non autorise depuis l'exterieur.",
        'causes': "mot de passe devine (guess_passwd), exploitation d'un service mal securise (ftp, imap...).",
        'consequences': "acces non autorise a des donnees ou comptes utilisateurs, vol d'informations.",
        'solutions': "renforcer les politiques de mot de passe, activer l'authentification a deux facteurs, desactiver les services distants non necessaires."
    },
    'U2R': {
        'effet': "user to root : l'attaquant a deja un acces basique et tente d'obtenir les droits administrateur.",
        'causes': "exploitation de failles locales (buffer overflow, rootkit).",
        'consequences': "controle total du systeme, le plus grave des 4 categories d'attaque.",
        'solutions': "mettre a jour regulierement les systemes (patchs de securite), limiter les privileges des comptes, surveiller les elevations de privileges anormales."
    }
}

columns = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes',
    'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
    'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
    'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
    'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
    'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate', 'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'label', 'difficulty'
]

# ============================================================
# sidebar : 1er choix = fichier, 2eme choix = modele
# ============================================================

with st.sidebar:
    st.header("🛡️ NIDS")
    st.write("Network Intrusion Detection System")
    st.divider()

    st.write("**1. choisis un fichier**")
    uploaded_file = st.file_uploader("charge un fichier csv", type="csv", label_visibility="collapsed")

    st.write("**2. choisis un modele**")
    nom_modele = st.selectbox(
        "modele",
        options=list(MODELS_INFO.keys()),
        label_visibility="collapsed"
    )

    st.divider()
    st.caption("**dataset :** NSL-KDD")
    st.caption("**categories :** DoS, Normal, Probe, R2L, U2R")

model, encoder = load_model(nom_modele)
class_names = sorted(encoder.classes_) if encoder is not None else sorted(model.classes_)

# ============================================================
# contenu principal (a droite)
# ============================================================

st.title("🛡️ Network Intrusion Detection System")

# --------------------------------------------------------
# comparaison des modeles : toujours visible, aide a decider
# --------------------------------------------------------
st.write("### comparaison des modeles disponibles")
st.caption("statistiques calculees sur les donnees de validation (20% des donnees, jamais vues a l'entrainement). utile pour choisir le modele le plus adapte avant l'analyse.")

comparison_rows = []
for nom in MODELS_INFO.keys():
    report, _, _ = evaluate_model(nom)
    comparison_rows.append({
        "modele": nom,
        "accuracy": report["accuracy"],
        "recall U2R": report.get("U2R", {}).get("recall", 0),
        "recall R2L": report.get("R2L", {}).get("recall", 0),
        "f1 macro avg": report["macro avg"]["f1-score"]
    })

comparison_df = pd.DataFrame(comparison_rows).set_index("modele")
st.dataframe(
    comparison_df.style.format("{:.2f}").highlight_max(axis=0, color="#2e7d32"),
)
st.caption("en vert : la meilleure valeur par colonne. recall U2R/R2L = capacite a detecter les attaques rares.")

st.divider()

# --------------------------------------------------------
# analyse du fichier uploade, avec le modele choisi
# --------------------------------------------------------

if uploaded_file is not None:
    st.write(f"### analyse avec le modele : {nom_modele}")

    df = pd.read_csv(uploaded_file, header=None)
    df.columns = columns

    text_columns = ['protocol_type', 'service', 'flag']
    df_encoded = pd.get_dummies(df, columns=text_columns)
    df_encoded = df_encoded.drop(columns=['label', 'difficulty'], errors='ignore')
    df_encoded = df_encoded.reindex(columns=feature_columns, fill_value=0)

    predictions = predict_with_model(nom_modele, model, encoder, df_encoded)
    df['resultat'] = predictions
    total = len(df)

    stats = pd.Series(predictions).value_counts()
    stats_attaques = stats.drop('Normal', errors='ignore')

    tabs_labels = ["📊 Vue d'ensemble", "📋 Detail des connexions", "🎯 Fiabilite du modele"]
    if MODELS_INFO[nom_modele]["shap_compatible"]:
        tabs_labels.insert(2, "🔍 Explication")

    tabs = st.tabs(tabs_labels)
    tab_map = dict(zip(tabs_labels, tabs))

    # --------------------------------------------------------
    # onglet : vue d'ensemble
    # --------------------------------------------------------
    with tab_map["📊 Vue d'ensemble"]:
        st.write(f"fichier charge : **{total} connexions** au total")

        cols = st.columns(len(stats))
        for col, (categorie, nb) in zip(cols, stats.items()):
            col.metric(categorie, nb)

        st.divider()

        if len(stats_attaques) > 0:
            attaque_principale = stats_attaques.idxmax()
            pct_principale = (stats_attaques.max() / total) * 100
            pct_attaques_totales = (stats_attaques.sum() / total) * 100

            st.warning(
                f"ce reseau est le plus expose au type d'attaque **{attaque_principale}** "
                f"({stats_attaques.max()} connexions sur {total}, soit {pct_principale:.1f}%). "
                f"au total, {pct_attaques_totales:.1f}% du trafic analyse est suspect."
            )
        else:
            st.success("aucune attaque detectee sur l'ensemble du fichier.")

        recap = pd.DataFrame({
            'type': stats.index,
            'nombre de connexions': stats.values,
            'pourcentage': (stats.values / total * 100).round(1)
        })
        st.dataframe(recap, hide_index=True)

        fig, ax = plt.subplots(figsize=(6, 4))
        couleurs = {'Normal': '#4bff4b', 'DoS': '#ff4b4b', 'Probe': '#ffa500', 'R2L': '#ff4bcf', 'U2R': '#8b0000'}
        bar_colors = [couleurs.get(t, '#888888') for t in recap['type']]
        ax.bar(recap['type'], recap['nombre de connexions'], color=bar_colors)
        ax.set_ylabel("nombre de connexions")
        ax.set_title(f"repartition sur les {total} connexions analysees")
        st.pyplot(fig)
        plt.close(fig)

        if len(stats_attaques) > 0:
            st.write("### solutions recommandees")
            for type_attaque in stats_attaques.index:
                info = attack_descriptions.get(type_attaque, {})
                with st.expander(f"{type_attaque} — {stats_attaques[type_attaque]} connexions detectees"):
                    st.write(f"**description :** {info.get('effet', '')}")
                    st.write(f"**causes possibles :** {info.get('causes', '')}")
                    st.write(f"**consequences :** {info.get('consequences', '')}")
                    st.write(f"**solutions proposees :** {info.get('solutions', '')}")

    # --------------------------------------------------------
    # onglet : detail des connexions
    # --------------------------------------------------------
    with tab_map["📋 Detail des connexions"]:
        def couleur_ligne(val):
            return 'background-color: #ccffcc' if val == 'Normal' else 'background-color: #ffcccc'

        st.write(f"### detail des {total} connexions")
        st.dataframe(
            df[['duration', 'protocol_type', 'service', 'resultat']].style.map(
                couleur_ligne, subset=['resultat']
            ),
            height=450
        )

    # --------------------------------------------------------
    # onglet : explication shap (seulement pour RF et XGBoost)
    # --------------------------------------------------------
    if "🔍 Explication" in tab_map:
        with tab_map["🔍 Explication"]:
            explainer = get_explainer(model, nom_modele)

            st.write("choisis une connexion a expliquer")
            ligne_choisie = st.selectbox(
                "ligne",
                options=df.index,
                format_func=lambda i: f"ligne {i} - predit : {df.loc[i, 'resultat']}",
                label_visibility="collapsed"
            )

            if st.button("expliquer cette prediction"):
                sample = df_encoded.iloc[[ligne_choisie]]
                pred = predictions[ligne_choisie]
                class_idx = list(class_names).index(pred)

                shap_values_sample = explainer.shap_values(sample)
                impacts = shap_values_sample[0, :, class_idx]

                impact_df = pd.DataFrame({
                    'feature': feature_columns,
                    'valeur': sample.iloc[0].values,
                    'impact': impacts
                })
                impact_df['impact_abs'] = impact_df['impact'].abs()
                top_features = impact_df.sort_values('impact_abs', ascending=False).head(8)

                st.write(f"le modele a classe cette ligne comme : **{pred}**")

                info = attack_descriptions.get(pred, {})
                st.write(f"**c'est quoi :** {info.get('effet', '')}")
                st.write(f"**causes possibles :** {info.get('causes', '')}")
                st.write(f"**consequences possibles :** {info.get('consequences', '')}")
                st.write(f"**solutions proposees :** {info.get('solutions', '')}")

                st.write("### features qui ont le plus influence cette decision")
                st.dataframe(
                    top_features[['feature', 'valeur', 'impact']].style.format(
                        {'valeur': '{:.3f}', 'impact': '{:.3f}'}
                    )
                )

                fig, ax = plt.subplots(figsize=(8, 5))
                top_sorted = top_features.iloc[::-1]
                colors = ['#ff4b4b' if v > 0 else '#4b7bff' for v in top_sorted['impact']]
                ax.barh(top_sorted['feature'], top_sorted['impact'], color=colors)
                ax.axvline(0, color='black', linewidth=0.8)
                ax.set_xlabel("impact sur la prediction")
                ax.set_title(f"pourquoi le modele a predit : {pred}")
                st.pyplot(fig)
                plt.close(fig)

                st.caption("en rouge : pousse vers cette prediction. en bleu : pousse contre.")
    else:
        st.info(f"l'explication SHAP n'est pas disponible pour {nom_modele} (modele non base sur des arbres).")

    # --------------------------------------------------------
    # onglet : fiabilite du modele choisi
    # --------------------------------------------------------
    with tab_map["🎯 Fiabilite du modele"]:
        st.write(f"### performance de {nom_modele} sur les donnees de validation")
        st.caption("ces chiffres viennent de l'evaluation faite sur 20% des donnees, jamais vues par le modele.")

        report, cm, classes = evaluate_model(nom_modele)

        report_df = pd.DataFrame(report).transpose()
        classes_only = report_df.loc[classes]
        st.dataframe(
            classes_only[['precision', 'recall', 'f1-score', 'support']].style.format(
                {'precision': '{:.2f}', 'recall': '{:.2f}', 'f1-score': '{:.2f}', 'support': '{:.0f}'}
            )
        )
        st.caption(f"accuracy globale : {report['accuracy']:.3f}")

        st.write("### matrice de confusion")
        fig, ax = plt.subplots(figsize=(6, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
        disp.plot(ax=ax, cmap='Blues', colorbar=False)
        plt.xticks(rotation=45)
        st.pyplot(fig)
        plt.close(fig)

        st.caption("lignes = vraie categorie, colonnes = categorie predite. la diagonale = predictions correctes.")
else:
    st.info("charge un fichier csv dans la barre laterale pour lancer l'analyse.")