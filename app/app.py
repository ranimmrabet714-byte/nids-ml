import streamlit as st
import pandas as pd
import joblib

# chargement du modele
model = joblib.load('../models/random_forest.pkl')

@st.cache_data
def get_feature_columns():
    X_train = pd.read_csv('../data/processed/X_train.csv')
    return X_train.columns.tolist()

feature_columns = get_feature_columns()

st.title("Network Intrusion Detection System")
st.write("uploade un fichier csv de trafic reseau pour detecter les attaques")

uploaded_file = st.file_uploader("choisis un fichier csv", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("apercu des donnees :")
    st.dataframe(df.head())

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

    df.columns = columns

    text_columns = ['protocol_type', 'service', 'flag']
    df_encoded = pd.get_dummies(df, columns=text_columns)
    df_encoded = df_encoded.drop(columns=['label', 'difficulty'], errors='ignore')
    df_encoded = df_encoded.reindex(columns=feature_columns, fill_value=0)

    predictions = model.predict(df_encoded)
    df['resultat'] = ['ATTAQUE' if x == 1 else 'normal' for x in predictions]

    nb_attaques = (predictions == 1).sum()
    nb_normal = (predictions == 0).sum()

    col1, col2 = st.columns(2)
    col1.metric("connexions normales", nb_normal)
    col2.metric("attaques detectees", nb_attaques)

    st.dataframe(df[['duration', 'protocol_type', 'service', 'resultat']].style.map(
        lambda x: 'background-color: #ffcccc' if x == 'ATTAQUE' else 'background-color: #ccffcc',
        subset=['resultat']
    ))