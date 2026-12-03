# -*- coding: utf-8 -*-
"""Application de démonstration : détection de l'attrition de la clientèle bancaire.

Lancement :  streamlit run app.py
Prérequis :  modele_attrition.joblib (créé par entrainer_modele.py) dans le même dossier.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from attrition_utils import (LIBELLES, VARIABLES_BRUTES, contributions_shap, construire_variables,
                             niveau_risque, pistes_action, preparer_fichier, raisons)

DOSSIER = Path(__file__).parent
COUL_RESTE, COUL_PARTI = "#257de0", "#f47230"
COULEURS_NIVEAU = {"Critique": "#d03b3b", "Élevé": "#f47230", "À surveiller": "#f2a600", "Faible": "#257de0"}

st.set_page_config(page_title="Attrition clients — démonstrateur", page_icon="🏦", layout="wide")


# ---------------------------------------------------------------------------
# Chargement du modèle et des données
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def charger_modele():
    """Charge le modèle ; le recrée à partir de BankChurners.csv s'il est absent ou incompatible.

    Utile en ligne (Streamlit Community Cloud) : le serveur installe ses propres versions des
    bibliothèques, et un .joblib créé avec une autre version de scikit-learn peut ne pas se recharger.
    """
    chemin = DOSSIER / "modele_attrition.joblib"
    artefact = None
    if chemin.exists():
        try:
            artefact = joblib.load(chemin)
            artefact["pipeline"].predict_proba(
                preparer_fichier(pd.read_csv(DOSSIER / "clients_demo.csv", nrows=5))[1])
        except Exception:      # fichier créé avec d'autres versions des bibliothèques
            artefact = None
    if artefact is None:
        donnees = DOSSIER / "BankChurners.csv"
        if not donnees.exists():
            return None, None
        from entrainer_modele import main as entrainer
        with st.spinner("Premier démarrage : entraînement du modèle (environ 1 minute)…"):
            artefact = entrainer(str(donnees), sortie=str(chemin), n_jobs=1)
    explainer = shap.TreeExplainer(artefact["pipeline_explicable"].named_steps["modele"])
    return artefact, explainer


@st.cache_data(show_spinner="Calcul des scores et des explications…")
def scorer(contenu_csv: bytes):
    brut = pd.read_csv(pd.io.common.BytesIO(contenu_csv))
    ids, X, statut = preparer_fichier(brut)
    artefact, explainer = charger_modele()
    proba = artefact["pipeline"].predict_proba(X)[:, 1]
    contrib, base = contributions_shap(artefact, explainer, X)
    return ids, X, statut, proba, contrib, base


artefact, explainer = charger_modele()
if artefact is None:
    st.error("Modèle introuvable et fichier `BankChurners.csv` absent : impossible d'entraîner le modèle. "
             "Placez BankChurners.csv dans le dossier de l'application, ou lancez `python entrainer_modele.py BankChurners.csv`.")
    st.stop()
SEUIL = artefact["seuil"]


def graphique_contributions(contrib_client, client, n=10, hauteur=420):
    """Barres horizontales : rouge = augmente le risque, bleu = le réduit."""
    c = contrib_client.reindex(contrib_client.abs().sort_values(ascending=False).index).head(n)[::-1]
    def valeur(v):
        x = client[v]
        return f"{x:,.2f}".replace(",", " ") if isinstance(x, (float, np.floating)) and x % 1 else str(x)
    etiquettes = [f"{LIBELLES.get(v, v)} = {valeur(v)}" for v in c.index]
    fig = go.Figure(go.Bar(
        x=c.values, y=etiquettes, orientation="h",
        marker_color=[COUL_PARTI if v > 0 else COUL_RESTE for v in c.values],
        text=[f"{v:+.2f}" for v in c.values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>Contribution : %{x:+.2f}<extra></extra>"))
    fig.add_vline(x=0, line_color="#666666", line_width=1)
    fig.update_layout(height=hauteur, margin=dict(l=10, r=40, t=10, b=40), plot_bgcolor="white",
                      xaxis_title="← réduit le risque  |  augmente le risque →",
                      xaxis=dict(gridcolor="#e6e6e6", zeroline=False), showlegend=False)
    return fig


def jauge(p):
    niveau = niveau_risque(p, SEUIL)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": " %", "valueformat": ".1f"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": COULEURS_NIVEAU[niveau]},
               "threshold": {"line": {"color": "#191919", "width": 3}, "value": SEUIL * 100},
               "steps": [{"range": [0, SEUIL * 100], "color": "#eef5fe"},
                         {"range": [SEUIL * 100, 100], "color": "#fff1ea"}]}))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=30, b=10))
    return fig


# ---------------------------------------------------------------------------
# Barre latérale
# ---------------------------------------------------------------------------
st.sidebar.title("🏦 Attrition clients")
page = st.sidebar.radio("Navigation", ["Portefeuille", "Fiche client", "Simulation", "À propos du modèle"])
st.sidebar.divider()
st.sidebar.markdown("**Données clients**")
fichier = st.sidebar.file_uploader("Importer un fichier CSV (format BankChurners)", type="csv")
if fichier is not None:
    contenu, source = fichier.getvalue(), fichier.name
else:
    contenu, source = (DOSSIER / "clients_demo.csv").read_bytes(), "clients_demo.csv (2 026 clients du jeu de test)"
st.sidebar.caption(f"Source : {source}")
st.sidebar.caption(f"Seuil d'alerte : {SEUIL:.0%}")

try:
    ids, X, statut, proba, contrib, base = scorer(contenu)
except ValueError as e:
    st.error(str(e))
    st.stop()

resultats = pd.DataFrame({"Client": ids, "Probabilité de départ": proba,
                          "Niveau de risque": [niveau_risque(p, SEUIL) for p in proba]}, index=X.index)
resultats["Alerte"] = proba >= SEUIL
resultats["Principaux facteurs de risque"] = [", ".join(raisons(contrib.loc[i])) for i in X.index]
if statut is not None:
    resultats["Statut réel"] = np.where(statut.values == 1, "Parti", "Resté")
resultats = resultats.sort_values("Probabilité de départ", ascending=False)


# ---------------------------------------------------------------------------
# Page 1 : portefeuille
# ---------------------------------------------------------------------------
if page == "Portefeuille":
    st.title("Vue d'ensemble du portefeuille")
    st.caption("Chaque client reçoit une probabilité de départ. Ceux qui dépassent le seuil d'alerte sont à contacter en priorité.")

    n, n_alertes = len(resultats), int(resultats["Alerte"].sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clients analysés", f"{n:,}".replace(",", " "))
    c2.metric("Clients en alerte", f"{n_alertes:,}".replace(",", " "))
    c2.caption(f"{n_alertes / n:.1%} du portefeuille (seuil de {SEUIL:.0%})")
    c3.metric("Départs attendus", f"{proba.sum():,.0f}".replace(",", " "))
    c3.caption("Somme des probabilités de départ")
    c4.metric("Risque critique", int((resultats["Niveau de risque"] == "Critique").sum()))
    c4.caption("Probabilité de départ ≥ 80 %")

    if statut is not None:
        detectes = int((resultats["Alerte"] & (resultats["Statut réel"] == "Parti")).sum())
        partis = int((resultats["Statut réel"] == "Parti").sum())
        st.info(f"**Contrôle avec le statut réel du fichier** : {detectes} des {partis} clients partis sont en alerte "
                f"(rappel = {detectes / partis:.1%}) ; {detectes / max(n_alertes, 1):.1%} des alertes concernent "
                f"des clients réellement partis (précision).")

    st.subheader("Dimensionner une campagne de fidélisation")
    col_g, col_d = st.columns([1, 1.3])
    with col_g:
        part = st.slider("Part du portefeuille que l'équipe peut contacter (%)", 1, 50, 10)
        k = max(1, int(round(n * part / 100)))
        captes = resultats["Probabilité de départ"].head(k).sum() / proba.sum()
        st.metric(f"Clients à contacter (les {part} % les plus à risque)", k)
        st.metric("Part des départs attendus couverte", f"{captes:.0%}")
        if statut is not None:
            reel = (resultats["Statut réel"].head(k) == "Parti").sum() / (resultats["Statut réel"] == "Parti").sum()
            st.metric("Part des départs réels couverte (contrôle)", f"{reel:.0%}")
    with col_d:
        fig = go.Figure(go.Histogram(x=proba * 100, nbinsx=50, marker_color=COUL_RESTE,
                                     hovertemplate="Probabilité %{x} %<br>%{y} clients<extra></extra>"))
        fig.add_vline(x=SEUIL * 100, line_dash="dash", line_color=COUL_PARTI,
                      annotation_text=f"seuil d'alerte ({SEUIL:.0%})", annotation_position="top right")
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=40), plot_bgcolor="white",
                          xaxis_title="Probabilité de départ (%)", yaxis_title="Nombre de clients",
                          yaxis_type="log", bargap=0.05, xaxis=dict(gridcolor="#e6e6e6"),
                          yaxis=dict(gridcolor="#e6e6e6"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Échelle logarithmique : la grande majorité des clients a un risque très faible, et une minorité un risque très élevé.")

    st.subheader("Clients à contacter en priorité")
    filtre = st.multiselect("Niveaux de risque affichés", list(COULEURS_NIVEAU), default=["Critique", "Élevé"])
    tableau = resultats[resultats["Niveau de risque"].isin(filtre)].drop(columns="Alerte")
    st.dataframe(tableau, width="stretch", hide_index=True, height=380,
                 column_config={"Probabilité de départ": st.column_config.ProgressColumn(
                     format="percent", min_value=0, max_value=1)})
    st.download_button("Télécharger la liste (CSV)", tableau.to_csv(index=False).encode("utf-8-sig"),
                       "clients_a_contacter.csv", "text/csv")


# ---------------------------------------------------------------------------
# Page 2 : fiche client
# ---------------------------------------------------------------------------
elif page == "Fiche client":
    st.title("Fiche client")
    choix = st.selectbox("Client (classés du plus au moins risqué)", resultats.index,
                         format_func=lambda i: f"{resultats.loc[i, 'Client']} — {resultats.loc[i, 'Probabilité de départ']:.1%} "
                                               f"({resultats.loc[i, 'Niveau de risque']})")
    p = resultats.loc[choix, "Probabilité de départ"]
    niveau = resultats.loc[choix, "Niveau de risque"]
    client = X.loc[choix]

    g, d = st.columns([1, 1.6])
    with g:
        st.plotly_chart(jauge(p), width="stretch")
        couleur = COULEURS_NIVEAU[niveau]
        st.markdown(f"<div style='text-align:center;font-size:1.2em'>Niveau de risque : "
                    f"<b style='color:{couleur}'>{niveau}</b></div>", unsafe_allow_html=True)
        if "Statut réel" in resultats.columns:
            st.caption(f"Statut réel dans le fichier : {resultats.loc[choix, 'Statut réel']}")
        st.markdown("#### Pistes d'action")
        actions = pistes_action(contrib.loc[choix], client)
        if p < SEUIL:
            st.success("Pas d'action urgente : le client est sous le seuil d'alerte.")
        for a in actions if p >= SEUIL else actions[:1]:
            st.markdown(f"- {a}")
        st.caption("Règles indicatives associées aux principaux facteurs de risque, à valider avec les équipes commerciales.")
    with d:
        st.markdown("#### Pourquoi ce score ?")
        st.plotly_chart(graphique_contributions(contrib.loc[choix], client), width="stretch")
        st.caption("Contributions SHAP, en log-odds du modèle avant calibration. Elles s'additionnent pour former "
                   "le score du client : en orange, ce qui augmente son risque de départ ; en bleu, ce qui le réduit. "
                   "Les valeurs sont élevées car ce modèle, avant calibration, est très tranché : "
                   "seuls l'ordre et le signe des contributions sont à interpréter.")

    with st.expander("Toutes les caractéristiques du client"):
        fiche = pd.DataFrame({"Caractéristique": [LIBELLES.get(c, c) for c in X.columns],
                              "Valeur": [str(client[c]) for c in X.columns],
                              "Contribution": contrib.loc[choix].round(2).values})
        st.dataframe(fiche, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Page 3 : simulation
# ---------------------------------------------------------------------------
elif page == "Simulation":
    st.title("Simulation : et si le comportement du client changeait ?")
    st.caption("Partez d'un client existant, modifiez ses caractéristiques et observez l'effet sur son risque de départ. "
               "Utile pour tester l'effet attendu d'une action commerciale (plus de transactions, un produit de plus…).")
    # Par défaut : le client en alerte le plus proche du seuil, pour lequel une action peut changer la donne
    candidats = resultats[resultats["Niveau de risque"] == "Élevé"]
    defaut = list(resultats.index).index(candidats.index[-1]) if len(candidats) else 0
    depart = st.selectbox("Client de départ", resultats.index, index=defaut,
                          format_func=lambda i: f"{resultats.loc[i, 'Client']} — {resultats.loc[i, 'Probabilité de départ']:.1%}")
    brut = pd.read_csv(pd.io.common.BytesIO(contenu)).loc[depart]

    with st.form("simulation"):
        st.markdown("**Activité de la carte**")
        a1, a2, a3 = st.columns(3)
        trans_ct = a1.number_input(LIBELLES["Total_Trans_Ct"], 1, 200, int(brut["Total_Trans_Ct"]))
        trans_amt = a2.number_input(LIBELLES["Total_Trans_Amt"], 100, 30000, int(brut["Total_Trans_Amt"]), step=100)
        revolving = a3.number_input(LIBELLES["Total_Revolving_Bal"], 0, 2517, int(brut["Total_Revolving_Bal"]), step=50)
        b1, b2, b3 = st.columns(3)
        ct_chng = b1.number_input(LIBELLES["Total_Ct_Chng_Q4_Q1"], 0.0, 4.0, float(brut["Total_Ct_Chng_Q4_Q1"]), step=0.05)
        amt_chng = b2.number_input(LIBELLES["Total_Amt_Chng_Q4_Q1"], 0.0, 4.0, float(brut["Total_Amt_Chng_Q4_Q1"]), step=0.05)
        limite = b3.number_input(LIBELLES["Credit_Limit"], 1000, 40000, int(brut["Credit_Limit"]), step=500)
        st.markdown("**Relation avec la banque**")
        r1, r2, r3 = st.columns(3)
        produits = r1.slider(LIBELLES["Total_Relationship_Count"], 1, 6, int(brut["Total_Relationship_Count"]))
        inactif = r2.slider(LIBELLES["Months_Inactive_12_mon"], 0, 6, int(brut["Months_Inactive_12_mon"]))
        contacts = r3.slider(LIBELLES["Contacts_Count_12_mon"], 0, 6, int(brut["Contacts_Count_12_mon"]))
        lance = st.form_submit_button("Calculer le nouveau risque", type="primary")

    modifie = brut.copy()
    modifie.update({"Total_Trans_Ct": trans_ct, "Total_Trans_Amt": trans_amt, "Total_Revolving_Bal": revolving,
                    "Total_Ct_Chng_Q4_Q1": ct_chng, "Total_Amt_Chng_Q4_Q1": amt_chng, "Credit_Limit": limite,
                    "Total_Relationship_Count": produits, "Months_Inactive_12_mon": inactif,
                    "Contacts_Count_12_mon": contacts})
    modifie["Avg_Open_To_Buy"] = max(limite - revolving, 0)
    modifie["Avg_Utilization_Ratio"] = round(revolving / limite, 3)
    Xs = construire_variables(pd.DataFrame([modifie[VARIABLES_BRUTES]]).infer_objects())
    p_avant = resultats.loc[depart, "Probabilité de départ"]
    p_apres = artefact["pipeline"].predict_proba(Xs)[0, 1]
    cs, _ = contributions_shap(artefact, explainer, Xs)

    m1, m2, m3 = st.columns(3)
    m1.metric("Risque actuel", f"{p_avant:.1%}")
    m2.metric("Risque simulé", f"{p_apres:.1%}", f"{(p_apres - p_avant) * 100:+.1f} points", delta_color="inverse")
    m3.metric("Niveau simulé", niveau_risque(p_apres, SEUIL))
    st.plotly_chart(graphique_contributions(cs.iloc[0], Xs.iloc[0]), width="stretch")
    st.caption("Le taux d'utilisation du crédit est recalculé automatiquement (solde / plafond). "
               "Une simulation montre ce que *prédit* le modèle, pas l'effet causal garanti d'une action.")


# ---------------------------------------------------------------------------
# Page 4 : à propos
# ---------------------------------------------------------------------------
else:
    st.title("À propos du modèle")
    perf = artefact["performances_test"]
    st.markdown(f"""
- **Modèle** : {artefact['modele']}.
- **Calibration** : {artefact['calibration']}. Les probabilités affichées peuvent être lues comme de vraies probabilités.
- **Seuil d'alerte** : {SEUIL:.1%}, choisi pour minimiser le coût des erreurs, avec l'hypothèse qu'un client perdu
  coûte {artefact['cout_FN_FP'][0]} fois plus qu'une action de fidélisation.
- **Explications** : valeurs SHAP (TreeExplainer) calculées sur le modèle avant calibration.
""")
    st.subheader("Performances sur le jeu de test (2 026 clients jamais vus à l'entraînement)")
    c = st.columns(5)
    c[0].metric("PR-AUC", f"{perf['PR-AUC']:.3f}")
    c[1].metric("ROC-AUC", f"{perf['ROC-AUC']:.3f}")
    c[2].metric("Rappel", f"{perf['Rappel']:.1%}")
    c[3].metric("Précision", f"{perf['Précision']:.1%}")
    c[4].metric("Score de Brier", f"{perf['Brier']:.3f}")
    st.subheader("Limites à garder en tête")
    st.markdown("""
- Le modèle a été entraîné sur un **jeu de données public** (*Credit Card Customers*, Kaggle). Il doit être ré-entraîné
  et validé sur les données de l'institution avant tout usage réel.
- Les données ne contiennent **pas de dates** : rien ne garantit que les indicateurs d'activité soient mesurés avant la
  décision de départ. Une baisse des performances est à prévoir en conditions réelles.
- Le ratio de coûts (5 pour 1) est une **hypothèse** à remplacer par les chiffres de la banque.
- Le comportement des clients évolue : les performances doivent être **suivies dans le temps**, avec un ré-entraînement régulier.
- Les pistes d'action sont des **règles indicatives**, pas des recommandations validées.
""")
    st.caption("Versions utilisées pour créer le modèle : " +
               ", ".join(f"{k} {v}" for k, v in artefact["versions"].items()))
