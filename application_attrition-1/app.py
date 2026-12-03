# -*- coding: utf-8 -*-
"""Application de démonstration : détection de l'attrition de la clientèle bancaire.

Lancement :  streamlit run app.py
Au premier démarrage, le modèle est entraîné automatiquement à partir de BankChurners.csv.
"""
from html import escape
from io import BytesIO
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

# Palette (identique aux graphiques des notebooks)
ENCRE, GRIS, FILET = "#16233F", "#5B6B86", "#DDE3EC"
BLEU, ORANGE, ROUGE, AMBRE = "#257DE0", "#F47230", "#C8372D", "#D99500"
COULEURS_NIVEAU = {"Critique": ROUGE, "Élevé": ORANGE, "À surveiller": AMBRE, "Faible": BLEU}
POLICE = "IBM Plex Sans, sans-serif"

st.set_page_config(page_title="Attrition clients", page_icon=":material/monitoring:", layout="wide")

st.markdown(f"""
<style>
  .block-container {{ padding-top: 2.2rem; max-width: 1280px; }}
  h1 {{ letter-spacing: -0.01em; }}
  .lede {{ color: {GRIS}; font-size: 1rem; max-width: 72ch; margin: -0.4rem 0 1.6rem 0; line-height: 1.5; }}
  .num {{ font-variant-numeric: tabular-nums; }}

  /* Bande d'indicateurs : une seule surface divisée par des filets */
  .bande {{ display: grid; grid-template-columns: repeat(var(--n), 1fr); background: #fff;
            border: 1px solid {FILET}; border-radius: 10px; margin: 0.2rem 0 1.4rem 0; }}
  .bande > div {{ padding: 1rem 1.3rem 1.05rem; border-left: 1px solid {FILET}; }}
  .bande > div:first-child {{ border-left: none; }}
  .bande .lib {{ color: {GRIS}; font-size: 0.86rem; }}
  .bande .val {{ font-size: 2rem; font-weight: 600; line-height: 1.25; font-variant-numeric: tabular-nums; }}
  .bande .note {{ color: {GRIS}; font-size: 0.8rem; }}
  @media (max-width: 800px) {{ .bande {{ grid-template-columns: 1fr 1fr; }}
                               .bande > div:nth-child(3) {{ border-left: none; }} }}

  .controle {{ border-left: 3px solid {BLEU}; background: #EEF4FD; padding: 0.7rem 1rem;
               border-radius: 0 8px 8px 0; font-size: 0.93rem; margin-bottom: 1.6rem; }}

  /* Fiche de risque */
  .fiche {{ background: #fff; border: 1px solid {FILET}; border-radius: 12px; padding: 1.4rem 1.6rem 1.3rem; }}
  .fiche .id {{ color: {GRIS}; font-size: 0.9rem; }}
  .fiche .proba {{ font-size: 4.2rem; font-weight: 700; line-height: 1.05; letter-spacing: -0.02em;
                   font-variant-numeric: tabular-nums; margin: 0.2rem 0 0.5rem; }}
  .pastille {{ display: inline-block; padding: 0.18rem 0.7rem; border-radius: 999px; font-size: 0.88rem;
               font-weight: 600; color: #fff; }}
  .echelle {{ position: relative; height: 10px; border-radius: 5px; background: #EDF1F6; margin: 2.3rem 0 0.4rem; }}
  .echelle .rempli {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 5px; }}
  .echelle .seuil {{ position: absolute; top: -7px; bottom: -7px; width: 2px; background: {ENCRE}; }}
  .echelle .seuil span {{ position: absolute; top: -1.35rem; left: -2.4rem; width: 5rem; text-align: center;
                          font-size: 0.75rem; color: {ENCRE}; white-space: nowrap; }}
  .graduations {{ display: flex; justify-content: space-between; color: {GRIS}; font-size: 0.75rem; }}
  .reel {{ margin-top: 1rem; font-size: 0.88rem; color: {GRIS}; }}

  .actions {{ list-style: none; padding: 0; margin: 0.4rem 0 0; }}
  .actions li {{ border-left: 3px solid {ORANGE}; padding: 0.45rem 0 0.45rem 0.8rem; margin-bottom: 0.55rem;
                 background: #fff; border-radius: 0 6px 6px 0; font-size: 0.93rem; line-height: 1.45; }}
  .actions.calme li {{ border-left-color: {BLEU}; }}

  /* Comparaison avant / après de la simulation */
  .avant-apres {{ display: flex; align-items: baseline; gap: 1.2rem; flex-wrap: wrap; background: #fff;
                  border: 1px solid {FILET}; border-radius: 12px; padding: 1.1rem 1.5rem; margin: 1rem 0; }}
  .avant-apres .v {{ font-size: 2.6rem; font-weight: 700; font-variant-numeric: tabular-nums; }}
  .avant-apres .fleche {{ font-size: 1.8rem; color: {GRIS}; }}
  .avant-apres .ecart {{ font-size: 1rem; font-weight: 600; }}

  section[data-testid="stSidebar"] .marque {{ font-size: 1.15rem; font-weight: 600; color: #fff; margin: 0.2rem 0 0.1rem; }}
  section[data-testid="stSidebar"] .sous {{ font-size: 0.82rem; color: #A9B6CC; margin-bottom: 0.6rem; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Outils d'affichage
# ---------------------------------------------------------------------------
def pct(p, d=1):
    return f"{p * 100:.{d}f}".replace(".", ",") + " %"


def entier(n):
    return f"{int(n):,}".replace(",", " ")


def en_tete(titre, chapeau):
    st.title(titre)
    st.markdown(f"<p class='lede'>{chapeau}</p>", unsafe_allow_html=True)


def bande(indicateurs):
    cellules = "".join(
        f"<div><div class='lib'>{lib}</div><div class='val' style='color:{coul}'>{val}</div>"
        f"<div class='note'>{note}</div></div>" for lib, val, note, coul in indicateurs)
    st.markdown(f"<div class='bande' style='--n:{len(indicateurs)}'>{cellules}</div>", unsafe_allow_html=True)


def mise_en_forme(fig, hauteur):
    fig.update_layout(height=hauteur, font=dict(family=POLICE, color=ENCRE, size=13),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=50, t=10, b=40), showlegend=False,
                      hoverlabel=dict(font_family=POLICE))
    fig.update_xaxes(gridcolor=FILET, zeroline=False, linecolor=FILET)
    fig.update_yaxes(gridcolor=FILET, zeroline=False)
    return fig


def graphique_contributions(contrib_client, client, n=10, hauteur=430):
    """Barres horizontales : orange = augmente le risque, bleu = le réduit."""
    c = contrib_client.reindex(contrib_client.abs().sort_values(ascending=False).index).head(n)[::-1]

    def valeur(v):
        x = client[v]
        if isinstance(x, (float, np.floating)):
            return f"{x:,.2f}".replace(",", " ").replace(".", ",") if x % 1 else entier(x)
        return str(x)

    fig = go.Figure(go.Bar(
        x=c.values, y=[f"{LIBELLES.get(v, v)}  <span style='color:{GRIS}'>{valeur(v)}</span>" for v in c.index],
        orientation="h", marker_color=[ORANGE if v > 0 else BLEU for v in c.values], marker_line_width=0,
        text=[f"{v:+.1f}".replace(".", ",") for v in c.values], textposition="outside", cliponaxis=False,
        textfont=dict(color=ENCRE, size=12), hovertemplate="%{y}<br>Contribution : %{x:+.2f}<extra></extra>"))
    fig.add_vline(x=0, line_color=ENCRE, line_width=1)
    mise_en_forme(fig, hauteur)
    fig.update_layout(xaxis_title="← réduit le risque  ·  augmente le risque →", bargap=0.35)
    fig.update_xaxes(title_font=dict(size=12, color=GRIS))
    return fig


def fiche_risque(id_client, p, niveau, statut_reel=None):
    coul = COULEURS_NIVEAU[niveau]
    reel = f"<div class='reel'>Statut réel dans le fichier : <b>{statut_reel}</b></div>" if statut_reel else ""
    st.markdown(f"""
<div class='fiche'>
  <div class='id'>Client n° {escape(str(id_client))}</div>
  <div class='proba' style='color:{coul}'>{pct(p)}</div>
  <span class='pastille' style='background:{coul}'>Risque {niveau.lower()}</span>
  <div class='echelle'>
    <div class='rempli' style='width:{p * 100:.1f}%;background:{coul}'></div>
    <div class='seuil' style='left:{SEUIL * 100:.1f}%'><span>seuil {pct(SEUIL, 0)}</span></div>
  </div>
  <div class='graduations'><span>0</span><span>25</span><span>50</span><span>75</span><span>100</span></div>
  {reel}
</div>""", unsafe_allow_html=True)


def liste_actions(actions, calme=False):
    items = "".join(f"<li>{escape(a)}</li>" for a in actions)
    st.markdown(f"<ul class='actions{' calme' if calme else ''}'>{items}</ul>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Modèle et données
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
    brut = pd.read_csv(BytesIO(contenu_csv))
    ids, X, statut = preparer_fichier(brut)
    artefact, explainer = charger_modele()
    proba = artefact["pipeline"].predict_proba(X)[:, 1]
    contrib, base = contributions_shap(artefact, explainer, X)
    return ids, X, statut, proba, contrib, base


artefact, explainer = charger_modele()
if artefact is None:
    st.error("Modèle introuvable et fichier BankChurners.csv absent : le modèle ne peut pas être entraîné. "
             "Placez BankChurners.csv dans le dossier de l'application, ou lancez "
             "`python entrainer_modele.py BankChurners.csv`.")
    st.stop()
SEUIL = artefact["seuil"]

# Logo en tête de la barre latérale (commun à toutes les pages)
st.logo(str(DOSSIER / "logo.svg"), size="large")

pages = st.navigation([
    st.Page(lambda: page_portefeuille(), title="Portefeuille", icon=":material/groups:", url_path="portefeuille", default=True),
    st.Page(lambda: page_fiche(), title="Fiche client", icon=":material/person_search:", url_path="fiche-client"),
    st.Page(lambda: page_simulation(), title="Simulation", icon=":material/tune:", url_path="simulation"),
    st.Page(lambda: page_apropos(), title="À propos du modèle", icon=":material/info:", url_path="a-propos"),
])

with st.sidebar:
    fichier = st.file_uploader("Fichier clients (CSV, format BankChurners)", type="csv")
    if fichier is not None:
        contenu, source = fichier.getvalue(), fichier.name
    else:
        contenu, source = (DOSSIER / "clients_demo.csv").read_bytes(), "clients de démonstration (jeu de test)"
    st.caption(f"Données : {source}  \nSeuil d'alerte : {pct(SEUIL)}")

try:
    ids, X, statut, proba, contrib, base = scorer(contenu)
except ValueError as e:
    st.error(f"{e}. Le fichier doit reprendre les colonnes du jeu BankChurners.")
    st.stop()

resultats = pd.DataFrame({"Client": ids, "Probabilité de départ": proba,
                          "Niveau de risque": [niveau_risque(p, SEUIL) for p in proba]}, index=X.index)
resultats["Alerte"] = proba >= SEUIL
resultats["Principaux facteurs de risque"] = [", ".join(raisons(contrib.loc[i])) for i in X.index]
if statut is not None:
    resultats["Statut réel"] = np.where(statut.values == 1, "Parti", "Resté")
resultats = resultats.sort_values("Probabilité de départ", ascending=False)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_portefeuille():
    en_tete("Portefeuille", "Chaque client reçoit une probabilité de départ. Ceux qui dépassent le seuil "
                            "d'alerte sont à contacter en priorité.")
    n, n_alertes = len(resultats), int(resultats["Alerte"].sum())
    bande([
        ("Clients analysés", entier(n), "dans le fichier", ENCRE),
        ("Clients en alerte", entier(n_alertes), f"{pct(n_alertes / n)} du portefeuille", ORANGE),
        ("Départs attendus", entier(round(proba.sum())), "somme des probabilités", ENCRE),
        ("Risque critique", entier((resultats["Niveau de risque"] == "Critique").sum()), "probabilité ≥ 80 %", ROUGE),
    ])
    if statut is not None:
        partis = int((resultats["Statut réel"] == "Parti").sum())
        detectes = int((resultats["Alerte"] & (resultats["Statut réel"] == "Parti")).sum())
        st.markdown(f"<div class='controle'><b>Contrôle avec le statut réel du fichier.</b> {detectes} des {partis} "
                    f"clients partis sont en alerte (rappel de {pct(detectes / partis)}), et {pct(detectes / max(n_alertes, 1))} "
                    f"des alertes concernent des clients réellement partis (précision).</div>", unsafe_allow_html=True)

    st.subheader("Dimensionner une campagne de fidélisation")
    part = st.slider("Part du portefeuille que l'équipe peut contacter", 1, 50, 10, format="%d %%")
    k = max(1, int(round(n * part / 100)))
    cellules = [("Clients à contacter", entier(k), f"les {part} % les plus à risque", ENCRE),
                ("Départs attendus couverts", pct(resultats["Probabilité de départ"].head(k).sum() / proba.sum(), 0),
                 "d'après les probabilités du modèle", ORANGE)]
    if statut is not None:
        reel = (resultats["Statut réel"].head(k) == "Parti").sum() / (resultats["Statut réel"] == "Parti").sum()
        cellules.append(("Départs réels couverts", pct(reel, 0), "contrôle avec le statut réel", BLEU))
    bande(cellules)

    fig = go.Figure(go.Histogram(x=proba * 100, xbins=dict(start=0, end=100, size=2), marker_color=BLEU,
                                 marker_line_width=0,
                                 hovertemplate="Probabilité %{x} %<br>%{y} clients<extra></extra>"))
    fig.add_vline(x=SEUIL * 100, line_dash="dot", line_color=ORANGE, line_width=2,
                  annotation_text=f"seuil {pct(SEUIL, 0)}", annotation_position="top right",
                  annotation_font=dict(color=ORANGE, family=POLICE))
    mise_en_forme(fig, 280)
    fig.update_layout(xaxis_title="Probabilité de départ (%)", yaxis_title="Clients (échelle log)",
                      yaxis_type="log", bargap=0.08)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("Répartition des clients selon leur probabilité de départ : la plupart ont un risque très faible, "
               "une minorité concentre un risque très élevé.")

    st.subheader("Clients à contacter en priorité")
    filtre = st.pills("Niveaux de risque", list(COULEURS_NIVEAU), default=["Critique", "Élevé"], selection_mode="multi")
    tableau = resultats[resultats["Niveau de risque"].isin(filtre or [])].drop(columns="Alerte")
    st.dataframe(tableau, width="stretch", hide_index=True, height=400,
                 column_config={"Probabilité de départ": st.column_config.ProgressColumn(
                     format="percent", min_value=0, max_value=1, color="orange")})
    st.download_button("Télécharger la liste (CSV)", tableau.to_csv(index=False).encode("utf-8-sig"),
                       "clients_a_contacter.csv", "text/csv", icon=":material/download:")


def page_fiche():
    en_tete("Fiche client", "Le score de départ d'un client, ce qui l'explique et les actions envisageables.")
    choix = st.selectbox("Client, du plus au moins risqué", resultats.index,
                         format_func=lambda i: f"{resultats.loc[i, 'Client']}  —  {pct(resultats.loc[i, 'Probabilité de départ'])}"
                                               f"  ({resultats.loc[i, 'Niveau de risque'].lower()})")
    p, niveau, client = resultats.loc[choix, "Probabilité de départ"], resultats.loc[choix, "Niveau de risque"], X.loc[choix]

    g, d = st.columns([1, 1.55], gap="large")
    with g:
        fiche_risque(resultats.loc[choix, "Client"], p, niveau, resultats.loc[choix].get("Statut réel"))
        st.subheader("Pistes d'action")
        actions = pistes_action(contrib.loc[choix], client)
        if p < SEUIL:
            st.markdown(f"<p class='lede' style='margin:0 0 .4rem'>Le client est sous le seuil d'alerte : "
                        f"pas d'action urgente.</p>", unsafe_allow_html=True)
            liste_actions(actions[:1], calme=True)
        else:
            liste_actions(actions)
        st.caption("Règles indicatives associées aux principaux facteurs de risque, à valider avec les équipes commerciales.")
    with d:
        st.subheader("Pourquoi ce score")
        st.plotly_chart(graphique_contributions(contrib.loc[choix], client), width="stretch",
                        config={"displayModeBar": False})
        st.caption("Contributions SHAP du modèle avant calibration (log-odds). Elles s'additionnent pour former le score : "
                   "en orange ce qui augmente le risque, en bleu ce qui le réduit. Seuls l'ordre et le sens des "
                   "contributions sont à interpréter.")

    with st.expander("Toutes les caractéristiques du client"):
        st.dataframe(pd.DataFrame({"Caractéristique": [LIBELLES.get(c, c) for c in X.columns],
                                   "Valeur": [str(client[c]) for c in X.columns],
                                   "Contribution": contrib.loc[choix].round(2).values}),
                     hide_index=True, width="stretch")


def page_simulation():
    en_tete("Simulation", "Modifiez le comportement d'un client et observez l'effet sur son risque de départ, "
                          "par exemple pour estimer l'intérêt d'une action commerciale.")
    candidats = resultats[resultats["Niveau de risque"] == "Élevé"]
    defaut = list(resultats.index).index(candidats.index[-1]) if len(candidats) else 0
    depart = st.selectbox("Client de départ", resultats.index, index=defaut,
                          format_func=lambda i: f"{resultats.loc[i, 'Client']}  —  {pct(resultats.loc[i, 'Probabilité de départ'])}")
    brut = pd.read_csv(BytesIO(contenu)).loc[depart]

    with st.form("simulation", border=True):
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
        st.form_submit_button("Calculer le nouveau risque", type="primary", icon=":material/calculate:")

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

    n_avant, n_apres = niveau_risque(p_avant, SEUIL), niveau_risque(p_apres, SEUIL)
    ecart = (p_apres - p_avant) * 100
    ecart_txt = f"{ecart:+.1f}".replace(".", ",").replace("-", "−") + " points"
    coul_ecart = BLEU if ecart < 0 else (ORANGE if ecart > 0 else GRIS)
    st.markdown(f"""
<div class='avant-apres'>
  <div><div class='note' style='color:{GRIS};font-size:.85rem'>Risque actuel</div>
       <span class='v' style='color:{COULEURS_NIVEAU[n_avant]}'>{pct(p_avant)}</span></div>
  <span class='fleche'>→</span>
  <div><div class='note' style='color:{GRIS};font-size:.85rem'>Risque simulé</div>
       <span class='v' style='color:{COULEURS_NIVEAU[n_apres]}'>{pct(p_apres)}</span></div>
  <span class='ecart' style='color:{coul_ecart}'>{ecart_txt}</span>
  <span class='pastille' style='background:{COULEURS_NIVEAU[n_apres]}'>Risque {n_apres.lower()}</span>
</div>""", unsafe_allow_html=True)
    st.plotly_chart(graphique_contributions(cs.iloc[0], Xs.iloc[0]), width="stretch", config={"displayModeBar": False})
    st.caption("Le taux d'utilisation du crédit est recalculé automatiquement (solde / plafond). Une simulation montre "
               "ce que prédit le modèle, pas l'effet garanti d'une action.")


def page_apropos():
    en_tete("À propos du modèle", "Comment les scores sont calculés, ce qu'ils valent et leurs limites.")
    perf = artefact["performances_test"]
    bande([
        ("PR-AUC", f"{perf['PR-AUC']:.3f}".replace(".", ","), "métrique principale", ENCRE),
        ("ROC-AUC", f"{perf['ROC-AUC']:.3f}".replace(".", ","), "", ENCRE),
        ("Rappel", pct(perf["Rappel"]), "partants détectés", ORANGE),
        ("Précision", pct(perf["Précision"]), "alertes justes", BLEU),
        ("Score de Brier", f"{perf['Brier']:.3f}".replace(".", ","), "qualité des probabilités", ENCRE),
    ])
    st.caption("Performances mesurées sur 2 026 clients jamais vus pendant l'entraînement.")
    g, d = st.columns(2, gap="large")
    with g:
        st.subheader("Fonctionnement")
        st.markdown(f"""
- **Modèle** : {artefact['modele']}.
- **Calibration** : {artefact['calibration']}. Les probabilités affichées se lisent comme de vraies probabilités.
- **Seuil d'alerte** : {pct(SEUIL)}, choisi pour minimiser le coût des erreurs, en supposant qu'un client perdu
  coûte {artefact['cout_FN_FP'][0]} fois plus qu'une action de fidélisation.
- **Explications** : valeurs SHAP (TreeExplainer), calculées sur le modèle avant calibration.
""")
    with d:
        st.subheader("Limites")
        st.markdown("""
- Le modèle est entraîné sur un **jeu de données public** (*Credit Card Customers*, Kaggle). Il doit être ré-entraîné
  et validé sur les données de l'institution avant tout usage réel.
- Les données ne contiennent **pas de dates** : rien ne garantit que les indicateurs d'activité soient mesurés avant la
  décision de départ. Une baisse des performances est à prévoir en conditions réelles.
- Le ratio de coûts (5 pour 1) est une **hypothèse** à remplacer par les chiffres de la banque.
- Les performances doivent être **suivies dans le temps**, avec un ré-entraînement régulier.
- Les pistes d'action sont des **règles indicatives**, pas des recommandations validées.
""")
    st.caption("Versions utilisées pour créer le modèle : " +
               ", ".join(f"{k} {v}" for k, v in artefact["versions"].items()))


pages.run()
