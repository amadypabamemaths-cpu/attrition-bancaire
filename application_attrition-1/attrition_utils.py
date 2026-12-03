# -*- coding: utf-8 -*-
"""Fonctions partagées par l'application et le script d'entraînement.

Elles reprennent exactement les transformations des notebooks 02 et 03, pour que
le modèle reçoive en production des données préparées comme à l'entraînement.
"""
import numpy as np
import pandas as pd

# Variables attendues dans un fichier client (format du jeu BankChurners)
VARIABLES_BRUTES = [
    "Customer_Age", "Gender", "Dependent_count", "Education_Level", "Marital_Status",
    "Income_Category", "Card_Category", "Months_on_book", "Total_Relationship_Count",
    "Months_Inactive_12_mon", "Contacts_Count_12_mon", "Credit_Limit", "Total_Revolving_Bal",
    "Avg_Open_To_Buy", "Total_Amt_Chng_Q4_Q1", "Total_Trans_Amt", "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1", "Avg_Utilization_Ratio",
]
VAR_CAT = ["Gender", "Education_Level", "Marital_Status", "Income_Category", "Card_Category"]
VAR_LOG = ["Credit_Limit", "Total_Trans_Amt", "Total_Amt_Chng_Q4_Q1", "Total_Ct_Chng_Q4_Q1",
           "Montant_moyen_transaction"]

# Hyperparamètres optimisés (notebook 02, section 7 ; confirmés par le notebook 03)
HGB_OPT = dict(class_weight=None, l2_regularization=0.006490003020716538, learning_rate=0.2569874047433389,
               max_iter=426, max_leaf_nodes=36, min_samples_leaf=37)

LIBELLES = {
    "Customer_Age": "Âge",
    "Gender": "Sexe",
    "Dependent_count": "Personnes à charge",
    "Education_Level": "Niveau d'études",
    "Marital_Status": "Situation familiale",
    "Income_Category": "Tranche de revenu",
    "Card_Category": "Type de carte",
    "Months_on_book": "Ancienneté (mois)",
    "Total_Relationship_Count": "Nombre de produits détenus",
    "Months_Inactive_12_mon": "Mois d'inactivité (12 mois)",
    "Contacts_Count_12_mon": "Contacts avec la banque (12 mois)",
    "Credit_Limit": "Plafond de crédit",
    "Total_Revolving_Bal": "Solde renouvelable",
    "Total_Amt_Chng_Q4_Q1": "Évolution du montant (T4/T1)",
    "Total_Trans_Amt": "Montant des transactions (12 mois)",
    "Total_Trans_Ct": "Nombre de transactions (12 mois)",
    "Total_Ct_Chng_Q4_Q1": "Évolution du nombre de transactions (T4/T1)",
    "Avg_Utilization_Ratio": "Taux d'utilisation du crédit",
    "Montant_moyen_transaction": "Montant moyen par transaction",
    "Solde_Nul": "Solde renouvelable nul",
    "Transactions_par_mois_actif": "Transactions par mois actif",
    "Produits_par_annee": "Produits par année d'ancienneté",
    "Anciennete_36": "Ancienneté égale à 36 mois",
}

# Pistes d'action associées aux principaux facteurs de risque (règles indicatives)
ACTIONS = {
    "activite": "Relancer l'usage de la carte : offre de remboursement (cashback) ou bonus sur les prochaines transactions.",
    "baisse": "Appeler le client pour comprendre la baisse récente d'activité (concurrence, insatisfaction, changement de situation).",
    "solde_faible": "Proposer un taux promotionnel ou une facilité de paiement sur le crédit renouvelable.",
    "solde_plafond": "Proposer un échelonnement du solde ou un réexamen du plafond de crédit.",
    "produits": "Vente croisée : proposer un deuxième produit (épargne, assurance, compte courant).",
    "inactivite": "Contact proactif du conseiller pour réactiver le client après sa période d'inactivité.",
    "contacts": "Traiter en priorité les demandes ou réclamations en cours ; rappel par un conseiller expérimenté.",
    "gros_achats": "Encourager l'usage au quotidien (paiement sans contact, prélèvements, abonnements).",
    "plafond": "Réexaminer le plafond de crédit, jugé peut-être insuffisant par le client.",
}
FACTEUR_ACTION = {
    "Total_Trans_Ct": "activite", "Transactions_par_mois_actif": "activite", "Total_Trans_Amt": "activite",
    "Total_Ct_Chng_Q4_Q1": "baisse", "Total_Amt_Chng_Q4_Q1": "baisse",
    "Total_Relationship_Count": "produits", "Produits_par_annee": "produits",
    "Months_Inactive_12_mon": "inactivite", "Contacts_Count_12_mon": "contacts",
    "Montant_moyen_transaction": "gros_achats", "Credit_Limit": "plafond",
}


def construire_variables(d):
    """Feature engineering identique aux notebooks 02 et 03."""
    d = d.copy()
    d = d.drop(columns=["Avg_Open_To_Buy"], errors="ignore")
    d["Card_Category"] = d["Card_Category"].replace({"Silver": "Premium", "Gold": "Premium", "Platinum": "Premium"})
    d["Montant_moyen_transaction"] = d["Total_Trans_Amt"] / d["Total_Trans_Ct"]
    d["Solde_Nul"] = (d["Total_Revolving_Bal"] == 0).astype(int)
    d["Transactions_par_mois_actif"] = d["Total_Trans_Ct"] / np.clip(12 - d["Months_Inactive_12_mon"], 1, None)
    d["Produits_par_annee"] = d["Total_Relationship_Count"] / (np.clip(d["Months_on_book"], 1, None) / 12)
    d["Anciennete_36"] = (d["Months_on_book"] == 36).astype(int)
    return d


def creer_preprocesseur(colonnes):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
    cat = [c for c in VAR_CAT if c in colonnes]
    log = [c for c in VAR_LOG if c in colonnes]
    num = [c for c in colonnes if c not in cat + log]
    return ColumnTransformer([
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), cat),
        ("log", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("std", StandardScaler())]), log),
        ("num", StandardScaler(), num),
    ])


def preparer_fichier(brut):
    """Fichier client au format BankChurners -> (identifiants, variables du modèle, statut réel ou None).

    Accepte le fichier Kaggle d'origine, le fichier nettoyé du notebook 01 ou un extrait.
    Lève une ValueError lisible si des colonnes manquent.
    """
    brut = brut[[c for c in brut.columns if not c.startswith("Naive_Bayes")]].copy()
    manquantes = [c for c in VARIABLES_BRUTES if c not in brut.columns and c != "Avg_Open_To_Buy"]
    if manquantes:
        raise ValueError("Colonnes manquantes dans le fichier : " + ", ".join(manquantes))
    ids = brut["CLIENTNUM"].astype(str) if "CLIENTNUM" in brut.columns else pd.Series(
        [f"Client {i + 1}" for i in range(len(brut))], index=brut.index)
    statut = None
    if "Attrition_Flag" in brut.columns:
        statut = (brut["Attrition_Flag"] == "Attrited Customer").astype(int)
    elif "Churn" in brut.columns:
        statut = brut["Churn"].astype(int)
    X = construire_variables(brut[[c for c in VARIABLES_BRUTES if c in brut.columns]])
    return ids.values, X, statut


def contributions_shap(artefact, explainer, X):
    """Valeurs SHAP regroupées par variable d'origine (log-odds du modèle non calibré)."""
    prepro = artefact["pipeline_explicable"].named_steps["prepro"]
    X_enc = prepro.transform(X)
    noms = prepro.get_feature_names_out()
    sv = explainer.shap_values(X_enc)
    if isinstance(sv, list):
        sv = sv[1]
    if sv.ndim == 3:
        sv = sv[:, :, 1]

    def origine(col):
        groupe, nom = col.split("__", 1)
        return next(v for v in VAR_CAT if nom.startswith(v)) if groupe == "cat" else nom

    contrib = pd.DataFrame(sv, columns=noms, index=X.index).T.groupby([origine(c) for c in noms]).sum().T
    base = float(np.atleast_1d(explainer.expected_value)[-1])

    # Contrôle d'additivité : valeur de base + somme des contributions regroupées
    # = score du modèle non calibré en log-odds. Garantit que le regroupement par
    # variable d'origine n'a rien perdu ni compté deux fois.
    log_odds = artefact["pipeline_explicable"].named_steps["modele"].decision_function(X_enc)
    ecart = np.abs(base + contrib.sum(axis=1).values - log_odds).max()
    if ecart > 1e-6:
        raise RuntimeError(f"Contrôle d'additivité SHAP échoué (écart maximal = {ecart:.2e})")
    return contrib[list(X.columns)], base


def niveau_risque(p, seuil):
    if p >= 0.80:
        return "Critique"
    if p >= seuil:
        return "Élevé"
    if p >= seuil / 4:
        return "À surveiller"
    return "Faible"


def raisons(contrib_client, n=3):
    """Les n variables qui augmentent le plus le risque, en clair."""
    positives = contrib_client[contrib_client > 0].sort_values(ascending=False).head(n)
    return [LIBELLES.get(v, v) for v in positives.index]


def pistes_action(contrib_client, client, n=3):
    """Pistes d'action déduites des principaux facteurs de risque du client."""
    actions = []
    for v in contrib_client[contrib_client > 0].sort_values(ascending=False).index:
        if v in ("Total_Revolving_Bal", "Avg_Utilization_Ratio", "Solde_Nul"):
            cle = "solde_plafond" if client["Total_Revolving_Bal"] >= 2000 else "solde_faible"
        else:
            cle = FACTEUR_ACTION.get(v)
        if cle and ACTIONS[cle] not in actions:
            actions.append(ACTIONS[cle])
        if len(actions) == n:
            break
    return actions
