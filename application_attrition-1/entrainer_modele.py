# -*- coding: utf-8 -*-
"""Ré-entraîne le modèle final et crée modele_attrition.joblib.

À lancer une fois, dans votre propre environnement, avant de démarrer l'application :
    python entrainer_modele.py BankChurners.csv

Pourquoi ? Un fichier .joblib ne se recharge de façon fiable qu'avec les mêmes versions
de scikit-learn que celles qui l'ont créé. Ce script reproduit exactement le protocole
des notebooks 02 et 03 (mêmes variables, même découpage, mêmes hyperparamètres,
même calibration, même seuil) avec les versions installées chez vous. Durée : 1 à 2 minutes.
"""
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from attrition_utils import HGB_OPT, VAR_CAT, creer_preprocesseur, preparer_fichier

SEED = 42
C_FN, C_FP = 5, 1


def main(chemin, sortie="modele_attrition.joblib", n_jobs=-1):
    t0 = time.time()
    _, X, y = preparer_fichier(pd.read_csv(chemin))
    if y is None:
        sys.exit("Le fichier doit contenir la colonne Attrition_Flag (ou Churn) pour entraîner le modèle.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    def pipeline(est):
        return Pipeline([("prepro", creer_preprocesseur(X_train.columns)), ("modele", est)])

    base = HistGradientBoostingClassifier(random_state=SEED, **HGB_OPT)
    calibre = pipeline(CalibratedClassifierCV(clone(base), method="isotonic", cv=5))

    # Seuil métier sur les prédictions hors-pli de l'entraînement
    p_oof = cross_val_predict(clone(calibre), X_train, y_train, cv=cv5, method="predict_proba", n_jobs=n_jobs)[:, 1]
    seuils = np.round(np.arange(0.001, 0.99, 0.001), 3)
    yv = y_train.values
    couts = [C_FN * ((p_oof < s) & (yv == 1)).sum() + C_FP * ((p_oof >= s) & (yv == 0)).sum() for s in seuils]
    seuil = float(seuils[int(np.argmin(couts))])

    calibre.fit(X_train, y_train)
    explicable = pipeline(clone(base)).fit(X_train, y_train)

    p = calibre.predict_proba(X_test)[:, 1]
    pred = (p >= seuil).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    perf = {"PR-AUC": average_precision_score(y_test, p), "ROC-AUC": roc_auc_score(y_test, p),
            "F1": f1_score(y_test, pred), "Rappel": recall_score(y_test, pred),
            "Précision": precision_score(y_test, pred), "Brier": brier_score_loss(y_test, p),
            "Faux négatifs": int(fn), "Faux positifs": int(fp), "Coût": int(C_FN * fn + C_FP * fp)}

    artefact = {
        "pipeline": calibre,
        "pipeline_explicable": explicable,
        "seuil": seuil,
        "modele": "Gradient Boosting (HistGradientBoostingClassifier) optimisé et calibré",
        "hyperparametres": HGB_OPT,
        "calibration": "isotonique (CalibratedClassifierCV, cv=5)",
        "variables_entree": list(X_train.columns),
        "variables_categorielles": VAR_CAT,
        "cout_FN_FP": (C_FN, C_FP),
        "performances_test": perf,
        "taille_entrainement": len(X_train),
        "taille_test": len(X_test),
        "versions": {"python": sys.version.split()[0], "sklearn": sklearn.__version__},
    }
    joblib.dump(artefact, sortie)
    print(f"Modèle enregistré : {sortie}  ({time.time() - t0:.0f} s)")
    print(f"Seuil métier : {seuil:.3f}")
    print("Performances sur le test : " + ", ".join(f"{k} = {v:.3f}" if isinstance(v, float) else f"{k} = {v}"
                                                   for k, v in perf.items()))
    return artefact


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "BankChurners.csv")
