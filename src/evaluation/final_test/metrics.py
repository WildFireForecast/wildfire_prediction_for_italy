"""Berechnet einheitliche Evaluationsmetriken für den finalen Holdout-Test.

Dieses Hilfsmodul stellt die Funktion ``evaluate_predictions`` bereit, um
die Vorhersagewahrscheinlichkeiten aller Modellfamilien auf dem Testset
(2021–2022) konsistent zu validieren und nach denselben Klassifikations-
und Ranking-Kennzahlen auszuwerten.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


def evaluate_predictions(model_name, y_true, y_score):
    """Validiert Vorhersagen und berechnet einheitliche Kennzahlen für ein Modell.

    Args:
        model_name: Eindeutige Bezeichnung des evaluierten Modells.
        y_true: Eindimensionale Sequenz der wahren Binärlabels (0 oder 1).
        y_score: Eindimensionale Sequenz vorhergesagter Wahrscheinlichkeiten
            im Intervall [0, 1].

    Returns:
        Dictionary mit Modellnamen, Sample-Anzahl, Klassifikations- und
        Ranking-Metriken (Accuracy, Balanced Accuracy, Precision, Recall,
        F1, ROC-AUC, Average Precision) sowie den Einträgen der
        Konfusionsmatrix (``tn``, ``fp``, ``fn``, ``tp``).

    Raises:
        ValueError: Falls Dimensionen, Längen, Wertebereiche oder
            Klassenverteilung ungültig sind.
    """

    # -----------------------------------------------------------------------
    # 1. Eingaben in NumPy-Arrays umwandeln und Konsistenz prüfen
    # -----------------------------------------------------------------------
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    if y_true.ndim != 1 or y_score.ndim != 1:
        raise ValueError("Labels und Scores müssen eindimensional sein.")

    if len(y_true) != len(y_score) or len(y_true) == 0:
        raise ValueError("Ungültige Anzahl von Vorhersagen.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Ungültige Klassenlabels.")

    if not np.isfinite(y_score).all():
        raise ValueError("Scores enthalten NaN oder Infinity.")

    if not ((y_score >= 0) & (y_score <= 1)).all():
        raise ValueError("Scores müssen zwischen 0 und 1 liegen.")

    if len(np.unique(y_true)) != 2:
        raise ValueError("ROC-AUC benötigt beide Klassen.")

    # -----------------------------------------------------------------------
    # 2. Binärvorhersagen bei Schwellenwert 0.5 und Konfusionsmatrix berechnen
    # -----------------------------------------------------------------------
    y_pred = (y_score >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    # -----------------------------------------------------------------------
    # 3. Gesamtes Kennzahlen-Dictionary zusammenstellen und zurückgeben
    # -----------------------------------------------------------------------
    return {
        "model": model_name,
        "samples": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "average_precision": average_precision_score(
            y_true, y_score
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }