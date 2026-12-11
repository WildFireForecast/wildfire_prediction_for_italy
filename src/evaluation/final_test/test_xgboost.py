"""Führt die Modellprüfung und finale Testevaluation für XGBoost (2A/2B) durch.

Dieses Skript prüft im Standardmodus (ohne ``--execute``) die gespeicherten,
getunten XGBoost-Modelle (``2A`` mit 27 Basisfeatures, ``2B`` mit 41 Features
inkl. 14 aggregierter Zeitreihen-Features) gegen die Trainings-Feature-Reihenfolge,
ohne Testdaten zu laden. Mit dem Argument ``--execute`` und aktiver Freigabe
über ``test_guard`` werden bei Bedarf die 2B-Testfeatures konsistent zum
Training erzeugt, beide Modelle auf den Holdout-Testdaten (2021–2022)
ausgewertet und die Vorhersagen sowie ``xgboost_test_metrics.csv`` unter
``reports/final_test/`` gespeichert.
"""

from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd

from metrics import evaluate_predictions
from test_guard import require_final_test_approval


# ---------------------------------------------------------------------------
# 1. Projektpfade und Konstanten für Sequenzlänge und Trockenheit definieren
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]

DATA = ROOT / "data/processed/provisional"
BASELINE = DATA / "baseline"
FEATURE_2B = DATA / "xgboost_2B"

MODELS_DIR = ROOT / "models/xgboost/tuned"
REPORTS = ROOT / "reports/final_test"

SEQ_LEN = 59
DRY_THRESHOLD = 0.001


# ---------------------------------------------------------------------------
# 2. Modellkonfiguration für getuntes XGBoost 2A und 2B festlegen
# ---------------------------------------------------------------------------
MODELS = {
    "2A": {
        "model": MODELS_DIR / "xgboost_2A_tuned.joblib",
        "train": BASELINE / "train_X_with_lst.csv",
        "test": BASELINE / "test_X_with_lst.csv",
        "features": 27,
    },
    "2B": {
        "model": MODELS_DIR / "xgboost_2B_tuned.joblib",
        "train": FEATURE_2B / "train_X.csv",
        "test": FEATURE_2B / "test_X.csv",
        "features": 41,
    },
}


# ---------------------------------------------------------------------------
# 3. Feature-Engineering-Spezifikation für XGBoost 2B (identisch zum Training)
# ---------------------------------------------------------------------------
NEW_FEATURES = {
    "tp_sum_7d": ("tp", "sum", 7),
    "tp_sum_14d": ("tp", "sum", 14),
    "tp_sum_30d": ("tp", "sum", 30),

    "t2m_mean_7d": ("t2m", "mean", 7),
    "t2m_max_7d": ("t2m", "max", 7),
    "t2m_mean_30d": ("t2m", "mean", 30),
    "t2m_max_30d": ("t2m", "max", 30),

    "smi_mean_7d": ("smi", "mean", 7),
    "smi_mean_30d": ("smi", "mean", 30),

    "rh_mean_7d": ("rh", "mean", 7),
    "rh_mean_30d": ("rh", "mean", 30),

    "wind_speed_mean_7d": (
        "wind_speed", "mean", 7
    ),

    "dry_days_30d": ("tp", "dry_days", 30),
    "dry_streak_59d": ("tp", "dry_streak", 59),
}


# ---------------------------------------------------------------------------
# 4. Zeitreihen-Feature-Berechnung (identisch zu prepare_features_2B.py)
# ---------------------------------------------------------------------------
def calculate_feature(group, column, operation, days):
    """Berechnet ein einzelnes aggregiertes Zeitreihen-Feature für ein Sample.

    Args:
        group: Nach ``time_idx`` sortierter DataFrame eines einzelnen Samples.
        column: Name der auszuwertenden Eingangsspalte (z. B. ``tp``, ``t2m``).
        operation: Aggregationsart (``sum``, ``mean``, ``max``, ``dry_days``
            oder ``dry_streak``).
        days: Anzahl der letzten Tage am Ende der 59-Tage-Sequenz.

    Returns:
        Berechneter numerischer Feature-Wert oder ``np.nan``, falls die
        Teilsequenz unvollständig ist oder fehlende Werte enthält.

    Raises:
        ValueError: Falls eine unbekannte Aggregationsart übergeben wird.
    """

    values = group[column].tail(days)

    if len(values) != days or values.isna().any():
        return np.nan

    if column == "tp":
        values = values.clip(lower=0)

    if operation == "sum":
        return float(values.sum())

    if operation == "mean":
        return float(values.mean())

    if operation == "max":
        return float(values.max())

    if operation == "dry_days":
        return int((values < DRY_THRESHOLD).sum())

    if operation == "dry_streak":
        dry = values < DRY_THRESHOLD
        streak = 0

        for is_dry in reversed(dry.to_numpy()):
            if is_dry:
                streak += 1
            else:
                break

        return int(streak)

    raise ValueError(
        f"Unbekannte Feature-Operation: {operation}"
    )


# ---------------------------------------------------------------------------
# 5. Hilfsfunktionen zur Prüfung von Modell und Feature-Reihenfolge
# ---------------------------------------------------------------------------
def get_features(settings):
    """Liest die erwartete Feature-Reihenfolge aus der Trainingsdatei aus.

    Args:
        settings: Konfigurations-Dictionary der Modellvariante aus ``MODELS``.

    Returns:
        Liste der Feature-Spaltennamen in der Trainingsreihenfolge.

    Raises:
        ValueError: Falls die Anzahl Spalten von der Konfiguration abweicht.
    """

    columns = pd.read_csv(
        settings["train"],
        nrows=0,
        index_col="sample_id",
    ).columns.tolist()

    if len(columns) != settings["features"]:
        raise ValueError(
            "Feature-Anzahl weicht vom Training ab."
        )

    return columns


def load_checked_model(name):
    """Lädt ein gespeichertes XGBoost-Modell und prüft dessen Feature-Signatur.

    Args:
        name: Modellschlüssel (``2A`` oder ``2B``).

    Returns:
        Tupel ``(model, features)`` mit geladenem Modell und geprüfter
        Feature-Liste.

    Raises:
        TypeError: Falls ``predict_proba`` am geladenen Modell fehlt.
        ValueError: Falls Feature-Anzahl oder Booster-Feature-Reihenfolge
            nicht mit dem Training übereinstimmen.
    """

    settings = MODELS[name]

    model = joblib.load(settings["model"])
    features = get_features(settings)

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            f"{name}: predict_proba fehlt."
        )

    if model.n_features_in_ != len(features):
        raise ValueError(
            f"{name}: Feature-Anzahl stimmt nicht."
        )

    booster_features = model.get_booster().feature_names

    if booster_features is not None:
        if list(booster_features) != features:
            raise ValueError(
                f"{name}: Feature-Reihenfolge stimmt nicht."
            )

    return model, features


# ---------------------------------------------------------------------------
# 6. Sichere Modellprüfung ohne Zugriff auf Testdaten
# ---------------------------------------------------------------------------
def check_models():
    """Prüft beide gespeicherten XGBoost-Modelle ohne Laden von Testdaten."""

    print("=" * 60)
    print("XGBOOST - MODELLPRÜFUNG")
    print("=" * 60)

    for name in MODELS:

        print(f"\nPrüfe Modell {name} ...")

        model, features = load_checked_model(name)

        print("Modell geladen: OK")
        print("Feature-Reihenfolge: OK")
        print("Features:", len(features))
        print("Vorhersagefunktion vorhanden: OK")

    print("\nBeide XGBoost-Modelle erfolgreich geprüft.")
    print("Keine Testdaten verwendet.")


# ---------------------------------------------------------------------------
# 7. Testfeatures für XGBoost 2B prüfen oder konsistent erzeugen
# ---------------------------------------------------------------------------
def prepare_test_features_2B():
    """Lädt oder erzeugt die 41 Testfeatures für XGBoost 2B nach Freigabe.

    Gleicht ``input_config.json`` und ``feature_config.json`` gegen die
    lokale Feature-Definition ab, liest bereits vorhandene Testfeatures ein
    (ohne sie zu überschreiben) oder berechnet die 14 zusätzlichen
    Zeitreihen-Features aus ``test_sequences.csv`` und speichert das Ergebnis
    unter ``data/processed/provisional/xgboost_2B/test_X.csv``.

    Returns:
        Validierter DataFrame ``X`` mit 775 Testsamples und 41 Features.

    Raises:
        RuntimeError: Falls die finale Testevaluation nicht freigegeben ist.
        ValueError: Falls Konfiguration, Sequenzen, Sample-IDs oder
            Feature-Reihenfolge nicht mit dem Training übereinstimmen.
        FileExistsError: Falls die Ausgabedatei unmittelbar vor dem Schreiben
            bereits existiert.
    """

    require_final_test_approval()

    print("\nPrüfe XGBoost 2B Testfeatures ...")

    config = json.loads(
        (DATA / "input_config.json").read_text(
            encoding="utf-8"
        )
    )

    original_features = config["features_with_lst"]

    expected_features = (
        original_features + list(NEW_FEATURES)
    )

    # Bestehende Trainingskonfiguration gegen lokale Definition prüfen.
    feature_config = json.loads(
        (FEATURE_2B / "feature_config.json").read_text(
            encoding="utf-8"
        )
    )

    if feature_config["original_features"] != original_features:
        raise ValueError(
            "Originalfeatures stimmen nicht überein."
        )

    saved_features = {
        name: tuple(values)
        for name, values in feature_config[
            "engineered_features"
        ].items()
    }

    if saved_features != NEW_FEATURES:
        raise ValueError(
            "Feature Engineering weicht vom Training ab."
        )

    if not np.isclose(
        feature_config["dry_threshold_m"],
        DRY_THRESHOLD,
    ):
        raise ValueError(
            "Trockenheitsgrenze stimmt nicht überein."
        )

    training_features = get_features(MODELS["2B"])

    if training_features != expected_features:
        raise ValueError(
            "Feature-Reihenfolge weicht vom Training ab."
        )

    output_path = MODELS["2B"]["test"]

    # Bereits vorhandene Testfeature-Datei prüfen und nicht überschreiben.
    if output_path.exists():

        X = pd.read_csv(
            output_path,
            index_col="sample_id",
        ).sort_index()

        validate_test_features_2B(
            X, expected_features
        )

        print("Vorhandene Testfeatures geprüft: OK")

        return X

    # Testsequenzen laden und Vollständigkeit der 59 Tage prüfen.
    sequences = pd.read_csv(
        DATA / "test_sequences.csv"
    )

    if sequences.duplicated(
        ["sample_id", "time_idx"]
    ).any():
        raise ValueError(
            "Doppelte Zeitindizes gefunden."
        )

    sequences = sequences.sort_values(
        ["sample_id", "time_idx"]
    )

    valid = sequences.groupby(
        "sample_id"
    )["time_idx"].agg(
        lambda values: np.array_equal(
            values.to_numpy(),
            np.arange(SEQ_LEN),
        )
    )

    if not valid.all():
        raise ValueError(
            "Unvollständige Testsequenzen."
        )

    # 27 bestehende Basisfeatures laden und gegen Sequenzen abgleichen.
    baseline = pd.read_csv(
        BASELINE / "test_X_with_lst.csv",
        index_col="sample_id",
    ).sort_index()

    if baseline.index.has_duplicates:
        raise ValueError(
            "Doppelte Test-Sample-IDs."
        )

    if list(baseline.columns) != original_features:
        raise ValueError(
            "Baseline-Features stimmen nicht."
        )

    if set(sequences["sample_id"]) != set(baseline.index):
        raise ValueError(
            "Sample-IDs der Sequenzen stimmen nicht."
        )

    # 14 zusätzliche Zeitreihen-Features pro Sample berechnen.
    records = []

    for sample_id, group in sequences.groupby(
        "sample_id"
    ):

        record = {"sample_id": sample_id}

        for name, (
            column,
            operation,
            days,
        ) in NEW_FEATURES.items():

            record[name] = calculate_feature(
                group,
                column,
                operation,
                days,
            )

        records.append(record)

    engineered = (
        pd.DataFrame(records)
        .set_index("sample_id")
        .sort_index()
    )

    if not engineered.index.equals(baseline.index):
        raise ValueError(
            "Sample-IDs stimmen nicht überein."
        )

    # 27 Basisfeatures mit 14 aggregierten Features zu 41 Features verbinden.
    X = baseline.join(
        engineered,
        validate="one_to_one",
    )

    validate_test_features_2B(
        X, expected_features
    )

    FEATURE_2B.mkdir(
        parents=True,
        exist_ok=True,
    )

    if output_path.exists():
        raise FileExistsError(
            "Testdatei existiert bereits."
        )

    X.to_csv(output_path)

    print("Testfeatures erstellt: OK")
    print("Samples:", len(X))
    print("Features:", X.shape[1])
    print("Datei:", output_path)

    return X


# ---------------------------------------------------------------------------
# 8. Validierung der erstellten oder geladenen 2B-Testfeatures
# ---------------------------------------------------------------------------
def validate_test_features_2B(X, expected_features):
    """Prüft Integrität, Dimension, Spaltenreihenfolge und Werte von X (2B).

    Args:
        X: Feature-DataFrame für die Testevaluation von XGBoost 2B.
        expected_features: Erwartete Liste der 41 Spaltennamen.

    Raises:
        ValueError: Falls Sample-IDs, Spalten, Dimension ``(775, 41)`` oder
            numerische Werte ungültig sind.
    """

    if X.empty or X.index.has_duplicates:
        raise ValueError(
            "Ungültige Test-Sample-IDs."
        )

    if list(X.columns) != expected_features:
        raise ValueError(
            "Falsche Feature-Reihenfolge."
        )

    if X.shape != (775, 41):
        raise ValueError(
            "Erwartet werden 775 Samples mit 41 Features."
        )

    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError(
            "Unendliche Feature-Werte gefunden."
        )


# ---------------------------------------------------------------------------
# 9. Finale Testevaluation auf den Holdout-Daten (2021–2022)
# ---------------------------------------------------------------------------
def run_final_evaluation():
    """Evaluiert die getunten XGBoost-Modelle 2A und 2B einmalig auf dem Testset.

    Prüft vor jeglichem Testdatenzugriff die zentrale Freigabe sowie das
    CLI-Flag ``--execute``, bereitet die 2B-Testfeatures vor, berechnet die
    Testmetriken beider Modelle und speichert die Vorhersagen sowie
    ``xgboost_test_metrics.csv`` unter ``reports/final_test/``.

    Raises:
        RuntimeError: Falls die Freigabe fehlt oder ``--execute`` nicht
            übergeben wurde.
        ValueError: Falls Labels, Sample-IDs, Feature-Spalten oder Werte
            ungültig sind.
    """

    # Sperre vor jeglichem Zugriff auf Testdaten prüfen.
    require_final_test_approval()

    if "--execute" not in sys.argv:
        raise RuntimeError(
            "Für den Test ist --execute erforderlich."
        )

    print("=" * 60)
    print("XGBOOST - FINALE TESTEVALUATION")
    print("=" * 60)

    # Fehlende 2B-Testfeatures bei Bedarf konsistent erstellen.
    X_2B = prepare_test_features_2B()

    y = pd.read_csv(
        BASELINE / "test_y.csv",
        index_col="sample_id",
    )["label"].sort_index()

    if y.empty or y.index.has_duplicates:
        raise ValueError(
            "Ungültige Testlabels."
        )

    if not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError(
            "Testlabels müssen beide Klassen enthalten."
        )

    if len(y) != 775:
        raise ValueError(
            "Unerwartete Anzahl Testlabels."
        )

    results = []
    prediction_files = {}

    for name, settings in MODELS.items():

        print(f"\nEvaluiere Modell {name} ...")

        model, features = load_checked_model(name)

        if name == "2B":
            X = X_2B
        else:
            X = pd.read_csv(
                settings["test"],
                index_col="sample_id",
            ).sort_index()

        if X.index.has_duplicates:
            raise ValueError(
                f"{name}: Doppelte Sample-IDs."
            )

        if not X.index.equals(y.index):
            raise ValueError(
                f"{name}: Sample-IDs stimmen nicht überein."
            )

        if list(X.columns) != features:
            raise ValueError(
                f"{name}: Feature-Reihenfolge stimmt nicht."
            )

        if np.isinf(X.to_numpy(dtype=float)).any():
            raise ValueError(
                f"{name}: Unendliche Feature-Werte."
            )

        # Gespeichertes Modell direkt anwenden (keine neue Anpassung).
        scores = model.predict_proba(X)[:, 1]

        metrics = evaluate_predictions(
            name,
            y.to_numpy(),
            scores,
        )

        metrics["version"] = "tuned"
        results.append(metrics)

        predictions = (scores >= 0.5).astype(int)

        prediction_df = pd.DataFrame(
            {
                "label": y.to_numpy(),
                "score": scores,
                "prediction": predictions,
            },
            index=y.index,
        )

        prediction_df.index.name = "sample_id"
        prediction_files[name] = prediction_df

        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"F1-Score: {metrics['f1']:.4f}")

    # Vorhersagen und Metriken unter reports/final_test/ speichern.
    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name, df in prediction_files.items():
        df.to_csv(
            REPORTS / f"{name}_test_predictions.csv"
        )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORTS / "xgboost_test_metrics.csv",
        index=False,
    )

    print("\nXGBOOST - TEST ABGESCHLOSSEN")
    print(results_df.to_string(index=False))
    print("\nErgebnisse:", REPORTS)


# ---------------------------------------------------------------------------
# 10. Programmstart und Modussteuerung
# ---------------------------------------------------------------------------
def main():
    """Startet je nach CLI-Argument die Modellprüfung oder die Testevaluation."""

    if "--execute" not in sys.argv:
        check_models()
        return

    run_final_evaluation()


if __name__ == "__main__":
    main()