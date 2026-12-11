# Code-Struktur und Ausführungsreihenfolge (`src/`)

Dieses Verzeichnis enthält die gesamte Daten-, Trainings-, Tuning- und Evaluationspipeline für das Projekt **WildFireForecast (Italien)**. Alle Skripte werden aus dem Projekt-Stammverzeichnis ausgeführt (z. B. `python src/preprocessing/01_filter_italy.py`).

## Überblick über die Pipeline-Phasen

1. **Datenaufbereitung (`src/preprocessing/`)** – Filterung auf Italien, Qualitätsprüfung, zeitlicher Split und Erstellung der Eingabedatensätze.
2. **Validierungs- & Leakage-Checks (`src/validation_checks/`)** – Überprüfung des Zieltags (`time_idx=59`) und der zeitlichen Label-Konsistenz.
3. **Modelltraining & Tuning (`src/models/`)** – Training und Hyperparameter-Tuning der vier Modellfamilien (Logistic Regression, XGBoost, LSTM, Transformer; insgesamt 8 Varianten) auf Train/Validation.
4. **Validation-Vergleich (`src/evaluation/`)** – Modellvergleich auf dem Validation-Set (2020) als Grundlage für die Modellauswahl.
5. **Finaler Holdout-Test (`src/evaluation/final_test/`)** – Einmalige, abschliessende Evaluation auf dem zurückgehaltenen Testset (2021–2022) sowie Generierung der Abschlussgrafiken.

---

## 1. Datenaufbereitung (`src/preprocessing/`)

Die Skripte sind chronologisch nummeriert und bauen direkt aufeinander auf:

| Schritt | Skript | Aufgabe & zentrale Artefakte |
| :--- | :--- | :--- |
| 1 | `01_filter_italy.py` | Filtert die Rohdaten räumlich auf Italien und speichert `positives_italy.csv` sowie `negatives_italy.csv` unter `data/interim/`. |
| 2 | `02_check_data.py` | Prüft Struktur, Sample-Anzahl, Zeitreihenlänge (60 Tage) und Datenqualität der gefilterten Italien-Dateien. |
| 3 | `03_split_samples.py` | Erstellt den zeitlichen Split (Train: 2006–2019, Validation: 2020, Test: 2021–2022) und schliesst grenzüberschreitende Zeitreihen aus (`data/processed/sample_split.csv`, `samples_excluded_split_boundary.csv`). |
| 4 | `04_prepare_inputs.py` | Trennt den Zieltag (`time_idx=59`) sowie alle Brandspalten ab und speichert die 59-Tage-Eingabesequenzen (`time_idx=0–58`) sowie `input_config.json` unter `data/processed/provisional/`. |
| 5 | `05_build_baseline_tables.py` | Extrahiert den letzten Eingabetag (`time_idx=58`) für tabellarische Baselines (mit und ohne LST-Merkmale) nach `data/processed/provisional/baseline/`. |

---

## 2. Validierungs- und Leakage-Checks (`src/validation_checks/`)

Diese Audit-Skripte können direkt nach Schritt 1 (`01_filter_italy.py`) ausgeführt werden und dokumentieren die zeitliche Integrität der Zieldefinition:

| Skript | Aufgabe |
| :--- | :--- |
| `07_check_target_day.py` | Ermittelt pro positivem Sample den frühesten Zeitindex mit Brandinformation zur Prüfung der Zieltag-Annahme (`time_idx=59`). |
| `08_check_labels.py` | Prüft `ignition_points`, `burned_areas` und `burned_area_has` am Zieltag (`time_idx=59`) für positive und negative Samples. |
| `09_check_label_over_time.py` | Prüft die zeitliche Konstanz von `burned_area_has` über alle 60 Tage sowie die positiven Werte an den Tagen 0, 58 und 59. |
| `10_audit_target_timing.py` | Erstellt das vollständige Sample-Audit zur zeitlichen Brandzuordnung und speichert `reports/validation_checks/target_timing_audit.csv`. |

---

## 3. Modelltraining, Feature Engineering & Tuning (`src/models/`)

Alle Modelle nutzen ausschliesslich die Trainingsdaten (2006–2019) für das Fitting und die Validierungsdaten (2020) für Modellauswahl und Hyperparameter-Tuning.

### Logistic Regression (`src/models/logistic_regression/`)
* `06_train_logistic.py` – Trainiert die linearen Baseline-Varianten (1A ohne LST, 1B mit LST) auf den tabellarischen Daten aus `05_build_baseline_tables.py`.

### XGBoost (`src/models/xgboost/`)
* `train_xgboost_2A.py` – Trainiert XGBoost 2A auf den tabellarischen Eingaben des letzten Eingabetages.
* `analyze_xgboost_2A.py` – Analysiert Ergebnisse und Merkmalswichtigkeiten von XGBoost 2A.
* `prepare_features_2B.py` – Berechnet aggregierte Zeitreihen-Features aus den 59-Tage-Sequenzen für XGBoost 2B.
* `train_xgboost_2B.py` – Trainiert XGBoost 2B auf den erweiterten Zeitreihen-Features.
* `analyze_xgboost_2B.py` – Analysiert Ergebnisse und Merkmalswichtigkeiten von XGBoost 2B.
* `tuning/tune_xgboost.py` – Führt das Hyperparameter-Tuning für XGBoost auf dem Validation-Set durch.
* `tuning/evaluate_tuned_xgboost.py` – Wertet die getunten XGBoost-Modelle aus.

### LSTM (`src/models/lstm/`)
* `train_lstm.py` – Trainiert die LSTM-Sequenzmodelle auf den 59-Tage-Eingabesequenzen.
* `tuning/tune_lstm.py` – Führt das Hyperparameter-Tuning für die LSTM-Architektur auf dem Validation-Set durch.

### Transformer (`src/models/transformer/`)
* `train_transformer_4A.py` – Trainiert die Transformer-Variante 4A auf den 59-Tage-Sequenzen.
* `train_transformer_4B.py` – Trainiert die erweiterte Transformer-Variante 4B.
* `tuning/tune_transformer.py` – Führt das Hyperparameter-Tuning für die Transformer-Architektur auf dem Validation-Set durch.

---

## 4. Modellvergleich auf dem Validation-Set (`src/evaluation/`)

* `compare_models.py` – Führt die Validation-Ergebnisse der trainierten Basis- und Hauptmodelle zusammen.
* `compare_tuned_models.py` – Vergleicht die getunten Modellvarianten auf dem Validation-Set vor dem Übergang zum finalen Test.

---

## 5. Finaler Holdout-Test (`src/evaluation/final_test/`)

Die Skripte in diesem Ordner evaluieren die final ausgewählten Modelle auf dem strikt zurückgehaltenen Testset (2021–2022).

### Hilfsmodule
* `test_guard.py` – Schutzmechanismus zur sauberen Kontrolle der finalen Testausführung.
* `metrics.py` – Einheitliche Metrikberechnung für alle Modellfamilien.

### Modell-Testskripte & Orchestrierung
* `test_logistic.py` – Finale Testauswertung für Logistic Regression.
* `test_xgboost.py` – Finale Testauswertung für XGBoost.
* `test_lstm.py` – Finale Testauswertung für LSTM.
* `test_transformer.py` – Finale Testauswertung für Transformer.
* `run_final_test.py` – Zentrales Skript zur koordinierten Ausführung der finalen Testläufe.

### Ergebnisvergleich & Visualisierung
* `compare_final_results.py` – Konsolidiert die finalen Testmetriken aller Modellfamilien.
* `create_final_figures.py` – Erzeugt die Abschlussgrafiken für den Projektbericht und die Projektwebsite.