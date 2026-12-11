"""Steuert die zentrale Modellprüfung und finale Testevaluation aller Modellfamilien.

Dieses Orchestrierungsskript prüft das Vorhandensein der vier
modellspezifischen Testskripte (Logistic Regression, XGBoost, LSTM und
Transformer; insgesamt acht Modellvarianten) und führt sie als Subprozesse
aus dem Projekt-Stammverzeichnis aus. Mit ``--check`` werden alle Modelle
ohne Zugriff auf Testdaten geprüft; mit ``--execute`` wird nach aktiver
Freigabe über ``test_guard.FINAL_TEST_APPROVED`` die finale Evaluation auf
dem Holdout-Testset (2021–2022) gestartet.
"""

from pathlib import Path
import subprocess
import sys

from test_guard import FINAL_TEST_APPROVED


# ---------------------------------------------------------------------------
# 1. Projektpfade und Zuordnung der vier modellspezifischen Testskripte
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]
TEST_DIR = Path(__file__).resolve().parent

SCRIPTS = {
    "Logistische Regression": "test_logistic.py",
    "XGBoost": "test_xgboost.py",
    "LSTM": "test_lstm.py",
    "Transformer": "test_transformer.py",
}


# ---------------------------------------------------------------------------
# 2. Vollständigkeit der erwarteten Testskripte prüfen
# ---------------------------------------------------------------------------
def check_files():
    """Prüft, ob alle vier Modell-Testskripte im Zielverzeichnis existieren.

    Raises:
        FileNotFoundError: Falls mindestens eines der erwarteten Skripte fehlt.
    """
    print("\nPrüfe Testskripte ...")

    for name, filename in SCRIPTS.items():
        path = TEST_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(
                f"Fehlendes Skript: {path}"
            )

        print(f"{name}: vorhanden")

    print("\nAlle vier Skripte vorhanden.")


# ---------------------------------------------------------------------------
# 3. Modellprüfung für alle acht Varianten ohne Testdatenzugriff ausführen
# ---------------------------------------------------------------------------
def check_all_models():
    """Führt alle vier Testskripte im Prüfmodus (ohne ``--execute``) aus.

    Raises:
        subprocess.CalledProcessError: Falls eine Modellprüfung fehlschlägt.
    """
    print("\nStarte die Prüfung aller acht Modelle.")

    for name, filename in SCRIPTS.items():
        print("\n" + "-" * 60)
        print(f"Prüfe: {name}")
        print("-" * 60, flush=True)

        subprocess.run(
            [
                sys.executable,
                str(TEST_DIR / filename),
            ],
            cwd=ROOT,
            check=True,
        )

    print("\n" + "=" * 60)
    print("ALLE ACHT MODELLE ERFOLGREICH GEPRÜFT")
    print("=" * 60)
    print("Keine unabhängigen Testdaten verwendet.")


# ---------------------------------------------------------------------------
# 4. Finale Holdout-Testevaluation nach zentraler Freigabe starten
# ---------------------------------------------------------------------------
def execute_final_test():
    """Startet die finale Testevaluation aller vier Modellfamilien nacheinander.

    Prüft vor dem Start des ersten Subprozesses das zentrale Freigabe-Flag
    ``FINAL_TEST_APPROVED`` und ruft anschliessend jedes Testskript mit
    ``--execute`` auf.

    Raises:
        RuntimeError: Falls ``FINAL_TEST_APPROVED`` nicht aktiviert ist.
        subprocess.CalledProcessError: Falls ein Evaluationslauf fehlschlägt.
    """
    # Freigabe vor dem Start jedes Modellprozesses sicherstellen.
    if not FINAL_TEST_APPROVED:
        raise RuntimeError(
            "TEST GESPERRT: Die zeitliche "
            "Zieldefinition ist noch nicht bestätigt."
        )

    print("\nStarte finale Testevaluation ...")

    for name, filename in SCRIPTS.items():
        print(f"\nEvaluiere: {name}", flush=True)

        subprocess.run(
            [
                sys.executable,
                str(TEST_DIR / filename),
                "--execute",
            ],
            cwd=ROOT,
            check=True,
        )

    print("\nAlle acht Modelle wurden evaluiert.")
    print("Ergebnisse müssen noch zusammengeführt werden.")


# ---------------------------------------------------------------------------
# 5. Programmstart und CLI-Modussteuerung
# ---------------------------------------------------------------------------
def main():
    """Prüft die Skriptdateien und steuert den gewünschten Modus per CLI-Flag."""
    print("=" * 60)
    print("WILDFIREFORECAST - TESTSTEUERUNG")
    print("=" * 60)

    check_files()

    if "--check" in sys.argv:
        check_all_models()
        return

    if "--execute" in sys.argv:
        execute_final_test()
        return

    print("\nKeine Evaluation gestartet.")

    if not FINAL_TEST_APPROVED:
        print("STATUS: FINALE TESTEVALUATION GESPERRT")
        print("Die zeitliche Zieldefinition ist noch offen.")

    print("\nVerfügbare Befehle:")
    print("  --check    Modelle ohne Testdaten prüfen")
    print("  --execute  Finalen Test nach Freigabe starten")


if __name__ == "__main__":
    main()