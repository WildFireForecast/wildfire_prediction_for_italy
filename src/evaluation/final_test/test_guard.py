"""Zentrale Freigabe-Steuerung für die finale Evaluation auf den Testdaten (2021–2022).

Dieses Hilfsmodul stellt den Schutzmechanismus für die finale Holdout-Evaluation
im Projekt WildFireForecast bereit. Die Ergebnisse werden als binäre
Klassifikation der Mesogeos-Waldbrand-Samples interpretiert; zeitliche
Einschränkungen der Zieldefinition werden im wissenschaftlichen Bericht
dokumentiert.
"""

# ---------------------------------------------------------------------------
# 1. Zentrales Freigabe-Flag (nur nach ausdrücklicher Teamfreigabe aktivieren)
# ---------------------------------------------------------------------------
FINAL_TEST_APPROVED = False


# ---------------------------------------------------------------------------
# 2. Schutzfunktion gegen versehentlichen Zugriff auf das Testset
# ---------------------------------------------------------------------------
def require_final_test_approval():
    """Verhindert den Zugriff auf die Testdaten ohne explizite Freigabe.

    Raises:
        RuntimeError: Falls ``FINAL_TEST_APPROVED`` auf ``False`` steht.
    """

    if not FINAL_TEST_APPROVED:
        raise RuntimeError(
            "FINALE TESTEVALUATION GESPERRT.\n"
            "Eine ausdrückliche Freigabe ist erforderlich."
        )