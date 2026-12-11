# WildFireForecast – Website

Interaktive Präsentation der abgeschlossenen Forschungsarbeit **WildFireForecast**: Wie gut erkennen acht Machine-Learning-Modelle Waldbrandereignisse in Italien anhand der Wetter-, Vegetations- und Geländedaten der vorangehenden 59 Tage?

> **Hinweis:** Die Website zeigt **historische Modellvorhersagen** auf den 775 verfügbaren Test-Samples aus den Jahren 2021–2022. Sie ist **keine operative Echtzeit-Waldbrandwarnung** und keine flächendeckende Risikokarte.

*Risiken erkennen. Zukunft schützen. – Predicting Risk. Protecting Tomorrow.*

---

## Inhalt

1. [Funktionen](#funktionen)
2. [Schnellstart](#schnellstart)
3. [Datenfluss und Datenintegrität](#datenfluss-und-datenintegrität)
4. [Projektstruktur](#projektstruktur)
5. [Technologie](#technologie)
6. [Tests](#tests)
7. [Deployment (GitHub Pages)](#deployment-github-pages)
8. [Sprachen, Design und Barrierefreiheit](#sprachen-design-und-barrierefreiheit)
9. [Wissenschaftliche Einschränkungen](#wissenschaftliche-einschränkungen)
10. [Bekannte offene Punkte](#bekannte-offene-punkte)
11. [Lizenzen und Quellen](#lizenzen-und-quellen)

---

## Funktionen

| Seite | Inhalt |
|---|---|
| **Übersicht** (`#/`) | Hero mit Globus (echte Sample-Standorte, Farbe = Score von Modell 3B), Kennzahlen aus den Daten, Problemstellung, Ablauf, interaktive Kartenvorschau |
| **Risikokarte** (`#/map`) | Alle 8 Modelle, Zoom/Pan/Vollbild/Reset, drei Kartengrundlagen (inkl. Offline-Fallback), Zeitleiste mit Wiedergabe (0.5–4×, Fenster 1/7/30 Tage), Filter (Score, tatsächliches Ereignis, richtig/falsch), interaktive Legende, Sample-Details, Darstellungen *Modellscore*, *Richtig & falsch* (TP/FN/FP/TN), *Tatsächliche Ereignisse*, *Rasterzellen*, *Geglättete Dichte*; Zwei-Modell-Vergleich mit *Geteilter Ansicht* (Swipe, synchronisiert), *Score-Differenz* und *Klassifikation* (Übereinstimmung) |
| **Modellvergleich** (`#/compare`) | Automatische Highlights, Balkendiagramme, Konfusionsmatrizen in Alltagssprache (Klick → Samples auflisten / auf Karte öffnen), ROC- und PR-Kurven, sortierbare Tabelle aller Kennzahlen, Modellprofile, direkter Vergleich, **Threshold Explorer** (explorativ), **Prediction Explorer** (ein Sample, alle 8 Modelle, 59-Tage-Zeitreihen) |
| **Methodik** (`#/method`) | Interaktive Pipeline, zeitlicher Split, 59-Tage-Fenster (mit Hinweis zur nicht abschliessend verifizierten Zieltag-Annahme), Architektur-Visualisierungen der vier Modellfamilien, LST, Feature Engineering, Tuning, Leakage-Schutz, Limitationen |
| **Über uns** (`#/about`) | Forschungsfrage, Motivation, Kontext, Daten und Literatur, Reproduzierbarkeit, Validierungsprotokoll mit SHA-256-Hashes der Quelldateien, Lizenzhinweise |

Global: Deutsch/Englisch, Dark/Light Mode, **Einfacher/Wissenschaftlicher Modus** (Standard: einfach), optionaler geführter **Rundgang**, **Präsentationsmodus** (Vollbild, Seitenwechsel mit ← →, Esc beendet), teilbare Deep-Links (z. B. `#/map?model=2B&sample=negatives_16992`).

## Schnellstart

Voraussetzungen: Node.js ≥ 22 (getestet mit 26.14), für den Datenexport das Python-Umfeld des Projekts (`.venv`, siehe `requirements.txt` im Projektstamm).

```bash
cd website
npm install
npm run dev          # http://localhost:5173
```

Weitere Befehle:

```bash
npm run data         # Daten aus den offiziellen Ergebnissen neu exportieren (Python)
npm run typecheck    # TypeScript
npm test             # Unit-Tests (Vitest)
npm run test:e2e     # E2E-Tests (Playwright, nutzt installiertes Google Chrome)
npm run screenshots  # Screenshots aller Seiten → website/screenshots/
npm run build        # Produktions-Build → website/dist/
npm run preview      # Build lokal ansehen (http://localhost:4173)
```

## Datenfluss und Datenintegrität

```
reports/final_test/*.csv  ─┐
data/processed/…           ├─►  scripts/export_data.py  ─►  public/data/*.json  ─►  Website
data/reference/…geojson   ─┘        (89 Prüfungen)
```

* `scripts/export_data.py` liest **nur** die offiziellen, bereits vorhandenen Ergebnisdateien und schreibt ausschliesslich nach `website/public/data/`. Es werden **keine Modelle trainiert, keine Ergebnisse verändert und keine Originaldateien überschrieben**.
* Beim Export laufen 89 Konsistenzprüfungen, u. a.: gleiche 775 Sample-IDs und Labels in allen acht Vorhersagedateien, `prediction == (score ≥ 0.5)`, Kennzahlen aus den Vorhersagen exakt reproduzierbar (max. Abweichung 1e-16), alle Koordinaten in Italien, Split-Zahlen. Das Protokoll und SHA-256-Hashes aller Quelldateien stehen in `public/data/meta.json` und sind auf der Seite *Über uns* einsehbar.
* Offizielle Kennzahlen werden **immer** aus `models.json` gelesen. Der Threshold Explorer berechnet Werte für andere Schwellen nur explorativ und ist entsprechend gekennzeichnet; die offiziellen Ergebnisse (Schwelle 0.5) bleiben unverändert.
* Exportierte Dateien:

| Datei | Inhalt |
|---|---|
| `models.json` | 8 Modelle: Kennzahlen, Konfusionsmatrix, Merkmale, Hyperparameter, Quelle |
| `samples.json` | Spaltenformat: ID, Koordinaten, Zieltag, letzter Eingabetag, Label, Scores aller 8 Modelle |
| `curves.json` | ROC- und PR-Kurven |
| `sequences/00–15.json` | 59-Tage-Zeitreihen (t2m, LST, Niederschlag, rel. Feuchte, Wind, Bodenfeuchte, NDVI) in 16 Teilen, werden bei Bedarf nachgeladen |
| `italy.geojson` | vereinfachte Landesgrenze Italiens (GISCO) für die Offline-Karte |
| `meta.json` | Zählungen, Validierungsprotokoll, Hashes, Fehlwertanteile |

## Projektstruktur

```
website/
├── deploy/github-pages.yml   # vorbereiteter, NICHT aktiver Pages-Workflow
├── public/data/              # exportierte Daten (generiert, versioniert)
├── scripts/export_data.py    # reproduzierbarer Datenexport inkl. Prüfungen
├── src/
│   ├── components/           # Navigation, Footer, Logo, UI-Bausteine
│   ├── config/site.ts        # Links, Institution, Quellen, Literatur
│   ├── features/
│   │   ├── charts/           # SVG-Diagramme (Balken, Kurven, Matrix, Zeitreihen)
│   │   ├── explorer/         # Sample-Detailansicht
│   │   ├── map/              # MapLibre-Karten, Zeitleiste, Steuerung, Globus
│   │   └── tour/             # geführter Rundgang
│   ├── i18n/locales/         # de.ts (Quelle), en.ts (typgeprüft)
│   ├── lib/                  # Datenladen, Formatierung, Farben, Metriken, Einstellungen
│   ├── pages/                # die fünf Seiten
│   └── styles/index.css      # Design-Tokens (dark/light), Utilities
└── tests/
    ├── unit/                 # Vitest: Übersetzungen, Datenkonsistenz, Metriken
    └── e2e/                  # Playwright: Navigation, Karte, Vergleich, Screenshots
```

## Technologie

Vite · React 19 · TypeScript · Tailwind CSS v4 · Motion · React Router (Hash-Routing, funktioniert ohne Server-Konfiguration) · i18next · MapLibre GL (Globus-Projektion) · d3-scale/d3-shape · Geist-Schrift (lokal eingebunden). Kartengrundlagen: CARTO Dark Matter / Positron, OpenFreeMap Liberty, sowie eine lokale Offline-Karte als automatischer Fallback.

Bundle: Die Kartenbibliothek (~300 kB gzip) wird nur auf Seiten mit Karte nachgeladen; Seiten werden einzeln per Lazy Loading geladen.

## Tests

| Ebene | Was wird geprüft |
|---|---|
| Export (Python) | 89 Prüfungen beim Erzeugen der Daten (siehe oben) |
| Unit (Vitest, 20 Tests) | gleiche Schlüssel und Platzhalter in DE/EN, keine leeren Texte, kein «ß» (Schweizer Schreibweise), Pflicht-Disclaimer vorhanden; 775 Samples (458/317), Koordinaten in Italien, Zieltage 2021–2022, alle Validierungen bestanden; **Konfusionsmatrix und Kennzahlen aller 8 Modelle werden aus den exportierten Scores exakt reproduziert**; Metrik-Hilfsfunktionen |
| E2E (Playwright, Desktop + Mobil) | alle Seiten in beiden Sprachen ohne JS-Fehler, Sprachwechsel inkl. Speicherung, Theme-Wechsel, 404, Karte mit Disclaimer und 8 Modellen, Deep-Link auf Sample, Filter «Nur falsche» (3B: 108 von 775), offizielle Werte, wissenschaftlicher Modus |
| Screenshots | alle Seiten, Dark/Light, Desktop/Mobil (`npm run screenshots`, nicht versioniert) |

E2E-Tests bauen die Seite und starten `vite preview` automatisch. Sie verwenden das lokal installierte Google Chrome (`channel: "chrome"`); ein Browser-Download durch Playwright ist nicht nötig.

## Deployment (GitHub Pages)

Die Website ist eine rein statische Seite (`dist/`) mit relativen Pfaden und Hash-Routing; sie funktioniert unter jedem Unterpfad (getestet unter `/wildfire_prediction_for_italy/`).

Die Website wird automatisch über `.github/workflows/deploy-website.yml` veröffentlicht, sobald Änderungen in `website/` auf `main` gepusht werden (oder manuell über *Actions → Run workflow*): **https://wildfireforecast.github.io/wildfire_prediction_for_italy/**. Voraussetzung: *Settings → Pages → Source: GitHub Actions*. `website/deploy/github-pages.yml` ist die ursprüngliche Vorlage.

Der Workflow führt `npm ci`, `npm test` und `npm run build` aus und verwendet die versionierten Daten in `public/data/` (der Python-Export wird in CI nicht ausgeführt).

## Sprachen, Design und Barrierefreiheit

* Alle Texte in `src/i18n/locales/` (Deutsch ist die Quelle, Englisch wird gegen denselben Typ geprüft). Schweizer Schreibweise ohne «ß». Zahlen und Daten werden mit `Intl` sprachabhängig formatiert (`de-CH`, `en-GB`). Sprache und Theme werden im `localStorage` gespeichert.
* Dark Mode ist Standard; der Light Mode hat eigene Farbwerte (kein einfaches Invertieren), auch für Karten und Diagramme.
* Farbskala für Scores: Blau → Türkis → Gelb → Orange → Rot. Klassifikationsergebnisse werden zusätzlich über **Formen** unterschieden (Kreis, Ring, Raute, Quadrat), nicht nur über Farbe.
* Tastaturbedienung (Skip-Link, Fokusrahmen, Pfeiltasten in Auswahlgruppen, zugänglicher Swipe-Regler), ARIA-Beschriftungen, `prefers-reduced-motion` wird respektiert (keine Globus-Animation, keine Übergänge).

## Wissenschaftliche Einschränkungen

Diese Punkte werden auf der Website selbst erklärt:

* **Punktbasierte Daten:** Es gibt nur Vorhersagen für 775 Sample-Standorte. Die Ansichten *Rasterzellen* und *Geglättete Dichte* fassen diese Punkte nur zusammen bzw. glätten sie visuell – sie sind **keine flächendeckende Risikokarte** und interpolieren keine Werte für Orte ohne Sample.
* **Ausgewählte Samples:** Positive und negative Samples stammen aus dem verwendeten Datensatz (Mesogeos-basiert) (Verhältnis ca. 59 % positiv); das entspricht nicht der realen Häufigkeit von Waldbränden.
* **Zieltag-Annahme:** Dass `time_idx` 59 dem Tag des Ereignisses entspricht, ist eine dokumentierte, aber nicht abschliessend verifizierte Annahme. Bei ca. 2.8 % der positiven Samples ist bereits vor dem Zieltag Brandfläche verzeichnet.
* **Fehlwerte:** Die Landoberflächentemperatur (LST) fehlt an ca. 30 % der Tage in den Test-Sequenzen.
* **Keine Kausalität:** Die Zeitreihen im Prediction Explorer zeigen Eingabedaten, keine Erklärung der Modellentscheidung.
* **Unkalibrierte Scores:** Scores sind Modellausgaben, keine kalibrierten Wahrscheinlichkeiten.

## Bekannte offene Punkte

* **Teammitglieder:** In `src/config/site.ts` (`team`) eingetragen; im Projektbericht stehen sie bisher nur als Platzhalter.
* **Lizenz:** Das Repository enthält keine Lizenzdatei. Die Lizenz des Mesogeos-Datensatzes sollte vor einer öffentlichen Veröffentlichung geprüft und genannt werden.

## Lizenzen und Quellen

* Daten: «A dataset for time-series wildfire danger forecasting» (Kondylatos, 2025, Zenodo, doi:10.5281/zenodo.17201754), aufbauend auf Mesogeos (Kondylatos et al., 2023) – siehe *Über uns* für Links und Literatur.
* Landesgrenze: © EuroGeographics für die Verwaltungsgrenzen (GISCO).
* Kartengrundlagen: © OpenStreetMap-Mitwirkende, © CARTO, OpenFreeMap.
* Schrift: Geist (SIL Open Font License).
* Software-Abhängigkeiten: siehe `package.json` (jeweils eigene Open-Source-Lizenzen).
