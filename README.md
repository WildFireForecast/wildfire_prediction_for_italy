
<div align="center">

<img src="branding/github-avatar.png" width="140" alt="WildFireForecast Logo">

# WildFireForecast

### Machine Learning für die Analyse von Waldbrandereignissen in Italien

Ein wissenschaftlicher Vergleich klassischer und sequenzieller
Machine-Learning-Verfahren anhand historischer Umweltdaten.

![Python](https://img.shields.io/badge/Python-3.13.9-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15.0-EE4C2C)
![React](https://img.shields.io/badge/React-19-61DAFB)
![Models](https://img.shields.io/badge/Modelle-8-E2581A)
![Model Check](https://img.shields.io/badge/Modellprüfung-8%2F8-00876F)
![Unit Tests](https://img.shields.io/badge/Unit_Tests-21%2F21-00876F)
![E2E Tests](https://img.shields.io/badge/E2E-37_passed_%7C_3_skipped-00876F)
![Build](https://img.shields.io/badge/Build-passing-00876F)

**FHNW · BSc Business Artificial Intelligence · HS 2026**

[Interaktive Website](https://wildfireforecast.github.io/wildfire_prediction_for_italy/)
· [Testergebnisse](reports/final_test/)
· [Projektbericht (PDF)](docs/WildFireForecast_Projektbericht_HS2026.pdf)
· [Installation](#10-installation-und-reproduzierbarkeit)

</div>

---

## Inhaltsverzeichnis

- [1. Projektübersicht](#1-projektübersicht)
- [2. Interaktive Webanwendung](#2-interaktive-webanwendung)
- [3. Datengrundlage](#3-datengrundlage)
- [4. Eingabemerkmale](#4-eingabemerkmale)
- [5. Wissenschaftliche Methodik](#5-wissenschaftliche-methodik)
- [6. Modellarchitekturen](#6-modellarchitekturen)
- [7. Finale Testergebnisse](#7-finale-testergebnisse)
- [8. Wissenschaftliche Einschränkungen](#8-wissenschaftliche-einschränkungen)
- [9. Repository-Struktur](#9-repository-struktur)
- [10. Installation und Reproduzierbarkeit](#10-installation-und-reproduzierbarkeit)
- [11. Website lokal starten](#11-website-lokal-starten)
- [12. Technische Qualitätsprüfung](#12-technische-qualitätsprüfung)
- [13. Technologien](#13-technologien)
- [14. Wissenschaftliche Grundlagen](#14-wissenschaftliche-grundlagen)
- [15. Projektteam](#15-projektteam)
- [16. Lizenz und Nutzung](#16-lizenz-und-nutzung)

---

## 1. Projektübersicht

WildFireForecast untersucht, inwiefern historische Wetter-,
Vegetations-, Gelände- und Umweltdaten zur Unterscheidung
positiver und negativer Waldbrand-Samples verwendet werden können.

Das Projekt verbindet die Entwicklung und wissenschaftliche
Evaluation von Machine-Learning-Modellen mit einer interaktiven
Webanwendung zur verständlichen Darstellung und Exploration
der Ergebnisse.

Im Mittelpunkt steht nicht ausschliesslich die Optimierung
einzelner Modelle, sondern der systematische Vergleich
unterschiedlicher Modellarchitekturen, Eingabemerkmale
und Methoden zur Verarbeitung zeitlicher Informationen.

### Forschungsfrage

> Wie zuverlässig lassen sich positive und negative
> Waldbrand-Samples in Italien anhand von Umweltmerkmalen
> aus einem 59-tägigen Eingabefenster unterscheiden,
> und wie unterscheiden sich die Modellfamilien auf
> zeitlich getrennten Daten?

### Projektumfang

| Bereich | Umfang |
|---|---:|
| Untersuchungsgebiet | Italien |
| Untersuchungszeitraum | 2006–2022 |
| Ursprüngliche Italien-Samples | 4'232 |
| Bereinigte Samples | 4'206 |
| Trainings-Samples | 3'076 |
| Validierungs-Samples | 355 |
| Test-Samples | 775 |
| Historisches Eingabefenster | 59 Tage |
| Modellfamilien | 4 |
| Modellvarianten | 8 |
| Ursprüngliche Eingabemerkmale | 27 |
| Zusätzlich berechnete Merkmale | 14 |

### Wichtigste Ergebnisse

| Modell | Kennzahl | Ergebnis |
|---|---|---:|
| LSTM 3B | Beste ROC-AUC | **93.31 %** |
| LSTM 3B | Bester Recall | **90.83 %** |
| XGBoost 2B | Beste Accuracy | **86.58 %** |
| XGBoost 2B | Bester F1-Score | **88.79 %** |
| LSTM 3A | Beste Precision | **88.17 %** |

Welches Modell am besten geeignet ist, hängt von der
jeweiligen Zielsetzung und Bewertungskennzahl ab.

---

## 2. Interaktive Webanwendung

Die wissenschaftlichen Projektergebnisse können über die
veröffentlichte Website interaktiv untersucht werden.

**[WildFireForecast öffnen](https://wildfireforecast.github.io/wildfire_prediction_for_italy/)**

### Funktionen

| Bereich | Beschreibung |
|---|---|
| Übersicht | Forschungsfrage, zentrale Kennzahlen und Projektergebnisse |
| Risikokarte | Geografische Darstellung historischer Modellvorhersagen |
| Modellvergleich | Direkter Vergleich aller acht Modellvarianten |
| Confusion Matrices | Untersuchung korrekter und falscher Klassifikationen |
| ROC- und PR-Kurven | Vergleich der Modellleistung über verschiedene Schwellenwerte |
| Threshold Explorer | Explorative Untersuchung der Entscheidungsschwelle |
| Prediction Explorer | Analyse einzelner Samples und historischer Eingabesequenzen |
| Methodik | Dokumentation des wissenschaftlichen Vorgehens |
| Über das Projekt | Forschungsgrundlagen, Projektteam und Datenquellen |

### Benutzeroberfläche

- Deutsche und englische Sprachversion
- Dark Mode und Light Mode
- Einfacher und wissenschaftlicher Darstellungsmodus
- Präsentationsmodus
- Responsive Darstellung für Desktop und mobile Geräte
- Interaktive Karten, Diagramme und Filtermöglichkeiten

### Wissenschaftliche Einordnung

Die Karte visualisiert historische Modellvorhersagen auf
Test-Samples aus den Jahren 2021 und 2022.

Sie stellt weder eine aktuelle Gefahrenlage noch eine
operative Echtzeit-Waldbrandwarnung dar.

Die dargestellten Modellscores sind nicht als nachweislich
kalibrierte Wahrscheinlichkeiten eines zukünftigen
Waldbrandereignisses zu interpretieren.

Weitere technische Informationen befinden sich in der
[Website-Dokumentation](website/README.md).

---

## 3. Datengrundlage

### 3.1 Originaldaten

Die Untersuchung basiert auf dem Forschungsdatensatz
*A dataset for time-series wildfire danger forecasting*
von Spyros Kondylatos (2025).

Der Datensatz baut auf der Mesogeos-Forschung auf und
enthält historische Umweltinformationen für die
datenbasierte Untersuchung von Waldbrandereignissen.

**Datenquellen:**

- [Originaldatensatz auf Zenodo](https://zenodo.org/records/17201754)
- [DOI: 10.5281/zenodo.17201754](https://doi.org/10.5281/zenodo.17201754)
- [Mesogeos-Forschungsarbeit](https://arxiv.org/abs/2306.05144)
- [Mesogeos-Dokumentation](https://github.com/Orion-AI-Lab/mesogeos)
- [Eurostat GISCO](https://ec.europa.eu/eurostat/web/gisco)

Die Originaldaten bestehen insbesondere aus den Dateien
`positives.csv` und `negatives.csv`.

### 3.2 Geografische Eingrenzung

Die Untersuchung wurde bewusst auf Italien beschränkt,
um eine einheitliche geografische Vergleichsgrundlage
und einen realisierbaren Projektumfang zu gewährleisten.

Die geografische Filterung erfolgt anhand der
Landesgrenzen von Eurostat GISCO.

Hierfür werden die Punktkoordinaten der Samples mit der
italienischen Grenzgeometrie im Koordinatensystem
EPSG:4326 abgeglichen.

| Kategorie | Anzahl |
|---|---:|
| Positive Samples | 2'280 |
| Negative Samples | 1'952 |
| Gesamt vor zeitlicher Bereinigung | 4'232 |
| Ausgeschlossene Samples | 26 |
| **Gesamt nach Bereinigung** | **4'206** |

### 3.3 Zeitliche Datenaufteilung

| Datensatz | Zeitraum | Positiv | Negativ | Gesamt |
|---|---|---:|---:|---:|
| Training | 2006–2019 | 1'631 | 1'445 | 3'076 |
| Validierung | 2020 | 187 | 168 | 355 |
| Test | 2021–2022 | 458 | 317 | 775 |
| **Gesamt** | **2006–2022** | **2'276** | **1'930** | **4'206** |

Die zeitliche Aufteilung wurde einem zufälligen Split
vorgezogen, um die Evaluation anhand späterer
Beobachtungen zu ermöglichen und zeitliche
Informationsüberschneidungen zu reduzieren.

Samples, deren Zeitfenster eine Grenze zwischen
den Datensätzen überschreiten, wurden ausgeschlossen.

Die Modellentwicklung und Hyperparameter-Optimierung
erfolgten anhand der Trainings- und Validierungsdaten.

Die Testdaten wurden für die abschliessende
Modellevaluation zurückgehalten.

---

## 4. Eingabemerkmale

### 4.1 Ursprüngliche Merkmale

Die 27 ursprünglichen Eingabemerkmale lassen sich
in sechs fachliche Kategorien unterteilen.

#### Wetter – 8 Merkmale

| Merkmal | Bedeutung |
|---|---|
| `t2m` | Lufttemperatur auf zwei Metern Höhe |
| `d2m` | Taupunkttemperatur auf zwei Metern Höhe |
| `rh` | Relative Luftfeuchtigkeit |
| `tp` | Tagesniederschlag |
| `wind_speed` | Windgeschwindigkeit |
| `wind_direction` | Windrichtung |
| `sp` | Luftdruck an der Erdoberfläche |
| `ssrd` | Einfallende Sonnenstrahlung an der Oberfläche |

#### Vegetation und Boden – 3 Merkmale

| Merkmal | Bedeutung |
|---|---|
| `ndvi` | Normalized Difference Vegetation Index |
| `lai` | Leaf Area Index |
| `smi` | Soil Moisture Index |

#### Gelände – 4 Merkmale

| Merkmal | Bedeutung |
|---|---|
| `dem` | Digital Elevation Model beziehungsweise Höhenlage |
| `slope` | Hangneigung |
| `aspect` | Hangausrichtung |
| `curvature` | Geländekrümmung |

#### Landbedeckung – 8 Merkmale

| Merkmal | Bedeutung |
|---|---|
| `lc_agriculture` | Anteil Landwirtschaftsfläche |
| `lc_forest` | Anteil Waldfläche |
| `lc_grassland` | Anteil Grasland |
| `lc_settlement` | Anteil Siedlungsfläche |
| `lc_shrubland` | Anteil Buschland |
| `lc_sparse_vegetation` | Anteil spärlich bewachsener Fläche |
| `lc_water_bodies` | Anteil Gewässer |
| `lc_wetland` | Anteil Feuchtgebiete |

#### Menschliche Einflüsse – 2 Merkmale

| Merkmal | Bedeutung |
|---|---|
| `population` | Bevölkerungsdichte |
| `roads_distance` | Entfernung zur nächsten Strasse |

#### Landoberflächentemperatur – 2 Merkmale

| Merkmal | Bedeutung |
|---|---|
| `lst_day` | Landoberflächentemperatur am Tag |
| `lst_night` | Landoberflächentemperatur in der Nacht |

Modelle ohne Landoberflächentemperatur verwenden
25 statt 27 Ausgangsmerkmale.

Die Tabellen enthalten bewusst kompakte Merkmalsbeschreibungen.
Detaillierte Definitionen, zeitliche Aggregationen und
Masseinheiten werden im Projektbericht erläutert.

### 4.2 Zusätzlich berechnete Merkmale

Für XGBoost 2B wurden zusätzlich 14 Merkmale berechnet,
welche historische Entwicklungen zusammenfassen.

| Merkmal | Berechnung |
|---|---|
| `tp_sum_7d` | Niederschlagssumme über 7 Tage |
| `tp_sum_14d` | Niederschlagssumme über 14 Tage |
| `tp_sum_30d` | Niederschlagssumme über 30 Tage |
| `t2m_mean_7d` | Mittel der Temperaturwerte über 7 Tage |
| `t2m_max_7d` | Höchster Temperaturwert über 7 Tage |
| `t2m_mean_30d` | Mittel der Temperaturwerte über 30 Tage |
| `t2m_max_30d` | Höchster Temperaturwert über 30 Tage |
| `smi_mean_7d` | Mittlerer Bodenfeuchteindex über 7 Tage |
| `smi_mean_30d` | Mittlerer Bodenfeuchteindex über 30 Tage |
| `rh_mean_7d` | Mittlere relative Luftfeuchtigkeitswerte über 7 Tage |
| `rh_mean_30d` | Mittlere relative Luftfeuchtigkeitswerte über 30 Tage |
| `wind_speed_mean_7d` | Mittlere Windgeschwindigkeitswerte über 7 Tage |
| `dry_days_30d` | Anzahl niederschlagsarmer Tage innerhalb von 30 Tagen |
| `dry_streak_59d` | Zusammenhängende niederschlagsarme Tage am Ende des Eingabefensters |

Die Aggregationen beziehen sich auf die jeweiligen
im Datensatz gespeicherten täglichen Ausgangswerte.

Als niederschlagsarm gelten Tage mit weniger als
1 mm Niederschlag beziehungsweise 0.001 m.

Negative Niederschlagswerte werden für die zusätzlich
berechneten Merkmale auf null gesetzt.

Unvollständige Zeitfenster oder Zeitfenster mit
fehlenden Werten ergeben zunächst einen fehlenden
Merkmalswert (`NaN`).

### 4.3 Motivation für Feature Engineering

Ein Modell, das ausschliesslich die Umweltbedingungen
des letzten Eingabetages betrachtet, kann längerfristige
Trockenperioden nicht direkt berücksichtigen.

Mit den zusätzlich berechneten Merkmalen können
historische Entwicklungen auch einem tabellarischen
Machine-Learning-Modell zugänglich gemacht werden.

XGBoost 2B verwendet deshalb insgesamt 41 Merkmale.

Implementierung:
[Feature Engineering 2B](src/models/xgboost/prepare_features_2B.py).

---

## 5. Wissenschaftliche Methodik

### 5.1 Zeitliches Eingabefenster

Die ursprünglichen Samples umfassen jeweils 60 Tage.

- Zeitindex 0–58: historisches Eingabefenster
- Zeitindex 59: angenommener Zieltag

Der letzte Zeitindex wird nicht als Eingabemerkmal verwendet.

Die genaue zeitliche Zuordnung dieses Zeitpunktes
zum tatsächlichen Brandbeginn konnte nicht
abschliessend bestätigt werden.

```mermaid
flowchart TD
    A[Originaldaten] --> B[Geografische Filterung: Italien]
    B --> C[Datenprüfung und zeitliche Bereinigung]
    C --> D[Training 2006–2019]
    C --> E[Validierung 2020]
    C --> F[Zurückgehaltener Test 2021–2022]
    D --> G[Modellentwicklung]
    G --> H[Validierung und Hyperparameter-Tuning]
    E --> H
    H --> I[Finalisierte Modellvarianten]
    I --> J[Finale Evaluation]
    F --> J
    J --> K[Wissenschaftliche Auswertung]
    K --> L[Interaktive Website]
    K --> M[Projektbericht]
```

### 5.2 Unterschiedliche Eingabestrukturen

Die Modelle nutzen das historische Eingabefenster
auf unterschiedliche Weise.

| Verfahren | Verarbeitung |
|---|---|
| Logistische Regression | Letzter Eingabetag |
| XGBoost 2A | Letzter Eingabetag |
| XGBoost 2B | Letzter Eingabetag und berechnete Zeitfenstermerkmale |
| LSTM | Vollständige Eingabesequenz |
| Transformer | Vollständige Eingabesequenz |

### 5.3 Massnahmen zur Reduktion von Data Leakage

- Zeitliche Trennung der Datensätze
- Ausschluss zeitlich grenzüberschreitender Samples
- Ausschluss des angenommenen Zieltages aus den Eingaben
- Ausschluss direkter Brand- und Zielvariablen als Merkmale
- Anpassung lernbarer Vorverarbeitungsschritte anhand der Trainingsdaten
- Hyperparameter-Auswahl anhand der Validierungsdaten
- Kontrollierte finale Evaluation auf den Testdaten

Diese Massnahmen reduzieren das Risiko von Data Leakage,
schliessen jedoch nicht sämtliche indirekten zeitlichen
oder räumlichen Informationsabhängigkeiten aus.

### 5.4 Prüfung der zeitlichen Zieldefinition

Die zeitliche Zuordnung wurde anhand aller 4'232
ursprünglichen Italien-Samples untersucht.

| Prüfung bei positiven Samples | Anzahl |
|---|---:|
| Positive Samples insgesamt | 2'280 |
| Brandfläche bereits vor dem angenommenen Zieltag | 63 |
| Zündpunkt bereits vor dem angenommenen Zieltag | 11 |
| Brandfläche am angenommenen Zieltag | 1'489 |
| Zündpunkt am angenommenen Zieltag | 593 |

Die Kategorien können sich überschneiden.

Auch bei drei negativen Samples wurden Brandflächen
vor dem angenommenen Zieltag festgestellt.

Die Ergebnisse werden daher als binäre Klassifikation
positiver und negativer Waldbrand-Samples interpretiert.
Eine gesicherte Prognose des tatsächlichen Brandbeginns
am Folgetag kann nicht daraus abgeleitet werden.

Dokumentation:

- [Audit-Skript](src/validation_checks/10_audit_target_timing.py)
- [Vollständige Audit-Ergebnisse](reports/validation_checks/target_timing_audit.csv)

---

## 6. Modellarchitekturen

Es wurden vier Modellfamilien mit insgesamt acht
Modellvarianten entwickelt und evaluiert.

| Modell | Verfahren | LST | Eingabestruktur | Merkmale |
|---|---|---|---|---:|
| 1A | Logistische Regression | Nein | Letzter Eingabetag | 25 |
| 1B | Logistische Regression | Ja | Letzter Eingabetag | 27 |
| 2A | XGBoost | Ja | Letzter Eingabetag | 27 |
| 2B | XGBoost | Ja | Letzter Tag und Feature Engineering | 41 |
| 3A | LSTM | Nein | 59-Tage-Sequenz | 25 |
| 3B | LSTM | Ja | 59-Tage-Sequenz | 27 |
| 4A | Transformer | Nein | 59-Tage-Sequenz | 25 |
| 4B | Transformer | Ja | 59-Tage-Sequenz | 27 |

### 6.1 Logistische Regression

Die logistische Regression dient als nachvollziehbares
statistisches Referenzmodell zur binären Klassifikation.

- Modell 1A: ohne Landoberflächentemperatur
- Modell 1B: mit Landoberflächentemperatur
- Median-Imputation fehlender Werte
- Standardisierung der Eingabemerkmale

### 6.2 XGBoost

XGBoost ist ein baumbasiertes Ensembleverfahren
zur Modellierung nichtlinearer Zusammenhänge.

- Modell 2A: ohne zusätzliches Feature Engineering
- Modell 2B: mit 14 zusätzlich berechneten Merkmalen
- Hyperparameter-Optimierung anhand der Validierungsdaten

### 6.3 LSTM

Long Short-Term Memory ist eine neuronale Architektur
zur Verarbeitung sequenzieller Daten.

Im Unterschied zu den tabellarischen Referenzmodellen
verarbeiten die LSTM-Modelle sämtliche 59 Eingabezeitpunkte.

- Modell 3A: Baseline ohne LST
- Modell 3B: optimierte Variante mit LST

| Parameter | 3A | 3B |
|---|---:|---:|
| Eingabemerkmale | 25 | 27 |
| Sequenzlänge | 59 | 59 |
| Hidden Size | 64 | 128 |
| LSTM-Schichten | 1 | 1 |

### 6.4 Transformer

Transformer verwenden einen Attention-Mechanismus
zur Verarbeitung zeitlicher Zusammenhänge.

Sie dienen als alternative Deep-Learning-Architektur
im Vergleich zu LSTM und klassischen Verfahren.

| Parameter | 4A | 4B |
|---|---:|---:|
| Eingabemerkmale | 25 | 27 |
| Sequenzlänge | 59 | 59 |
| Embedding-Dimension | 64 | 32 |
| Attention Heads | 4 | 4 |
| Encoder Layers | 2 | 1 |

Da sich bei einzelnen Modellvarianten sowohl
Eingabemerkmale als auch Hyperparameter unterscheiden,
können Leistungsunterschiede nicht ausschliesslich
auf die Landoberflächentemperatur zurückgeführt werden.

---

## 7. Finale Testergebnisse

Sämtliche Modellvarianten wurden auf denselben
775 zeitlich zurückgehaltenen Test-Samples evaluiert.

**Entscheidungsschwelle: 0.5**

### 7.1 Modellvergleich

| Modell | Accuracy | Balanced Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1A | 83.74 % | 82.31 % | 83.60 % | 90.17 % | 86.76 % | 90.31 % | 92.39 % |
| 1B | 83.74 % | 82.36 % | 83.74 % | 89.96 % | 86.74 % | 90.29 % | 92.52 % |
| 2A | 85.68 % | 84.77 % | 86.53 % | 89.74 % | 88.10 % | 92.81 % | 94.30 % |
| 2B | **86.58 %** | **85.83 %** | 87.66 % | 89.96 % | **88.79 %** | 93.20 % | 93.77 % |
| 3A | 85.03 % | 84.76 % | **88.17 %** | 86.24 % | 87.20 % | 92.21 % | 93.32 % |
| 3B | 86.06 % | 85.00 % | 86.31 % | **90.83 %** | 88.51 % | **93.31 %** | **94.48 %** |
| 4A | 84.77 % | 84.25 % | 87.12 % | 87.12 % | 87.12 % | 90.77 % | 91.30 % |
| 4B | 85.16 % | 84.73 % | 87.69 % | 87.12 % | 87.40 % | 91.92 % | 93.53 % |

Fett hervorgehobene Werte kennzeichnen das jeweils
beste Ergebnis innerhalb der entsprechenden Kennzahl.

AP steht für Average Precision.

### 7.2 Confusion Matrices

| Modell | True Positive | True Negative | False Positive | False Negative |
|---|---:|---:|---:|---:|
| 1A | 413 | 236 | 81 | 45 |
| 1B | 412 | 237 | 80 | 46 |
| 2A | 411 | 253 | 64 | 47 |
| 2B | 412 | 259 | 58 | 46 |
| 3A | 395 | **264** | **53** | 63 |
| 3B | **416** | 251 | 66 | **42** |
| 4A | 399 | 258 | 59 | 59 |
| 4B | 399 | 261 | 56 | 59 |

### 7.3 Bedeutung der Bewertungskennzahlen

| Kennzahl | Bedeutung |
|---|---|
| Accuracy | Anteil aller korrekten Klassifikationen |
| Balanced Accuracy | Mittelwert der Erkennungsraten beider Klassen |
| Precision | Anteil tatsächlich positiver Samples unter den positiv klassifizierten Samples |
| Recall | Anteil erkannter positiver Samples |
| F1-Score | Harmonisches Mittel aus Precision und Recall |
| ROC-AUC | Trennfähigkeit über verschiedene Entscheidungsschwellen |
| Average Precision | Zusammenfassende Bewertung der Precision-Recall-Leistung |

### 7.4 Zentrale Erkenntnisse

- **LSTM 3B:** Höchste ROC-AUC, höchster Recall und höchste Average Precision.
- **XGBoost 2B:** Höchste Accuracy, Balanced Accuracy und höchster F1-Score.
- **LSTM 3A:** Höchste Precision und wenigste falsch-positive Klassifikationen.
- Feature Engineering verbessert mehrere Kennzahlen von XGBoost gegenüber Modell 2A.
- Komplexere Modellarchitekturen erzielen nicht automatisch bessere Ergebnisse.
- Die Auswahl eines geeigneten Modells hängt von der Zielsetzung und den Kosten unterschiedlicher Fehlklassifikationen ab.

Die ROC-AUC von 3B und 2B unterscheidet sich lediglich
um rund 0.11 Prozentpunkte.

Eine statistische Signifikanz dieses Unterschieds
wurde nicht nachgewiesen.

### 7.5 Gespeicherte Ergebnisse

Die offiziellen Testergebnisse befinden sich unter:

- [Vollständiger Modellvergleich](reports/final_test/final_test_comparison.csv)
- [Einzelne Modellvorhersagen](reports/final_test/)
- [Wissenschaftliche Grafiken](reports/final_test/figures/)

Die veröffentlichten Website-Daten basieren auf
diesen gespeicherten Testergebnissen.

---

## 8. Wissenschaftliche Einschränkungen

Die Ergebnisse müssen unter Berücksichtigung folgender
Limitationen interpretiert werden.

### Zeitliche Zieldefinition

Die genaue zeitliche Zuordnung des Brandbeginns
zu Zeitindex 59 ist nicht abschliessend bestätigt.

### Stichprobenauswahl

Die Untersuchung basiert auf vorselektierten positiven
und negativen Samples. Die Klassenverteilung entspricht
nicht zwingend der tatsächlichen Häufigkeit von
Waldbränden in Italien.

### Kalibrierung

Die Modellscores sind keine nachweislich kalibrierten
Wahrscheinlichkeiten zukünftiger Brandereignisse.

### Geografische Übertragbarkeit

Die Übertragbarkeit auf andere Länder, Regionen
und Zeiträume wurde nicht separat untersucht.

### Statistische Unsicherheit

Unterschiede zwischen Modellvarianten wurden nicht
auf statistische Signifikanz geprüft.

### Modellvergleich

Bei einzelnen Modellvarianten unterscheiden sich
neben den Eingabemerkmalen auch die Hyperparameter.

### Informationsabhängigkeiten

Indirekte zeitliche und räumliche Abhängigkeiten
können trotz der implementierten Schutzmassnahmen
nicht vollständig ausgeschlossen werden.

### Eingabefenster

Die Länge des Eingabefensters wurde nicht anhand eines
systematischen Vergleichs unterschiedlicher Fensterlängen
optimiert.

Die Untersuchung wird daher als binäre Klassifikation
positiver und negativer Waldbrand-Samples eingeordnet.

---

## 9. Repository-Struktur

```text
WildFireForecast/
├── .github/
│   └── workflows/
├── branding/
│   ├── github-avatar.png
│   └── github-avatar.svg
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── reference/
├── docs/
├── models/
│   ├── logistic_regression/
│   ├── xgboost/
│   ├── lstm/
│   └── transformer/
├── reports/
│   ├── final_test/
│   │   └── figures/
│   ├── validation_checks/
│   ├── model_comparison/
│   ├── logistic_regression/
│   ├── xgboost/
│   ├── lstm/
│   └── transformer/
├── src/
│   ├── preprocessing/
│   ├── validation_checks/
│   ├── models/
│   │   ├── logistic_regression/
│   │   ├── xgboost/
│   │   ├── lstm/
│   │   └── transformer/
│   └── evaluation/
│       └── final_test/
├── website/
│   ├── public/
│   │   └── data/
│   ├── scripts/
│   ├── src/
│   ├── tests/
│   ├── package.json
│   └── package-lock.json
├── .gitignore
├── .gitattributes
├── LICENSE
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

| Ordner | Funktion |
|---|---|
| `data/` | Originaldaten und aufbereitete Datensätze |
| `src/` | Wissenschaftlicher Python-Quellcode |
| `models/` | Gespeicherte Modellartefakte |
| `reports/` | Kennzahlen, Datenprüfungen und Grafiken |
| `website/` | Interaktive React-Webanwendung |
| `docs/` | Wissenschaftliche Projektdokumentation |
| `branding/` | Visuelle Projektidentität |
| `.github/` | Automatisierte GitHub-Workflows |

Die Originaldaten müssen aufgrund ihrer Grösse
gegebenenfalls separat heruntergeladen werden.

Die dargestellte Struktur umfasst auch lokal erzeugte
und für die Reproduktion vorgesehene Verzeichnisse.

---

## 10. Installation und Reproduzierbarkeit

### Dokumentierte Softwareumgebung

Aktueller lokaler Umgebungsstand,
überprüft am 4. Dezember 2026:

| Software | Version |
|---|---|
| Python | 3.13.9 |
| NumPy | 2.5.3 |
| pandas | 3.0.6 |
| SciPy | 1.18.1 |
| scikit-learn | 1.9.1 |
| XGBoost | 3.4.1 |
| PyTorch | 2.15.0 |
| GeoPandas | 1.2.1 |
| Shapely | 2.2.0 |
| Pyogrio | 0.13.0 |
| Pyproj | 3.8.0 |
| Certifi | 2026.10.23 |
| Matplotlib | 3.11.2 |
| Node.js | 26.14.0 |
| npm | 11.21.3 |
| Vite | 8.4.1 |
| Vitest | 5.1.2 |

Die dokumentierten Versionen entsprechen der aktuell
überprüften lokalen Entwicklungsumgebung auf macOS
mit Apple Silicon.

Sie sind nicht zwingend mit sämtlichen ursprünglich
beim Modelltraining verwendeten Versionen identisch.

### 10.1 Repository herunterladen

```bash
git clone https://github.com/WildFireForecast/wildfire_prediction_for_italy.git
cd wildfire_prediction_for_italy
```

Falls Git-LFS-Dateien verwendet werden, müssen auch
die entsprechenden Dateiinhalte heruntergeladen werden.

### 10.2 Python-Umgebung einrichten

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Für eine möglichst vergleichbare Umgebung sollte
Python 3.13.9 verwendet werden.

Unter Windows erfolgt die Aktivierung beispielsweise
in PowerShell mit:

```powershell
.venv\Scripts\Activate.ps1
```

### Abhängigkeitsdateien

| Datei | Funktion |
|---|---|
| `requirements.txt` | Strukturierte Liste der identifizierten Projektabhängigkeiten |
| `requirements-lock.txt` | Dokumentierter Paketstand der lokalen Python-Umgebung |

Die Lock-Datei enthält auch Bibliotheken, die im Rahmen
früherer Entwicklungsarbeiten installiert wurden.

Ein vollständig plattformübergreifend identischer
Neuaufbau wird dadurch nicht garantiert.

### 10.3 Originaldaten bereitstellen

Die Originaldateien werden von
[Zenodo](https://zenodo.org/records/17201754)
heruntergeladen.

Erwartete Ablage:

```text
data/raw/
├── positives.csv
└── negatives.csv
```

Die geografischen Landesgrenzen von Eurostat GISCO
werden durch das Filterungsskript bei Bedarf heruntergeladen.

### 10.4 Datenaufbereitung

Die nachfolgenden Befehle rekonstruieren die
wissenschaftliche Datenaufbereitung.

Sie können bestehende aufbereitete Dateien überschreiben.
Für einen vollständigen Neuaufbau wird deshalb eine
separate Arbeitskopie des Repositorys empfohlen.

```bash
python src/preprocessing/01_filter_italy.py
python src/preprocessing/02_check_data.py
python src/preprocessing/03_split_samples.py
python src/preprocessing/04_prepare_inputs.py
python src/preprocessing/05_build_baseline_tables.py
```

| Skript | Aufgabe |
|---|---|
| `01_filter_italy.py` | Geografische Auswahl der Italien-Samples |
| `02_check_data.py` | Prüfung der Datenstruktur und Datenqualität |
| `03_split_samples.py` | Zeitliche Aufteilung der Samples |
| `04_prepare_inputs.py` | Vorbereitung der historischen Eingabesequenzen |
| `05_build_baseline_tables.py` | Erstellung der tabellarischen Eingabedaten |

### 10.5 Wissenschaftliche Datenprüfungen

```bash
python src/validation_checks/07_check_target_day.py
python src/validation_checks/08_check_labels.py
python src/validation_checks/09_check_label_over_time.py
python src/validation_checks/10_audit_target_timing.py
```

Die Ergebnisse der Datenprüfungen werden unter
`reports/validation_checks/` dokumentiert.

### 10.6 Modellentwicklung

Die nachfolgenden Skripte bilden die Grundlage
für die Rekonstruktion der Modellvarianten.

**Hinweis:** Diese Befehle können vorhandene Modelle
und Validierungsergebnisse überschreiben.

Ein erneutes Training sollte ausschliesslich in
einer separaten Arbeitskopie durchgeführt werden.

#### Logistische Regression

```bash
python src/models/logistic_regression/06_train_logistic.py
```

#### XGBoost

```bash
python src/models/xgboost/train_xgboost_2A.py
python src/models/xgboost/prepare_features_2B.py
python src/models/xgboost/train_xgboost_2B.py
python src/models/xgboost/tuning/tune_xgboost.py
```

#### LSTM

```bash
python src/models/lstm/train_lstm.py
python src/models/lstm/tuning/tune_lstm.py
```

#### Transformer

```bash
python src/models/transformer/train_transformer_4A.py
python src/models/transformer/train_transformer_4B.py
python src/models/transformer/tuning/tune_transformer.py
```

Die einzelnen Skripte, Konfigurationen und gespeicherten
Modellartefakte dokumentieren die ursprüngliche
Modellentwicklung.

Die angegebene Trainingsreihenfolge wurde bei der
abschliessenden technischen Prüfung nicht vollständig
neu ausgeführt.

Ein erneutes Training kann insbesondere bei neuronalen
Netzen aufgrund von Hardware, Zufallsstartwerten und
Softwareversionen zu abweichenden Ergebnissen führen.

### 10.7 Gespeicherte Modelle überprüfen

Die Ladefähigkeit und Konfiguration der gespeicherten
Modelle können über die zentrale Teststeuerung
überprüft werden.

```bash
python src/evaluation/final_test/run_final_test.py --check
```

Diese Prüfung verwendet keine unabhängigen Testdaten
für eine erneute Evaluation.

Geprüft werden abhängig von der Modellfamilie:

- Ladefähigkeit der Modellartefakte
- Anzahl und Reihenfolge der Eingabemerkmale
- Verfügbarkeit der Vorhersagefunktionen
- Rekonstruktion neuronaler Modellgewichte
- Zugehörige Preprocessing-Objekte
- Sequenzlänge
- Architekturparameter

Alle acht gespeicherten Modelle wurden am
4. Dezember 2026 erfolgreich geprüft.

### 10.8 Finale Evaluation

Die erneute finale Testevaluation ist durch einen
zentralen Freigabemechanismus geschützt.

Die offiziellen Testergebnisse wurden bereits erzeugt
und unter `reports/final_test/` gespeichert.

Für die Betrachtung der Ergebnisse ist keine erneute
Evaluation erforderlich.

Der Schutzmechanismus soll verhindern, dass die
zurückgehaltenen Testdaten unkontrolliert für
Modellentwicklung oder Hyperparameter-Optimierung
verwendet werden.

### 10.9 Auswertung gespeicherter Ergebnisse

Die gespeicherten Vorhersagen können mit den
vorhandenen Auswertungsskripten erneut verarbeitet werden.

```bash
python src/evaluation/final_test/compare_final_results.py
python src/evaluation/final_test/create_final_figures.py
```

Diese Skripte können bestehende Vergleichstabellen
und Grafiken neu erzeugen.

Zur Vermeidung unbeabsichtigter Änderungen an den
offiziellen Ergebnissen wird die Ausführung in einer
separaten Arbeitskopie empfohlen.

### 10.10 Reproduzierbarkeit richtig einordnen

| Ebene | Prüfstand |
|---|---|
| Installation fehlender Python-Abhängigkeiten | Durchgeführt |
| Python-Abhängigkeitsprüfung | Bestanden |
| Import zentraler Python-Bibliotheken | Bestanden |
| Laden aller acht gespeicherten Modelle | Bestanden |
| Vollständiger Neuaufbau der Python-Umgebung | Nicht durchgeführt |
| Erneutes Training sämtlicher Modelle | Nicht durchgeführt |
| Erneute wissenschaftliche Testevaluation | Nicht durchgeführt |
| Installation der Website-Abhängigkeiten | Bestanden |
| Automatisierte Website-Tests | Durchgeführt |
| Produktionsbuild der Website | Bestanden |

---

## 11. Website lokal starten

Die bereits exportierten wissenschaftlichen Ergebnisse
ermöglichen den Betrieb der Website ohne erneutes
Modelltraining.

### 11.1 Installation

Node.js und npm müssen installiert sein.

```bash
cd website
npm ci
```

`npm ci` verwendet die in `package-lock.json`
festgelegten JavaScript-Abhängigkeiten.

### 11.2 Entwicklungsserver

```bash
npm run dev
```

Anschliessend die im Terminal angezeigte lokale
Adresse im Browser öffnen.

Standardmässig:

```text
http://localhost:5173/
```

Der Entwicklungsserver kann mit `Ctrl + C`
beendet werden.

### 11.3 TypeScript-Prüfung

```bash
npm run typecheck
```

### 11.4 Unit-Tests

```bash
npm test
```

### 11.5 End-to-End-Tests

Beim erstmaligen Ausführen muss der benötigte
Playwright-Browser installiert werden.

```bash
npx playwright install chromium
npm run test:e2e
```

### 11.6 Produktionsbuild

```bash
npm run build
```

Die für die Veröffentlichung erzeugten Dateien
befinden sich anschliessend unter:

```text
website/dist/
```

### 11.7 Produktionsvorschau

```bash
npm run preview
```

### 11.8 Wissenschaftlichen Datenexport rekonstruieren

Der Datenexport verbindet die gespeicherten
wissenschaftlichen Ergebnisse mit der Webanwendung.

Das zentrale Exportskript befindet sich unter:

```text
website/scripts/export_data.py
```

Die bereits erzeugten Website-Daten befinden sich unter:

```text
website/public/data/
```

Ein erneuter Export ist für den normalen Betrieb
der Website nicht erforderlich.

Für einen Neuaufbau müssen die vom Exportskript
benötigten wissenschaftlichen Quelldateien vollständig
vorhanden sein.

Da der Export bestehende Website-Datendateien
überschreiben kann, sollte er in einer separaten
Arbeitskopie durchgeführt werden.

---

## 12. Technische Qualitätsprüfung

Die abschliessende technische Prüfung wurde am
**4. Dezember 2026** durchgeführt.

Ziel war die Überprüfung der aktuellen Entwicklungsumgebung,
der gespeicherten Modelle und der Webanwendung.

Dabei wurden keine Modelle erneut trainiert und keine
offiziellen Testergebnisse neu berechnet.

### 12.1 Gesamtübersicht

| Prüfbereich | Ergebnis |
|---|---|
| Installation fehlender Python-Bibliotheken | Erfolgreich |
| Python-Abhängigkeitsprüfung | Keine Konflikte gemeldet |
| Import zentraler Python-Bibliotheken | Erfolgreich |
| Gespeicherte Modellartefakte | 8 von 8 erfolgreich geprüft |
| Website-Abhängigkeiten | Erfolgreich installiert |
| npm Audit | 0 gemeldete Schwachstellen |
| TypeScript-Prüfung | Bestanden |
| Unit-Tests | 21 von 21 bestanden |
| Playwright-Browser-Tests | 37 bestanden, 3 übersprungen |
| Fehlgeschlagene Browser-Tests | 0 |
| Produktionsbuild | Erfolgreich |
| Lokaler Entwicklungsserver | Erfolgreich gestartet |

### 12.2 Prüfung der Modellartefakte

| Modell | Merkmale | Sequenzlänge | Ergebnis |
|---|---:|---|---|
| 1A | 25 | Einzelner Zeitschritt | Bestanden |
| 1B | 27 | Einzelner Zeitschritt | Bestanden |
| 2A | 27 | Einzelner Zeitschritt | Bestanden |
| 2B | 41 | Einzelner Zeitschritt und Aggregate | Bestanden |
| 3A | 25 | 59 | Bestanden |
| 3B | 27 | 59 | Bestanden |
| 4A | 25 | 59 | Bestanden |
| 4B | 27 | 59 | Bestanden |
| **Gesamt** | | | **8/8 bestanden** |

Die Prüfung bestätigte die technische Ladefähigkeit
und die überprüften Modellkonfigurationen.

Sie stellt keine erneute wissenschaftliche Evaluation
der Modellleistung dar.

### 12.3 Unit-Tests

Die automatisierten Unit-Tests wurden mit Vitest ausgeführt.

| Testdatei | Bestanden | Fehlgeschlagen |
|---|---:|---:|
| `tests/unit/i18n.test.ts` | 6 | 0 |
| `tests/unit/data.test.ts` | 15 | 0 |
| **Gesamt** | **21** | **0** |

Die Tests prüfen insbesondere die Mehrsprachigkeit
und die Verarbeitung der wissenschaftlichen Website-Daten.

### 12.4 End-to-End-Tests

Die automatisierten Browser-Tests wurden mit Playwright
in Desktop- und Mobile-Browserkonfigurationen ausgeführt.

| Testumgebung | Vorgesehen | Bestanden | Übersprungen | Fehlgeschlagen |
|---|---:|---:|---:|---:|
| Desktop | 20 | 20 | 0 | 0 |
| Mobile | 20 | 17 | 3 | 0 |
| **Gesamt** | **40** | **37** | **3** | **0** |

Ausführungsdauer: 42 Sekunden.

Unter den 37 bestandenen Tests befinden sich auch
20 automatisierte Screenshot-Testfälle.

### 12.5 Geprüfte Website-Funktionen

| Funktion | Desktop | Mobile |
|---|---|---|
| Laden sämtlicher Seiten | Bestanden | Bestanden |
| Deutsche und englische Inhalte | Bestanden | Bestanden |
| Sprachwechsel und Speicherung | Bestanden | Übersprungen |
| Wechsel zwischen Dark und Light Mode | Bestanden | Bestanden |
| Behandlung unbekannter Routen | Bestanden | Bestanden |
| Darstellung der Risikokarte | Bestanden | Bestanden |
| Verfügbarkeit aller acht Modelle | Bestanden | Bestanden |
| Sample-Detailansicht per Deep Link | Bestanden | Bestanden |
| Filter für falsche Vorhersagen | Bestanden | Übersprungen |
| Darstellung offizieller Modellkennzahlen | Bestanden | Bestanden |
| Wissenschaftlicher Modus mit ROC-Kurven | Bestanden | Übersprungen |
| Screenshot-Erstellung aller fünf Seiten | Bestanden | Bestanden |

Drei mobile Testfälle wurden übersprungen.

Diese betreffen:

- Sprachwechsel und Speicherung der Sprache
- Filterung falscher Modellvorhersagen
- Wissenschaftlichen Modus mit ROC-Kurven und Ergebnistabelle

Übersprungene Tests gelten nicht als bestanden.
Es wurden jedoch keine fehlgeschlagenen Tests gemeldet.

Die automatische Screenshot-Erstellung bestätigt
nicht automatisch die vollständige visuelle Qualität
sämtlicher Seiten.

### 12.6 Produktionsbuild

Der Produktionsbuild wurde mit Vite erfolgreich erstellt.

| Eigenschaft | Ergebnis |
|---|---|
| TypeScript-Kompilierung | Erfolgreich |
| Verarbeitete Module | 2'785 |
| Build-Status | Erfolgreich |
| Lokaler Entwicklungsserver | Erfolgreich gestartet |

### 12.7 Umfang der technischen Prüfung

Die technische Prüfung bestätigt die Funktionsfähigkeit
der überprüften Komponenten in der dokumentierten
lokalen Entwicklungsumgebung.

Sie ersetzt weder einen vollständigen Neuaufbau des
Projekts auf einem anderen System noch ein erneutes
Training aller Modellvarianten.

Auch die abschliessende manuelle visuelle Kontrolle
sämtlicher Website-Ansichten ist davon zu unterscheiden.

---

## 13. Technologien

### Machine Learning und Datenverarbeitung

| Technologie | Verwendung |
|---|---|
| Python | Wissenschaftliche Implementierung |
| NumPy | Numerische Berechnungen |
| pandas | Datenaufbereitung |
| SciPy | Wissenschaftliche Berechnungen |
| scikit-learn | Klassifikation, Preprocessing und Evaluation |
| XGBoost | Boosting-Modelle |
| PyTorch | LSTM und Transformer |
| GeoPandas | Geografische Datenverarbeitung |
| Shapely | Geometrische Berechnungen |
| Matplotlib | Wissenschaftliche Visualisierungen |
| Joblib | Speicherung von Modellartefakten |

### Webanwendung

| Technologie | Verwendung |
|---|---|
| React | Komponentenbasierte Benutzeroberfläche |
| TypeScript | Typisierte JavaScript-Entwicklung |
| Vite | Entwicklungsserver und Produktionsbuild |
| Tailwind CSS | Gestaltung und responsives Layout |
| MapLibre GL | Interaktive geografische Karten |
| D3 | Datenvisualisierung |
| i18next | Mehrsprachigkeit |
| Motion | Animationen |
| Vitest | Automatisierte Unit-Tests |
| Playwright | Automatisierte Browser-Tests |
| GitHub Pages | Veröffentlichung der Website |

---

## 14. Wissenschaftliche Grundlagen

### Forschungsdaten

**Kondylatos, S. (2025).**
A dataset for time-series wildfire danger forecasting.

[DOI: 10.5281/zenodo.17201754](https://doi.org/10.5281/zenodo.17201754)

**Kondylatos et al. (2023).**
Mesogeos: A multi-purpose dataset for data-driven
wildfire modeling in the Mediterranean.

[Wissenschaftliche Publikation](https://arxiv.org/abs/2306.05144)

### Machine Learning

**Chen, T., & Guestrin, C. (2016).**
XGBoost: A scalable tree boosting system.

[DOI: 10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)

**Hochreiter, S., & Schmidhuber, J. (1997).**
Long short-term memory.

[DOI: 10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735)

**Vaswani et al. (2017).**
Attention is all you need.

[Wissenschaftliche Publikation](https://arxiv.org/abs/1706.03762)

**Pedregosa et al. (2011).**
Scikit-learn: Machine learning in Python.

[Wissenschaftliche Publikation](https://jmlr.org/papers/v12/pedregosa11a.html)

### Geografische Referenzdaten

**Eurostat GISCO**

Geografische Landesgrenzen, Referenzjahr 2024,
Massstab 1:1 Million, Koordinatensystem EPSG:4326.

[Eurostat GISCO](https://ec.europa.eu/eurostat/web/gisco)

Die vollständigen wissenschaftlichen Literaturangaben
und weiterführenden Quellen befinden sich im Projektbericht.

---

## 15. Projektteam

<div align="center">

### Varsan Nanendram & Sibirnan Gnaneswaran

**Fachhochschule Nordwestschweiz (FHNW)**

BSc Business Artificial Intelligence

Maschinelles Lernen und wissensbasierte Systeme

Herbstsemester 2026

</div>

Das Projekt umfasst die wissenschaftliche Untersuchung,
Datenaufbereitung, Modellentwicklung, Evaluation,
Ergebnisinterpretation und Entwicklung einer
interaktiven Webanwendung.

Der vollständige wissenschaftliche Projektbericht steht als PDF zur Verfügung:

**[WildFireForecast – Projektbericht HS 2026 (PDF)](docs/WildFireForecast_Projektbericht_HS2026.pdf)**

---

## 16. Lizenz und Nutzung

Die Lizenzbedingungen des Repositorys sind in der
Datei [LICENSE](LICENSE) dokumentiert.

Für externe Forschungsdaten, geografische Referenzdaten,
Kartenmaterial und Softwarebibliotheken gelten die
jeweiligen Nutzungsbedingungen der ursprünglichen Anbieter.

Die Nutzung und Weiterverarbeitung dieser Daten
erfordert die Beachtung der entsprechenden
Lizenz- und Quellenangaben.

### Wissenschaftlicher Nutzungshinweis

WildFireForecast ist ein wissenschaftliches
Hochschulprojekt.

Die Anwendung dient der Untersuchung und
Visualisierung historischer Modellvorhersagen.

Sie ist kein operatives Waldbrandwarnsystem
und nicht für sicherheitskritische Entscheidungen
über aktuelle Waldbrandgefahren vorgesehen.

---

<div align="center">

<img src="branding/github-avatar.svg" width="65" alt="WildFireForecast">

### WildFireForecast

Data · Machine Learning · Scientific Exploration

**FHNW — Business Artificial Intelligence — 2026**

[Interaktive Website](https://wildfireforecast.github.io/wildfire_prediction_for_italy/)
· [GitHub Repository](https://github.com/WildFireForecast/wildfire_prediction_for_italy)

</div>
