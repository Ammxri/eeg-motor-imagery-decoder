# Fortschritt – EEG Motor-Imagery Decoder

Freigabemodus A (A-01). Git: Arbeitszweig `dev`, Feature-Branches `feat/step-NN-…`, Tags `step-01` … `step-15`;
`main` erhält den Stand zur Abnahme. Kein Push ohne Freigabe.

## Phasen

| Phase | Inhalt | Tag | Gate / Ergebnis |
|---|---|---|---|
| P0 | Gerüst, Lock-Dateien (uv, Python 3.13), Config, Seeds, CI-Skelett | `step-01` | – |
| P0 | Datenlader A, Prüfung der Aufnahmen | `step-02` | Proband 1 lädt: 64 Kanäle, 160 Hz, T1/T2 ✔ |
| P2 | Vorverarbeitung (Referenz, FIR 8–30 Hz, Epochen) | `step-03` | – |
| P1 | CSP (MNE + Lehrbuchversion), Referenz-Reproduktion | `step-04` | **Gate 1 bestanden:** 0,922 vs. 0,922 dokumentiert |
| P3 | CSP + LDA, CSP + SVM mit verschachtelter CV | `step-05` | – |
| P2 | Evaluation, Permutationstest, Wilcoxon, Leakage-Test | `step-06` | – |
| P2/P3 | Pipeline, Abbildungen, CLI, Notebook | `step-07` | **Gate 2 bestanden** (Lauf über alle Probanden, ohne EEGNet): CSP + LDA 0,570 im Mittel, Wilcoxon p ≈ 1·10⁻⁵; CSP + SVM 0,561, p ≈ 8·10⁻⁵; 106 gültige Probanden |
| P4 | EEGNet | `step-08` | Gate 3 (Zeit): Kern komplett, Should-Features umgesetzt |
| P5 | Rang-Optimierung, Datensatz B (BNCI2014_001) | `step-09` | Zeitbezug geprüft und korrigiert (A-14) |
| P6/P7 | Korrektur Lehrbuch-CSP (A-17), README, CITATION, Matrix, Ergebnisse (quick und full) | `step-10` | Abnahme siehe unten |

## Endläufe (Code-Stand `step-09`, Revision cf9c254)

| Lauf | Probanden | Laufzeit | CSP + LDA | CSP + SVM | EEGNet |
|---|---|---|---|---|---|
| physionet quick | 5 | 8,9 min (unter Parallel-Last) | 0,604 | 0,591 | 0,578 |
| physionet full | 106 (3 ausgeschlossen) | 42,8 min, 16 logische Kerne | 0,570 ± 0,136, p ≈ 1·10⁻⁵ | 0,561 ± 0,136, p ≈ 8·10⁻⁵ | 0,525 ± 0,070, p ≈ 1·10⁻⁴ |
| bnci2014_001 quick | 3 | 3,9 min | 0,808 | 0,789 | 0,801 |
| bnci2014_001 full | 9 | 6,6 min | 0,785 ± 0,134, p = 0,002 | 0,761 ± 0,141, p = 0,002 | 0,734 ± 0,184, p = 0,004 |

Werte: mittlere Accuracy ± SD über Probanden, p = einseitiger Wilcoxon gegen 0,5 (Quelle: `results/*/*/summary.json`).
Permutationstest (CSP + LDA): A full 26 von 106 Probanden signifikant (200 Permutationen), B full 9 von 9.
LDA/SVM-Zahlen des Gate-2-Laufs (ohne EEGNet, vor A-15) und des Endlaufs sind identisch (NFR-01).

## Erweiterung nach v1.0.0 (D-02, 09.12.2026)

| Schritt | Inhalt | Tag | Ergebnis |
|---|---|---|---|
| X-02 | LOSO + Literaturvergleich (`cross_subject.py`, `literature.py`) | `step-11` | siehe Tabelle unten; README „Honest test“ |
| X-03 | Pseudo-online (`online.py`) | `step-12` | Online 0,771 ± 0,153 vs. offline 0,785; Latenz Median 1,0 ms (p99 2,2 ms); Drift −0,026 pro Lauf |
| X-04 | Idle-Erkennung (`idle.py`) | `step-12` | Gate: Befehle in Ruhe 100 % → 23 %, 5,2 Fehlauslösungen/min, Aktivierung 89 %, Latenz 1,25 s |
| X-05 | Closed-Loop-Demo (`demo.py`) | `step-12` | Proband 3, Lauf 1: 15 Treffer, 1 Fehltreffer, 8 ohne Ziel; mp4 3,8 MB, GIF 1,1 MB |
| – | README, Interpretation, Doku | `step-13` | – |

LOSO-Endläufe (alle von einem sauberen Stand, Revision im jeweiligen `summary.json`):

| Lauf | Probanden | Laufzeit | CSP + LDA | CSP + SVM | EA + CSP + LDA | EEGNet |
|---|---|---|---|---|---|---|
| physionet loso-full | 106 | 200,8 min | 0,582 | 0,580 | 0,652 | 0,579 |
| physionet loso-wang2020-full | 106 | 44,2 min | 0,518 | – | 0,676 | 0,827 |
| bnci2014_001 loso-full | 9 | 42,3 min | 0,611 | 0,602 | 0,703 | 0,698 |
| bnci2014_001 loso-hewu2020-full | 9 | 0,8 min | 0,674 | – | 0,694 | – |

Literaturvergleich: bei nahem Protokoll Abweichung ≤ 0,01 (He & Wu CSP + LDA, Lotte & Guan, Junqueira et al.,
Wang et al.), EA −0,04 (etwa ein Standardfehler bei 9 Probanden). Die 0,827 mit Wang-Protokoll ist breitbandig und
nicht auf Artefakte geprüft (README, Limitations). Pseudo-online 4,0 min, Idle 8,0 min (je 9 Probanden).

Tests nach dem Merge auf `dev` (09.12.2026, Auswahl wie in CI): 91 grün, Coverage 84 %, `ruff` grün. `online.py`
und `idle.py` liegen in dieser Auswahl unter 50 %, weil ihre Probandentests Datensatz B brauchen (Marker `bnci`).

Veröffentlichung v1.1.0: Version 1.1.0 in `pyproject.toml`, `__init__.py` und `CITATION.cff`; `main` per
Fast-Forward auf `dev` (71711b7). Nach Freigabe (09.12.2026) `main`, `dev` und die Tags `step-11` … `step-13`,
`v1.1.0` gepusht; CI für `main` und `dev` grün. Am 10.12.2026 Release „v1.1.0 – Leave-one-subject-out,
pseudo-online, idle detection, closed-loop demo“ aus dem Tag `v1.1.0` angelegt (ohne Anhang, Guide privat nach
D-01). README auf github.com geprüft: Tabellen, Abbildungen, GIF und Mermaid-Diagramm werden dargestellt.

## Leserfrage nach v1.1.0 (D-04, 21.12.2026)

| Schritt | Inhalt | Tag | Ergebnis |
|---|---|---|---|
| X-06 | Vorverarbeitungs-Varianten und Riemann-Modelle auf den Folds von `run` (`variants.py`) | `step-14` | siehe unten; README „Pre-processing choices and a Riemannian baseline“ |

Endläufe (Revision db01cb8, sauberer Stand), mittlere Accuracy mit der Standard-Vorverarbeitung:

| Lauf | Probanden | Laufzeit | CSP + LDA | MDM | TS + LR |
|---|---|---|---|---|---|
| physionet variants-full | 106 | 7,6 min | 0,570 | 0,510 | 0,570 |
| bnci2014_001 variants-full | 9 | 2,0 min | 0,785 | 0,773 | 0,802 |

CSP + LDA mit Standard-Vorverarbeitung reproduziert den Hauptlauf je Proband (größte Abweichung 0,00004, Rundung
der CSV). Notch ohne messbare Wirkung: Der Bandpass dämpft die Netzfrequenz schon um 98 dB (A) bzw. 69 dB (B).
Holm-signifikant in der Familie „Variante gegen Standard“ ist nur 4–40 Hz mit CSP + LDA in A (−0,027, Holm
p = 0,045). ICA, EOG-Regression und Trial-Ausschluss verändern die mittlere Accuracy um höchstens 1,3 Prozentpunkte
(ICA in B, TS + LR), nie signifikant.
TS + LR gegen CSP + LDA: −0,001 (A), +0,017 (B), beides nicht signifikant. MDM: −0,061 in A (Holm p < 0,001,
gegen Zufall p = 0,59), −0,012 in B.

## Leserfrage nach v1.2.0 (D-05, 27.12.2026)

| Schritt | Inhalt | Tag | Ergebnis |
|---|---|---|---|
| X-07 | Stabilität je Proband: neue Folds, neue Permutationen, andere Daten (`stability.py`) | `step-15` | siehe unten; README „Do the same people stay above chance?“ |

Endläufe (Revision 46b9e0e, sauberer Stand; der Laptop lief stark gedrosselt):

| Lauf | Probanden | Laufzeit | über Zufall im Hauptlauf | je neuem Fold-Seed (20) | andere Daten |
|---|---|---|---|---|---|
| physionet stability-full | 106 | 37,3 min | 26 | 20–29, davon im Mittel 21 der 26 | Leave-one-run-out: 27, davon 21 der 26 |
| bnci2014_001 stability-full | 9 | 9,5 min | 9 | je Tag für sich 7–9 | Tage getauscht: 8 |

Von den 26 bestehen 11 bei allen 20 Seeds, 15 manchmal; von den übrigen 80 bestehen 57 nie. Neue Permutationen ändern
fast nichts (25 der 26 in allen fünf Sätzen). Die Accuracy eines Probanden korreliert zwischen zwei Runs nur mit
r = 0,41. Der wiederholte Hauptlauf trifft die Accuracy aller Probanden; die Abweichung der p-Werte erklärt A-36.

Korrigiert: In dieser Datei und in der Matrix stand für ICA, EOG-Regression und Ausschluss „unter einem Prozentpunkt“;
richtig sind höchstens 1,3 (B, ICA, TS + LR).

## Tests

Lokal (Windows 11, Python 3.13.7), Auswahl wie in CI (`-m "not bnci"`): 57 Tests grün, Coverage 97,5 %
(Mindestwert 80 %). Zusätzlich lokal `test_bnci_subject_1_loads` grün. `ruff check` und `ruff format --check` grün.
Notebook 01 mit nbclient ausgeführt, ohne Fehlerausgaben.

## Notizen

- 30.11.2026: Download PhysioNet (Runs 4/8/12 aller 109 Probanden, Runs 6/10/14 von Proband 1): 330 Dateien,
  803 MB, 31 min, zwei Wiederholungen nötig (Retry greift).
- Automatisch ausgeschlossen: S088, S092, S100 (128 Hz statt 160 Hz). Keine weiteren Auffälligkeiten.
- MOABB 1.7.2 meldet für BNCI2014_001 eine `FutureWarning` zur Montage (`standard_1005`); sie wird im Lader
  unterdrückt, weil sie aus MOABB stammt und keine Auswirkung auf die Daten hat.
- Gate-2-Lauf (ohne EEGNet, vor der Rang-Optimierung, unter Parallel-Last): 49 min für 109 Probanden.

## Abnahme (30.11.2026)

| ID | Ergebnis | Nachweis |
|---|---|---|
| AK-01 | erfüllt | Frischer Klon (`git clone -b dev`) in leeren Ordner, Windows 11, `py -3.13 -m venv`, `pip install -r requirements.lock`, `pip install -e . --no-deps` (9,4 min), dann `python -m mi_decoder run --dataset physionet --mode quick` ohne Fehler (4,0 min inkl. EEGNet) |
| AK-02 | erfüllt | Vergleich `metrics_per_subject.csv` frisch vs. committet: größte Abweichung 0,0000 (LDA/SVM, alle vier Metriken; EEGNet ebenfalls 0,0000) |
| AK-03 | erfüllt | Referenz-Reproduktion 0,922 (dokumentiert 0,922, Abweichung 0,0002) |
| AK-04 | erfüllt | CSP + SVM auf A: 0,561 ± 0,136 über 106 Probanden, Wilcoxon gegen 0,5 p ≈ 8·10⁻⁵ |
| AK-05 | erfüllt | lokal 57 Tests grün, Coverage 97,5 %; GitHub Actions auf `main` und `dev` grün (Lint, Tests mit Coverage ≥ 80 %, Notebook per nbmake, Ubuntu, ca. 10 min) |
| AK-06 | erfüllt | README auf github.com geprüft: CI-Badge „passing“, Tabellen, drei Abbildungen geladen, Mermaid-Diagramm gerendert, „Cite this repository“ aus CITATION.cff |
| AK-07 | privat erfüllt | Guide-PDF baut mit einem Befehl (rund 215 Seiten), alle Kapitel nach Schablone, Zahlen aus den Ergebnisdateien, 0 Lücken |
| AK-08 | privat erfüllt | Nachbau aus leerem Ordner: alle Tags `step-01` … `step-10` dateigleich; quick-Lauf im Nachbau identisch (Abweichung 0,0000) |
| AK-09 | erfüllt (macOS nicht geprüft) | Windows/PowerShell-Schnellstart durchgespielt (AK-01). Colab am 30.11.2026 über den Badge geöffnet (Konto des Projektverantwortlichen), „Alle ausführen“: alle Zellen ohne Fehler, ca. 10 min; Referenz 0,9222; CSP + LDA 0,600 (lokal 0,604), CSP + SVM 0,591 (gleich). Die kleine Abweichung kommt von den aktuellen Paketversionen in Colab (Installation ohne Lock-Datei); exakt reproduzierbar ist der Lauf mit `requirements.lock` |
| AK-10 | erfüllt | 102 versionierte Dateien, keine Rohdaten, größte Datei 0,3 MB; Lizenzen und Zitationen im README und in `CITATION.cff` |
| AK-11 | erfüllt | `ANFORDERUNGEN.md` |

### Veröffentlichung

30.11.2026: Repository `https://github.com/Ammxri/eeg-motor-imagery-decoder` (öffentlich) vom Projektverantwortlichen
angelegt; `main`, `dev` und die Tags `step-01` … `step-10`, `v1.0.0` nach Freigabe gepusht. Die Tags gingen in einem
Push hoch (mehr als drei Tags lösen bei GitHub keine Workflows aus), daher liefen nur die zwei CI-Läufe für `main`
und `dev`.

Nach Anmeldung des Projektverantwortlichen im Browser gesetzt: Repo-Beschreibung, Topics `eeg`, `bci`,
`motor-imagery`, `mne-python`, `csp`, `eegnet` und Release „v1.0.0 – Motor-imagery EEG decoder“ aus dem Tag `v1.0.0`
(Ergebnistabelle, Reproduktion, Datenzitationen; ohne Anhang, Guide privat nach D-01).

Colab-Test durchgeführt (siehe AK-09). Offene manuelle Schritte: keine. Nicht geprüft bleibt nur macOS.
