# Fortschritt – EEG Motor-Imagery Decoder

Freigabemodus A (A-01). Git: Arbeitszweig `dev`, Feature-Branches `feat/step-NN-…`, Tags `step-01` … `step-10`;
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

## Abnahme

Wird zur Abnahme ergänzt (AK-01 … AK-11).
