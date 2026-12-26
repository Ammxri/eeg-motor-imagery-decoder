# Anforderungsmatrix – EEG Motor-Imagery Decoder

Status: **erfüllt** · **teilweise** · **abgewichen** (mit Begründung in ENTSCHEIDUNGEN.md) · **nicht verifiziert**
(in dieser Umgebung nicht prüfbar, manueller Schritt) · **privat erfüllt** (Guide liegt außerhalb des Repos, D-01).
Stand: 30.11.2026.

## Funktionale Anforderungen

| ID | Prio | Status | Nachweis |
|---|---|---|---|
| FR-01 Datensatz A laden, standardisieren, Montage, quick/full | Must | erfüllt | `data.py`; `test_physionet_subject_1_loads` (64 Kanäle, 160 Hz, T1/T2); Ausschlüsse in `excluded_subjects.csv`/`summary.json`; Montage `colin27_1005` (A-09) |
| FR-02 Referenz-Reproduktion MNE-CSP-Beispiel | Must | erfüllt | `reference.py`; `results/physionet/*/reference_check.json`: 0,922 vs. 0,922 (Gate 1) |
| FR-03 Durchschnittsreferenz, Zero-Phase-FIR 8–30 Hz | Must | erfüllt | `preprocessing.py`; Filterzeilen in `summary.json` (`filter`); `filter_response.png`, `psd_before_after_filter.png` |
| FR-04 Epochen T1→left, T2→right, −1…4 s, Fenster per Config, keine Baseline | Must | erfüllt | `make_epochs`, `epochs_to_arrays`; Drop-Log im Lauf-Log, `n_dropped` je Proband in der CSV |
| FR-05 CSP mit Log-Varianz, Komponenten {2,4,6}, Reg. None/ledoit_wolf, Fit nur in Trainingsfolds | Must | erfüllt | `features.py`, `models.py`; `test_csp_never_sees_test_trials`; `csp_patterns.png` |
| FR-06 Baseline CSP + LDA | Must | erfüllt | `metrics_per_subject.csv` (`csp_lda`) |
| FR-07 CSP + StandardScaler + SVM, verschachtelte CV | Must | erfüllt | `make_nested_svm`; `hyperparameters.csv` (Wahl je Proband und Fold) |
| FR-08 Evaluation A: StratifiedKFold(5, shuffle, 42), vier Metriken, Mittel ± SD, Median | Must | erfüllt | `results/<ds>/<modus>/metrics_per_subject.csv`, `summary.json` (Pfad je Datensatz, A-05) |
| FR-09 Permutationstest je Proband, Wilcoxon gegen 0,5, Anteil signifikant | Must | erfüllt | Spalte `perm_pvalue`; `summary.json` → `permutation`, `group_vs_chance`; README |
| FR-10 Modellvergleich, gepaarter Wilcoxon | Must | erfüllt | `model_comparison.csv`, `model_comparison.png` |
| FR-11 EEGNet (braindecode.models.EEGNet), gleiche Epochen/Folds, Early Stopping, CPU | Should | erfüllt | `make_eegnet`; `eegnet_learning_curves.png`; Ergebnis in FR-10 |
| FR-12 Datensatz B mit denselben Funktionen, Sitzung 1 → 2 | Should | erfüllt | `--dataset bnci2014_001` → `results/bnci2014_001/` |
| FR-13 Abbildungen ≥ 150 dpi, englische Achsen mit Einheiten | Must | erfüllt | `plots.py` (DPI 150); `results/<ds>/<modus>/figures/`; README |
| FR-14 ERD/ERS-Karte C3/C4, Accuracy über die Zeit | Should | erfüllt | `erd_ers_c3_c4.png`, `time_resolved_accuracy.png`, `time_resolved_accuracy.csv` |
| FR-15 Notebook 01, quick, gespeicherte Outputs, CI | Must | erfüllt | `notebooks/01_mi_decoding.ipynb` mit nbclient ausgeführt; nbmake-Schritt in `ci.yml`; 02/03 optional entfallen (A-16) |
| FR-16 CLI `run --dataset … --mode quick|full` | Must | erfüllt | `__main__.py`; `test_cli_reference_and_run` |
| FR-17 Metadaten je Lauf | Must | erfüllt | `summary.json` → `metadata` (Pakete, Seed, Git-Hash, Zeit, Modus), `excluded_subjects`, `runtime_seconds` |

## Nicht-funktionale Anforderungen

| ID | Status | Nachweis |
|---|---|---|
| NFR-01 Pins + Lock, Seeds, zwei Läufe identisch | erfüllt | `requirements*.lock` (A-03); LDA/SVM: wiederholter quick-Lauf identisch; EEGNet identisch auf derselben Maschine, Toleranz ± 0,02 (A-13) |
| NFR-02 Laufzeit quick ≤ 10/20 min, full gemessen | erfüllt | quick inkl. EEGNet 4,0 min (frischer Klon); full A 42,8 min, B 6,6 min; `summary.json` → `runtime_seconds`; README |
| NFR-03 Windows, Linux/macOS, Colab | teilweise | Windows 11 verifiziert (Entwicklung, Tests, Läufe, frischer Klon); Linux über GitHub Actions (Ubuntu) verifiziert; Colab verifiziert (AK-09); macOS nicht verifiziert |
| NFR-04 src-Layout, Type Hints, NumPy-Docstrings, ruff | erfüllt | `ruff check` und `ruff format --check` grün |
| NFR-05 pytest, synthetische Unit-Tests, Leakage-Test, Integrationstest, Coverage ≥ 80 % | erfüllt | 57 Tests grün, Coverage 97,5 % (FORTSCHRITT.md) |
| NFR-06 CI bei Push/PR, Datencache, Badge | erfüllt | `.github/workflows/ci.yml`; Läufe auf `main` und `dev` grün, Badge „passing“ im README |
| NFR-07 Fit nur auf Trainingsfolds, alle Probanden berichtet, Zufall/Signifikanz | erfüllt | Leakage-Test; alle Probanden in CSV und Abbildung; README nennt Zufallsniveau und p-Werte |
| NFR-08 (d × N)-Notation | erfüllt | `features.py`, `preprocessing.py` (Docstrings); Guide Kap. 6 (privat) |
| NFR-09 MIT, CITATION.cff, Datenlizenzen | erfüllt | `LICENSE`, `CITATION.cff`, README |
| NFR-10 MNE_DATA, .env.example | erfüllt | `utils.data_path`, `load_dotenv`; `test_data_path_uses_mne_data` |
| NFR-11 Feature-Branches, Conventional Commits, kein Push ohne Freigabe | erfüllt | `git log --graph`; Tags `step-01` … `step-10` |

## Repository und GitHub

| ID | Status | Nachweis |
|---|---|---|
| GH-01 README-Reihenfolge | erfüllt | README: Pitch → Ergebnisse + Abbildung → Mermaid → Quickstart → Colab → Struktur → Grenzen → Referenzen → Lizenz (Colab-Badge oben und im Quickstart) |
| GH-02 Limitations | erfüllt | README „Limitations“ |
| GH-03 Referenzen | erfüllt | README „References“ |
| GH-04 Release v1.0.0 mit PDF-Guide, Topics | erfüllt, Guide nur Teil 1 | Release v1.0.0, Beschreibung und sechs Topics gesetzt (30.11.2026); Teil 1 des Guides angehängt (14.12.2026, D-03), der vollständige Guide bleibt privat (D-01) |
| GH-05 keine Datei > 5 MB, .gitignore | erfüllt | `git ls-files` geprüft (FORTSCHRITT.md) |

## Guide (privat, D-01)

| ID | Status | Nachweis |
|---|---|---|
| G-01 … G-10 | privat erfüllt | außerhalb des Repos; Build mit einem Befehl, Zahlen aus den Ergebnisdateien, Code aus den Tags |

## Erweiterung nach v1.0.0 (D-02)

| ID | Anforderung | Status | Nachweis |
|---|---|---|---|
| X-02 | Ehrlicher Test: Leave-one-subject-out + Vergleich mit publizierten Werten (Ziel 14.12.2026) | erfüllt (09.12.2026) | `cross_subject.py`, `literature.py`, `configs/published.yaml`; LOSO auf A (106) und B (9), je eigenes und Literatur-Protokoll; 10 publizierte Werte mit Fundstelle; bei nahem Protokoll Abweichung ≤ 0,01 außer EA (−0,04); README-Abschnitt „Honest test“ |
| X-03 | Pseudo-online: Aufnahmen als Live-Stream, Sliding Window, Latenz und Drift | erfüllt (09.12.2026) | `online.py`; `results/bnci2014_001/online-full`: Online 0,771 vs. offline 0,785, Latenz Median 1,0 ms, Drift −0,026 pro Lauf |
| X-04 | Idle-Erkennung: erkennen, wann niemand steuern will | erfüllt (09.12.2026), Ergebnis schwach | `idle.py`; `results/bnci2014_001/idle-full`: Gate senkt Befehle in Ruhe auf 23 %, aber 5,2 Fehlauslösungen pro Minute; Detektor balanced accuracy 0,63 |
| X-05 | Closed-Loop-Demo: dekodiertes Signal bewegt etwas, kurzes Video | erfüllt (09.12.2026) | `demo.py`; `results/demo/closed_loop_demo.mp4` (60 s, 3,8 MB) und GIF-Vorschau; Replay, kein Live-Feedback (A-29) |
| X-06 | Leserfrage (D-04): Bandpass-/Notch-Wahl, Artefakte vor dem Epoching, CSP + LDA gegen Riemann auf denselben Splits | erfüllt (21.12.2026) | `variants.py`; `results/*/variants-full`: Notch wirkungslos (Dämpfung 98/69 dB), ICA/EOG-Regression/Ausschluss höchstens 1,3 Prozentpunkte, nie signifikant, TS + LR 0,570/0,802 gegen CSP + LDA 0,570/0,785 (A/B), MDM in A auf Zufallsniveau |
| X-07 | Leserfrage (D-05): Bleiben dieselben Probanden über Zufall, wenn Seed oder Folds wechseln? | erfüllt (27.12.2026) | `stability.py`; `results/*/stability-full`: A je neuem Fold-Seed 20–29 von 106 über Zufall, im Mittel 21 der 26 aus dem Hauptlauf, 11 davon bei allen 20 Seeds; Leave-one-run-out 27, davon 21 der 26 |

## Abnahme

| ID | Status | Nachweis |
|---|---|---|
| AK-01 Frischer Klon, Installation laut README, quick-Lauf | erfüllt | FORTSCHRITT.md, Abschnitt Abnahme |
| AK-02 Zahlen = committete Ergebnisse (± 0,001) | erfüllt | größte Abweichung 0,0000 |
| AK-03 Referenz-Reproduktion | erfüllt | 0,922 |
| AK-04 CSP + SVM auf A über die Gruppe signifikant über 0,5 | erfüllt | `summary.json` → `group_vs_chance.csp_svm`: p ≈ 8·10⁻⁵ |
| AK-05 Tests, Lint, CI, Notebook | erfüllt | lokal und GitHub Actions grün |
| AK-06 README rendert auf GitHub | erfüllt | geprüft am 30.11.2026 (FORTSCHRITT.md) |
| AK-07 PDF-Guide baut mit einem Befehl | privat erfüllt | |
| AK-08 Nachbau-Pfad aus leerem Ordner | privat erfüllt | alle Tags dateigleich, quick-Lauf im Nachbau identisch |
| AK-09 Windows/PowerShell und Colab Schnellstart | erfüllt | Windows (frischer Klon) und Colab (alle Zellen fehlerfrei) durchgespielt am 30.11.2026 |
| AK-10 keine Rohdaten, keine Datei > 5 MB, Lizenzen | erfüllt | `git ls-files` |
| AK-11 Matrix vollständig | erfüllt | diese Datei |
