# Entscheidungen und Annahmen – EEG Motor-Imagery Decoder

Rangfolge bei Konflikten: Vorgaben des Projektverantwortlichen > PRD > bestehender Code > Annahmen.
IDs: **D** = Entscheidung des Projektverantwortlichen, **A** = Annahme (gilt bis zum Widerspruch).

## Eingaben des Auftrags

| Eingabe | Stand |
|---|---|
| PRD | „PRD – Motor-Imagery-EEG-Decoder (MNE · CSP · SVM/EEGNet)“ vom 30.11.2026; Kopie nur lokal in `.local/prd/` |
| Ausgangslage | neues Projekt, leerer Ordner `eeg-motor-imagery-decoder` |
| Technik | laut PRD: Python, MNE-Python, scikit-learn, braindecode/PyTorch (CPU), MOABB, Jupyter, pytest, ruff, GitHub Actions |
| Zugänge | GitHub-Konto des Projektverantwortlichen; kein `gh`, kein Token in dieser Umgebung; Push nur nach Freigabe |
| Regulatorik | keine Medizinprodukt-Anforderungen; Datenlizenzen ODC-By 1.0 (PhysioNet) und CC BY-ND 4.0 (BNCI) |
| Freigabemodus | A: selbstständig bis zu einem STOPP-Gate, Lücken als Annahmen (A-01) |

## Entscheidungen des Projektverantwortlichen

**D-01 Lern- und Reproduktions-Guide bleibt privat (30.11.2026).** Der Guide (PRD Abschnitt 7) wird gebaut, aber
nicht im Repository veröffentlicht und nicht an das Release gehängt. Er liegt außerhalb des Repos und wird lokal
gebaut. Bewusst abgewichen von G-01 („PDF wird committet“), GH-04 („Release mit angehängtem PDF-Guide“) und R-06
(„PDF in CI bauen“). Das README verweist nicht auf den Guide. Die G-Anforderungen werden außerhalb des Repos
nachgewiesen; in der Matrix steht dafür „privat erfüllt“.

## Annahmen

**A-01 Freigabemodus A.** Die Phasen P0–P7 laufen ohne Rückfrage. Gestoppt wird nur, wenn Gate 1 (Referenz) oder
Gate 2 (Gruppe über Zufall) scheitert, und vor jedem Push.

**A-02 Python 3.13.** MNE 1.13.2, scikit-learn 1.9.1, braindecode 2.1.0, MOABB 1.7.2 und PyTorch 2.15.0 lösen
gemeinsam für Python ≥ 3.12 auf (geprüft am 30.11.2026 mit `uv pip compile --universal`). Lokal und in CI läuft
3.13; `requires-python = ">=3.12"` hält Google Colab offen.

**A-03 Lock-Dateien.** `requirements.lock` (Laufzeit) und `requirements-dev.lock` (plus Tests, Lint, Notebook)
entstehen mit

```
uv pip compile pyproject.toml [--group dev] --universal --python-version 3.12 \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  --emit-index-url --no-header -o requirements[-dev].lock
```

Die Index-Zeilen stehen in der Datei, daher installiert `pip install -r requirements.lock` auf Windows und Linux die
CPU-Variante von PyTorch (`2.15.0+cpu`), auf macOS die normale. uv ist nur zum Erzeugen nötig, nicht zum Installieren.

**A-04 Run-Zuordnung belegt.** Geprüft vor der Implementierung:
- MNE 1.13.2, Docstring von `mne.datasets.eegbci.load_data`, Abschnitt Notes: „4, 8, 12 – Motor imagery: left vs
  right hand“; „6, 10, 14 – Motor imagery: hands vs feet“.
- PhysioNet-Seite des Datensatzes (gelesen am 30.11.2026): T1 ist in den einseitigen Faust-Runs der Beginn der
  (vorgestellten) Bewegung der linken Faust, T2 der rechten Faust; T0 ist Ruhe.
- Folge: Runs 4, 8, 12 mit `T1 → left`, `T2 → right` (FR-04). T0 wird nicht epochiert.

**A-05 Ergebnisablage je Datensatz und Modus.** Zwei Datensätze und zwei Modi passen nicht in die flachen Pfade aus
FR-08/FR-13. Ablage daher unter `results/<datensatz>/<modus>/` mit denselben Dateinamen
(`metrics_per_subject.csv`, `summary.json`, `model_comparison.csv`, `figures/`). Committet werden `full` (Zahlen im
README) und `quick` (Vergleich für AK-02).

**A-06 Baseline fest, Hauptmodell gesucht.** CSP + LDA nutzt die festen Werte des MNE-Beispiels (4 Komponenten,
keine Regularisierung); darauf läuft auch der Permutationstest (FR-09). CSP + SVM sucht in der inneren CV über
Komponenten {2, 4, 6} × Regularisierung {None, ledoit_wolf} × Kernel {linear, rbf} × C {0,1; 1; 10}, also 36
Kombinationen. Das sind genau die Grids aus FR-05 und FR-07, nichts darüber hinaus.

**A-07 Zwei zusätzliche Module.** `reference.py` (FR-02, Gate 1) und `pipeline.py` (Ablauf über alle Probanden, wird
von CLI und Notebook aufgerufen). So bleibt `__main__.py` eine dünne CLI und keine Logik doppelt im Notebook.

**A-08 Klassifikationsfenster Datensatz B: 0,5–2,5 s.** Der Default 1,0–2,0 s gilt für Datensatz A. Für BCI IV 2a
ist 0,5–2,5 s nach dem Cue der übliche Ausschnitt (u. a. Lawhern et al. 2018). Beide Werte stehen in der Config.

**A-09 Montage.** FR-01 verlangt `standard_1005`. MNE 1.13 meldet dafür eine `FutureWarning`: der Name ist
veraltet, entfällt in MNE 1.14 und heißt jetzt `colin27_1005` (dieselben Positionen). Der Code nutzt deshalb
`colin27_1005`. Die Referenz-Reproduktion nutzt denselben Lader; das offizielle Beispiel setzt `spherical_1005`.
Die Montage wirkt nur auf Topomaps, nicht auf die Zahlen.

**A-10 Git.** Arbeitszweig `dev`, je Schritt ein Feature-Branch `feat/step-NN-…` mit Conventional Commits, Merge mit
`--no-ff` nach `dev` und Tag `step-NN` auf dem Merge. `main` erhält den Stand erst zur Abnahme. Kein Push ohne
Freigabe.

**A-11 Zitationen.** Die PhysioNet-Seite nennt als Standardzitation inzwischen Pollard et al. 2026 (Nature Health,
doi:10.1038/s44360-026-00096-z). README nennt diese und die klassische Goldberger et al. 2000, dazu Schalk 2009
(doi:10.13026/C28G6P) und Schalk et al. 2004 (BCI2000).

**A-12 Docker (Could) nicht gebaut.** Drei Basen (Windows, Linux/macOS, Colab) decken NFR-03 ab.

**A-13 EEGNet-Einstellungen.** `braindecode.models.EEGNet` (2.1.0; den Alias `EEGNetv4` gibt es dort nicht mehr)
mit den Voreinstellungen von braindecode (F1 = 8, D = 2 wie im Artikel; Dropout 0,25 – der Artikel nennt 0,5 für
Analysen innerhalb eines Probanden und 0,25 probandenübergreifend; 0,25 bleibt als Standard der Bibliothek, kein
Tuning, siehe Nicht-Ziele). Einzige Anpassung: die zeitliche Kernellänge
deckt wie im Artikel eine halbe Sekunde ab (`sfreq // 2`: 80 Samples bei 160 Hz, 125 bei 250 Hz; im Artikel 64 bei
128 Hz). Training mit AdamW (lr 0,001), Batch 16, höchstens 300 Epochen, Early Stopping (Geduld 30) auf dem
Validierungsverlust, Validierung 20 % stratifiziert aus dem äußeren Trainingsfold. Eingabe in µV als float32.
Ein Torch-Thread je Worker. Zwei Läufe auf derselben Maschine liefern identische EEGNet-Zahlen (geprüft an
Proband 1 und 2); zwischen Betriebssystemen sind kleine Abweichungen möglich, Toleranz für EEGNet ± 0,02.

**A-14 Zeitbezug in Datensatz B geprüft.** MOABB 1.7.2 legt die Klassen-Annotationen von BNCI2014_001 auf den
Cue: Der Stim-Kanal markiert den Trial-Beginn (z. B. 1,0 s), die Annotation liegt 2 s später (3,0 s). Ein erster
Entwurf verschob die Annotationen um weitere 2 s (aus `interval = [2, 6]` geschlossen). Das Decoding über die
Zeit hat den Fehler gezeigt: höchste Genauigkeit *vor* dem vermeintlichen Cue. Ohne Verschiebung liegt die
Genauigkeit vor dem Cue bei 0,5 und steigt danach (Proband 3: 0,49 → 0,92). Der Lader nutzt die Annotationen
unverändert; t = 0 ist in beiden Datensätzen der Cue.

**A-15 CSP-Rang explizit.** Nach der Durchschnittsreferenz hat jede Epoche den Rang C − 1. MNE schätzt den Rang sonst
in jedem CSP-Fit per SVD (rund zwei Drittel der Rechenzeit). Die Pipeline übergibt `rank = C − 1`; die Merkmale sind
identisch (Test `test_explicit_rank_gives_the_same_features`, Proband 2: gleiche Accuracy). Die
Referenz-Reproduktion (FR-02) bleibt wörtlich beim Beispiel und schätzt den Rang selbst.

**A-17 Lehrbuch-CSP korrigiert (step-10).** Beim Schreiben der Erklärungen fiel auf: `csp_filters` mit `ridge` hat
nach der Durchschnittsreferenz die konstante Richtung (1, …, 1) mit λ = 0 als Filter gewählt; ihr Merkmal war
Rundungsrauschen (Notebook: Eigenwerte `[0.694 -0. 0.687 0.247]`). Die Funktion löst das Eigenwertproblem jetzt
zweistufig (Weißung nur im Unterraum mit Varianz, dann Rotation) und liefert höchstens C − 1 Filter. Die
Pipelines nutzen MNE-CSP; alle Ergebnisse sind unberührt. Neue Tests prüfen, dass (1, …, 1) nie Filter wird und
dass die Lösung das verallgemeinerte Eigenwertproblem erfüllt.

**A-18 README aus Vorlage.** Die Zahlen im README werden aus `results/*/full/summary.json` eingesetzt (lokale Vorlage
und Skript unter `.local/`, nicht versioniert), damit README und Ergebnisdateien nicht auseinanderlaufen. Die
Repository-URL `github.com/Ammxri/eeg-motor-imagery-decoder` (CI- und Colab-Badge) ist angenommen (PRD-Vorschlag);
ändert sich der Name beim Anlegen, müssen README und Notebook-Zelle angepasst werden.

**A-16 Optionale Notebooks.** `02_eegnet.ipynb` und `03_bci_iv_2a.ipynb` sind laut FR-15 optional und entfallen;
beides läuft über dieselbe CLI (`--dataset bnci2014_001`) und steht im README.
