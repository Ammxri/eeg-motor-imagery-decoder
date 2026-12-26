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

**D-02 Erweiterung nach v1.0.0 (09.12.2026).** Der Projektverantwortliche gibt vier nächste Schritte vor:
(2) ehrlicher Test mit Leave-one-subject-out und Vergleich mit publizierten Werten als erste externe Messlatte
(Ziel 14.12.2026), (3) Pseudo-online: Aufnahmen als Live-Stream abspielen, Sliding Window, Latenz und Drift messen,
(4) Idle-Erkennung, (5) Closed-Loop-Demo mit kurzem Video. Damit fallen die PRD-Nicht-Ziele „kein
probandenübergreifendes Training“ und „kein Echtzeit-/Online-BCI“ für diese Schritte weg. Umsetzung im selben Repo
als Tags `step-11` ff.; der private Guide wird um Kapitel ergänzt (D-01 gilt weiter).

**D-03 Teil 1 des Guides wird veröffentlicht (14.12.2026).** Die englische Fassung „Learning and Rebuild Guide,
Part 1“ (Vorwort und Kapitel 1–5, Stand v1.0.0) hängt als PDF am Release v1.0.0, und das README verlinkt sie oben.
Das ändert D-01 nur für diesen Teil: Der vollständige Guide bleibt privat, und im Repository selbst liegt kein PDF.

**D-04 Schritt 14 auf eine Leserfrage hin (21.12.2026).** Ein Kommentar unter dem
[Reddit-Beitrag zu Teil 1](https://www.reddit.com/r/BCI/comments/1ykoucv/free_stepbystep_guide_rebuilding_a_motorimagery/) fragt,
wie Bandpass und Notch gewählt und Artefakte vor dem Epoching behandelt wurden, und nach einem Vergleich von
CSP + LDA mit Riemann-Verfahren (pyRiemann) auf denselben Splits. Der Projektverantwortliche entscheidet: echte
Läufe statt nur Text. `step-14` bringt `variants.py` (Vorverarbeitungs-Varianten, MDM und Tangentialraum + LR auf
den Folds von `run`, beide Datensätze), Release v1.2.0 und einen englischen „Part 3“ des Guides (Kapitel zu LOSO,
Online/Idle/Demo und den beiden neuen Fragen). Teil 2 bleibt unverändert; D-01 und D-03 gelten weiter.

**D-05 Schritt 15 auf eine Leserfrage hin (26.12.2026).** Eine Antwort auf einen der Beiträge zu v1.2.0 fragt, ob
dieselben Personen über Zufall bleiben, wenn man den Seed ändert oder die Folds neu mischt. Der
Projektverantwortliche entscheidet: erst messen, dann antworten. `step-15` bringt `stability.py`.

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

**A-19 LOSO-Design (Schritt 2).** Für jeden Probanden s werden alle Modelle auf allen anderen Probanden trainiert
und auf allen Trials von s getestet; Vorverarbeitung wie in der Within-Analyse, alle Sitzungen eines Probanden
zusammen. CSP + SVM wählt seine Einstellungen in einer inneren `GroupKFold(5)` über die Trainingsprobanden. Gruppen-
statistik wie bisher (Wilcoxon gegen 0,5, Binomialschwelle je Proband); dazu der gepaarte Vergleich LOSO gegen
Within je Proband. Ein Permutationstest je Proband entfällt: er hieße 200 Neutrainings auf ~4.700 Trials je Proband.

**A-20 EEGNet über Probanden: GroupKFold(5) bei Datensatz A.** Eine EEGNet-Anpassung auf ~3.800 Trials braucht auf
diesem Rechner etwa 38 s je Epoche mit einem Thread (gemessen: 9,9 s je 1.000 Trials). Echtes LOSO mit 106 Netzen
hätte rund 4 Stunden gedauert, im Wang-Protokoll (3-s-Fenster) etwa das Dreifache. EEGNet läuft bei Datensatz A
deshalb mit `GroupKFold(5)` über Probanden: Jeder Proband wird genau einmal von einem Netz getestet, das ihn nie
gesehen hat – das Schema von Wang et al. 2020. Bei höchstens 10 Probanden (Datensatz B, quick) bleibt es echtes LOSO.
Die verwendete Aufteilung steht in `summary.json` (`metadata.eegnet_split`).

**A-21 Kein Cache für die CSP-Fits.** `Pipeline(memory=…)` hätte die Gittersuche etwa sechsmal schneller gemacht.
Die Prüfung zeigte aber abweichende Kreuzvalidierungs-Werte genau bei den 15 Kombinationen mit `ledoit_wolf`
(ohne Cache sind zwei Läufe bitgleich). Der Cache wurde deshalb wieder entfernt; Korrektheit vor Tempo.

**A-22 Euclidean Alignment als eigene, gekennzeichnete Variante.** EA (He & Wu 2020) zentriert jeden Probanden auf
seine mittlere Kovarianz. Dafür werden die *ungelabelten* Trials des Testprobanden genutzt (wie im Artikel); ein
echtes System bräuchte dafür eine kurze Aufnahme des neuen Nutzers ohne Labels. Deshalb wird `ea_csp_lda` getrennt
berichtet und nie mit den kalibrierungsfreien Modellen vermischt.

**A-23 Literaturprotokolle nachgestellt.** Die publizierten Werte nutzen andere Protokolle als unser Standard.
Damit der Vergleich fair ist, laufen zwei Protokolle zusätzlich mit denselben Funktionen: `wang2020` (Datensatz A,
0–3 s, Breitband ohne 8–30-Hz-Filter, nur der Gleichanteil je Epoche wird entfernt; Modelle CSP + LDA, EA + CSP + LDA,
EEGNet) und `hewu2020` (Datensatz B, nur Trainingssitzung, 0,5–3,5 s; CSP + LDA, EA + CSP + LDA). Die publizierten
Werte stehen mit Quelle, Fundstelle und verbleibenden Unterschieden in `configs/published.yaml`; `python -m mi_decoder
compare` stellt sie unseren Zahlen gegenüber. Werte, die nur aus Sekundärzitaten bekannt sind, wurden nicht
aufgenommen.

**A-24 Parallelität und Speicher.** Unter Windows begrenzt das Commit-Limit (RAM + Auslagerungsdatei) die Zahl der
Prozesse: Jeder Worker lädt PyTorch. 16 Prozesse brachen mit `ArrayMemoryError` ab. Die LOSO-Läufe laufen mit
`--n-jobs` 5 (B), 6 (A) und 2 (A, 3-s-Fenster); EEGNet-Folds halten sich an dieselbe Grenze.

**A-25 Pseudo-online nur mit Datensatz B (Schritt 3).** Ein Live-Betrieb kalibriert vorher und läuft danach. B hat
zwei Aufnahmetage: Kalibrierung auf Tag 1, Wiedergabe von Tag 2 Lauf für Lauf. A hat je Proband nur drei kurze
Imagery-Läufe an einem Tag; dort gäbe es keinen ehrlichen Kalibrier-/Testschnitt. Die Konfiguration erzwingt deshalb
einen Datensatz mit zwei Sitzungen.

**A-26 Kausaler Butterworth statt FIR im Stream.** Der Offline-FIR-Filter ist nullphasig und braucht Zukunft. Im Stream
läuft ein Butterworth-Bandpass 8–30 Hz, Ordnung 4, als `sosfilt` mit mitgeführtem Zustand; der Decoder wird auf genau
so gefilterten Tag-1-Daten kalibriert. Die Gruppenlaufzeit (53 ms bei 12 Hz) steht in `summary.json`. Ein Test
prüft, dass Paketgrößen 1, 7, 10 und 64 Samples bitgleiche Ausgaben liefern und dass das gestreamte Signal dem
kausal gefilterten Gesamtsignal entspricht.

**A-27 Kalibrierfenster und Entscheidung.** Kalibriert wird auf 1-s-Fenstern, die 1,0–4,0 s nach dem Cue enden
(alle 0,25 s), Kreuzvalidierung gruppiert nach Trial, damit Fenster eines Trials nicht in Training und Test landen.
Im Stream entscheidet der Mittelwert von P(right) 1–4 s nach dem Cue über den Trial. Latenz ist die gemessene
Rechenzeit je 40-ms-Paket (`time.perf_counter`), nicht die Zeit bis zur Entscheidung; die steht getrennt als
Filterlaufzeit und halbe Fensterlänge im Ergebnis.

**A-28 Idle-Erkennung als zweiter Decoder mit Gate (Schritt 4).** Ein CSP + LDA unterscheidet Ruhe (Fenster, die vor
dem Cue bzw. nach dem Imagery-Teil enden) von Steuerung (Imagery-Fenster). Kommandos gibt es nur, wenn die geglättete
P(control) 3 Updates in Folge über der Schwelle liegt. Glättung (EMA, 0,5 s) und Standardschwelle 0,8 wurden auf den
quick-Probanden 1–3 gewählt, die auch im full-Lauf stecken; das schönt die full-Zahlen leicht. Deshalb wird die
ganze Betriebskurve über alle Schwellen berichtet, nicht nur der gewählte Punkt. Fehlaktivierungen zählen
Öffnungen des Gates in den Ruhespannen (1,5 s vor bis zum Cue und 5–6 s danach). Die Kreuzvalidierung des Detektors
wird als Balanced Accuracy berichtet: Auf ein Ruhefenster kommen etwa drei Steuerfenster, einfache Accuracy hätte
„immer Steuerung“ mit rund 0,76 belohnt (zuerst so berichtet, dann korrigiert; Proband 1: 0,79 → 0,62).

**A-29 Demo als gekennzeichnete Wiedergabe (Schritt 5).** Die Demo bewegt einen Ball mit den gegateten Decodern auf
einer aufgezeichneten Sitzung. Die Versuchsperson hat dieses Feedback nie gesehen; Video, README und Zusammenfassung
sagen das ausdrücklich. Das MP4 läuft mit 500 kbit/s (3,8 MB für 60 s, Grenze 5 MB je Datei); weil GitHub MP4s aus
dem Repository nicht im README abspielt, schneidet ffmpeg zusätzlich eine 15-s-GIF-Vorschau (1,1 MB).

**A-30 Varianten auf denselben Folds (Schritt 14).** `variants` ändert je Variante genau eine Sache und lässt
Probanden, Trials und äußere Folds von `run` stehen. CSP + LDA in der Variante `default` muss den Hauptlauf je
Proband reproduzieren; `summary.json` hält die größte Abweichung fest (`reproduces_main_run`). Jede Variante wird
gepaart gegen `default` getestet und jedes Riemann-Modell gegen CSP + LDA (zweiseitiger Wilcoxon über Probanden),
Holm-korrigiert innerhalb der beiden Familien. Die Regeln in A-31 bis A-34 standen fest, bevor eine Accuracy der
Varianten berechnet wurde; die Vorab-Sichtung betraf nur Amplituden und Netzspektren.

**A-31 Kein Notch im Hauptlauf, Notch als Prüfvariante.** Netzfrequenz 60 Hz für A (Aufnahme in New York), 50 Hz für
B (Graz, Verstärker-Notch war schon an). Die Netzspitze steht je Proband bis gut 30 dB über ihren Nachbarn, aber der
FIR-Bandpass 8–30 Hz dämpft 60 Hz bei 160 Hz Abtastrate um rund 98 dB und 50 Hz bei 250 Hz um rund 69 dB. Ein Notch
(FIR, nullphasig, Netzfrequenz und Harmonische unter Nyquist) vor dem Bandpass ist deshalb nur eine Prüfvariante;
`summary.json` nennt die Dämpfung je Band.

**A-32 Augenartefakte vor dem Epoching: ICA und EOG-Regression.** ICA (FastICA, 15 Komponenten, Seed 42) wird auf
einer 1–40-Hz-Kopie der referenzierten Aufnahme gefittet und auf die ungefilterte angewendet; entfernt werden
Komponenten, deren Zeitverlauf mit den Augenkanälen über z = 3 korreliert (`find_bads_eog`). A hat keine
EOG-Elektroden, dort stehen Fp1/Fp2 stellvertretend. B wird auf dem Trainingstag gefittet, A auf der ganzen Aufnahme:
ohne Labels, aber unbeschriftete Testtrials formen die Entmischung mit (im Code und im Guide benannt). Jede entfernte
Komponente senkt den Rang um eins, CSP bekommt den Rang C − 1 − k. Die EOG-Regression (`mne.preprocessing.
EOGRegression`, gefittet auf dem Trainingstag) gibt es nur für B: Auf Fp1/Fp2 zu regredieren würde frontales
Hirnsignal mit entfernen.

**A-33 Trial-Ausschluss adaptiv und nur im Training.** Eine feste µV-Schwelle passt nicht: Nach dem Bandpass liegen in
A 54 % der Trials über 100 µV Spitze-Spitze, in B kein einziger über 75 µV. Regel: Ein Trainingstrial fällt weg, wenn
der Logarithmus seines größten Spitze-Spitze-Werts mehr als 3 robuste Standardabweichungen (1,4826 · MAD) über dem
Median des Trainingsfolds liegt. Testtrials fallen nie weg; ein BCI im Betrieb kann keinen Versuch überspringen, und
alle Varianten werden auf denselben Testtrials bewertet.

**A-34 Riemann-Modelle ohne Tuning.** Kovarianz mit OAS-Shrinkage (nach der Durchschnittsreferenz hat die
Stichprobenkovarianz nur Rang C − 1, der Matrix-Logarithmus bräuchte vollen Rang), Daten in µV und float64. MDM mit
affin-invarianter Metrik; TS + LR: Tangentialraum am Riemann-Mittel des Trainingsfolds, logistische Regression mit
C = 1. Keine Suche über Hyperparameter, damit der Vergleich mit dem ebenfalls ungetunten CSP + LDA fair bleibt.

**A-35 Stabilität je Proband (Schritt 15), Regeln vor dem ersten Lauf festgelegt.** Geprüft wird genau das Modell, aus
dem die Zahl „26 von 106“ stammt: CSP + LDA, p < 0,05 im Permutationstest je Proband.

1. *Neue Folds:* 20 neue Seeds (43–62) für `StratifiedKFold`. Berichtet wird je Seed, wie viele der 26 übrig bleiben
   und wie viele neue dazukommen, und je Proband, bei wie vielen der 20 Seeds er über Zufall liegt (immer, manchmal,
   nie). Seed 42 zählt nicht mit, weil die 26 mit ihm ausgewählt wurden. Alle Seeds teilen sich eine Nullverteilung
   aus 1000 Ziehungen; jede Ziehung mischt die Labels und zieht neue stratifizierte Folds. Tragen die Labels keine
   Information, ist jeder Seed mit den echten Labels nur eine weitere solche Ziehung, der p-Wert gilt also für jeden
   Seed. (Zuerst waren eigene Permutationen je Seed vorgesehen; vor dem ersten Lauf geändert, weil das auf dem
   Laptop rund zehn Stunden gerechnet hätte.)
2. *Neue Permutationen:* Accuracy des Hauptlaufs gegen fünf getrennte Blöcke zu 200 Ziehungen.
3. *Andere Daten statt anderer Folds:* Neue Folds mischen dieselben Trials und sagen nichts über neue Aufnahmen.
   Deshalb in A Leave-one-run-out (Permutation innerhalb der Runs, Korrelation der Accuracy zwischen den Runs) und in B
   die Tage getauscht sowie jeder Tag für sich kreuzvalidiert (auch hier 20 Seeds).

Bei B gibt es keinen Fold-Seed (Training Tag 1, Test Tag 2); dort greifen nur 2 und 3. Gerechnet wird mit einem
gebündelten CSP + LDA auf den Kovarianzen der Trials. Er ist mathematisch identisch mit der MNE-/scikit-learn-Pipeline;
Accuracy und p-Wert je Proband müssen den Hauptlauf reproduzieren (`reproduces_main_run`).

**A-36 Gleichstände im Permutationstest (Befund aus Schritt 15).** Der wiederholte Hauptlauf trifft die Accuracy aller
106 Probanden, aber 47 p-Werte weichen ab (höchstens 0,114). Ursache: `permutation_test_score` vergleicht mit `>=`, und
gleiche Accuracies unterscheiden sich durch Rundung in der letzten Stelle, wenn die Foldwerte in anderer Reihenfolge
summiert werden. Solche Gleichstände gehen verloren, der p-Wert wird etwas zu klein. Nachgerechnet an den 16 Probanden
mit der größten Abweichung: ohne Toleranz stimmen alle p-Werte exakt. `stability.py` zählt Gleichstände mit einer
Toleranz von 1e-9 mit. Die 26 Probanden mit p < 0,05 bleiben dieselben; der Hauptlauf bleibt vorerst unverändert.

**A-16 Optionale Notebooks.** `02_eegnet.ipynb` und `03_bci_iv_2a.ipynb` sind laut FR-15 optional und entfallen;
beides läuft über dieselbe CLI (`--dataset bnci2014_001`) und steht im README.
