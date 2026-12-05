# Experiment: King-Buckets, Sample-Effizienz und 3check mit GVN

Vergleich der alten Pipeline (variant-nnue-tools `tools` + variant-nnue-pytorch `master`,
Feature-Set HalfKAv2^) mit der neuen Pipeline (`.fsf`-Generator + GVN-Trainer,
Branch `claude/vigilant-maxwell-q7t825` in allen drei Repositories).

## Kurzfassung

* **Schach:** `GVN^` mit `king_buckets=0` ist bei 500k und bei 3M Positionen klar am stärksten
  (+72 bzw. +86 Elo gegen `king_buckets=1`, +82 bzw. +75 Elo gegen das alte HalfKAv2^,
  jeweils etwa ±40–45 Elo, 95 %). `king_buckets=1` liegt bei 3M gleichauf mit HalfKAv2^.
  Im untersuchten Bereich (bis 3M Positionen) zahlen sich King-Buckets **nicht** aus.
* **Crazyhouse:** keine signifikanten Unterschiede zwischen den drei Netzen
  (alle Paarungen innerhalb der Fehlerbalken von ±48 Elo; einzig kb1 vs. alt bei 3M mit
  +47 ±48 Elo, LOS 97.5 %, knapp nicht signifikant). Die Netze sind nach 15 Epochen noch nicht
  auskonvergiert.
* **Default `king_buckets=0` ist plausibel** für diese Datenmengen: gleich stark oder stärker,
  ~50x kleiner (0.96 MB statt 48–59 MB), schneller zu trainieren.
* **3check:** GVN^ (mit Check-Block, unkorrigierte Scores) schlägt das alte Netz
  (HalfKAv2^, Check-Bonus vom Generator abgezogen) mit **+100 ±28.5 Elo** (600 Partien).
* **Bug gefunden und behoben:** `Eval::evaluate` addierte den 3check-Bonus auch für GVN-Netze,
  die die verbleibenden Schachs selbst sehen (doppelter Bonus). Fix in Fairy-Stockfish
  (`ae678555` auf `claude/vigilant-maxwell-q7t825`). Wirkung im Spiel: +31 ±39 Elo
  (300 Partien, LOS 94.6 %).

## Setup

### Code-Stände

| Komponente | Branch / Commit |
|---|---|
| Fairy-Stockfish (Engine, Trainer-Lib) | `claude/vigilant-maxwell-q7t825` `1670389` + Check-Bonus-Fix |
| variant-nnue-tools neu (`.fsf`) | `claude/vigilant-maxwell-q7t825` `42a1978` |
| variant-nnue-tools alt | `tools` `f638781` (unverändert) |
| variant-nnue-pytorch neu (GVN) | `claude/vigilant-maxwell-q7t825` `1edb6f2` |
| variant-nnue-pytorch alt | `master` `bd58091`, `variant.h`/`variant.py` per `trainer_config` erzeugt |

Engine: `make ARCH=x86-64-avx2 largeboards=yes`. Alle Läufe auf einer 4-Kern-CPU (keine GPU).

### Trainingsdaten

Generator-Parameter (beide Generatoren identisch), Threads 4, `Use NNUE false`:

```
depth 6 random_multi_pv 4 random_multi_pv_diff 100 random_move_count 8
random_move_max_ply 20 write_min_ply 5 eval_limit 10000
```

| Datensatz | Generator | Positionen | Seed |
|---|---|---|---|
| chess / crazyhouse train | neu (`.fsf`) | 3M (500k = die ersten 500k davon) | 101 |
| chess / crazyhouse val | neu (`.fsf`) | 100k | 102 |
| 3check-old train / val | alt (`.bin`, Bonus abgezogen) | 2M / 100k | 201 / 202 |
| 3check-new train / val | neu (`.fsf`, unkorrigiert) | 2M / 100k | 201 / 202 |

Für Schach und Crazyhouse bekommen alle drei Netze **dieselben Positionen**: Die `.fsf`-Daten
wurden für den alten Trainer über Plain-Text mit `convert_bin` des alten Tools in `.bin`
umgewandelt (0 Positionen verworfen). Das `.bin`-Format (PackedSfenValue) verliert die
3check-Zähler und die Crazyhouse-`~`-Marker für promovierte Figuren; Letzteres sieht das alte
Crazyhouse-Netz mit HalfKAv2^ ohnehin nicht.

### Training

Identisch für alt und neu (gleiche Architektur L1=512, L2=16, L3=32, Ranger, StepLR 0.987):

```
--batch-size 8192 --epoch-size 2000000 --validation-size 100000 --max_epochs 15
--lambda 1.0 --random-fen-skipping 3 --no-smart-fen-skipping --seed 42
--accelerator cpu --threads 4 --num-workers 1
```

Feature-Sets: alt `HalfKAv2^`; neu `GVN^:king_buckets=0` bzw. `GVN^:king_buckets=1`;
3check `GVN^` (Auto-Optionen `symmetry=mirrored,king_buckets=0,bucket=material,flip=1`
plus Check-Block). `--no-smart-fen-skipping`, weil der Filter im alten Loader wirkungslos ist,
im neuen aber nicht; so werden beide gleich behandelt.

### Auswertung

* Validierungsverlust pro Epoche. Wegen eines Rauschens von etwa ±0.3e-3 (Schach) bzw.
  ±1–2e-3 (Crazyhouse) werden der Mittelwert der letzten 5 Epochen und das Minimum angegeben.
* Matches mit variantfishtest: 2 s + 20 ms, 1 Thread, Hash 16, 4 Partien parallel, Bücher aus
  den Validierungsdaten (Ply 8–14, |Score| ≤ 60 cp; chess 2000, crazyhouse 1725,
  3check 1239 Positionen; das 3check-Buch stammt aus den neuen Daten mit Check-Zählern).
  Round Robin mit 600 Partien (≈200 je Paarung), 3check 600 Partien.
* NPS: `bench <variant> 16 1 200000 <40 Buchpositionen> nodes`, Median aus 3 Läufen, CPU
  ansonsten leer.
* Konsistenz: `cross_check_eval.py` (neuer Trainer) mit 500 Positionen aus den Val-Daten.

## Ergebnisse

### Validierungsverlust (×1e-3)

| Netz | Mittel letzte 5 | Minimum (Epoche) | Trainingszeit |
|---|---|---|---|
| chess-500k-old | 10.13 | 9.63 (5) | 1504 s |
| chess-500k-kb0 | **9.44** | **8.80** (5) | 1196 s |
| chess-500k-kb1 | 9.99 | 9.55 (5) | 2065 s |
| chess-3m-old | 7.23 | 7.06 (5) | 1490 s |
| chess-3m-kb0 | **6.64** | **6.59** (14) | 1000 s |
| chess-3m-kb1 | 7.28 | 7.20 (11) | 1868 s |
| crazyhouse-500k-old | 40.17 | 39.48 (14) | 1668 s |
| crazyhouse-500k-kb0 | 40.88 | 40.15 (14) | 1466 s |
| crazyhouse-500k-kb1 | **39.95** | **38.33** (11) | 3073 s |
| crazyhouse-3m-old | **31.85** | 31.14 (14) | 1583 s |
| crazyhouse-3m-kb0 | 34.29 | 31.95 (14) | 1400 s |
| crazyhouse-3m-kb1 | 32.03 | **31.08** (13) | 3002 s |
| 3check-old | 22.76 | 22.17 (3) | 1389 s |
| 3check-gvn | 16.73 | 16.18 (11) | 1013 s |

(Epochen ab 0 gezählt.)

* Schach 500k: Alle drei Netze überanpassen ab Epoche ~5. kb0 überanpasst am wenigsten.
* Schach 3M: HalfKAv2^ und kb1 sättigen ab Epoche ~5–10, kb0 verbessert sich bis zum Ende.
* Crazyhouse: Alle Netze verbessern sich bei beiden Größen noch bis Epoche 15; die
  Unterschiede liegen innerhalb des Rauschens.
* 3check: Die Losses von alt und GVN sind **nicht vergleichbar** (unterschiedliche
  Zielwerte und Val-Daten). 3check-old überanpasst ab Epoche 3.

### Matches (Elo, 95 %-Fehlerbalken)

Round Robin, Gesamt-Rating:

| Turnier | old | kb0 | kb1 | Remisquote |
|---|---|---|---|---|
| chess 500k | −63 ±30 | **+77 ±32** | −13 ±30 | 21 % |
| chess 3M | −40 ±27 | **+80 ±29** | −39 ±28 | 34 % |
| crazyhouse 500k | −5 ±34 | +4 ±34 | +1 ±34 | 2 % |
| crazyhouse 3M | −21 ±34 | +7 ±34 | +14 ±34 | 2 % |

Paarungen (Elo aus Sicht des Erstgenannten, ≈200 Partien):

| Turnier | old vs kb0 | old vs kb1 | kb0 vs kb1 |
|---|---|---|---|
| chess 500k | −82 ±45 | −45 ±41 | **+72 ±45** |
| chess 3M | −75 ±40 | −5 ±37 | **+86 ±42** |
| crazyhouse 500k | −9 ±48 | −2 ±48 | 0 ±48 |
| crazyhouse 3M | +5 ±48 | −47 ±48 | +19 ±48 |

3check:

| Match | Partien | W-L-D (Erstgenannter) | Elo |
|---|---|---|---|
| 3check-gvn vs 3check-old | 600 | 375-207-18 | **+100 ±28.5** |
| GVN auf gefixter vs. ungefixter Engine | 300 | 156-129-15 | +31 ±39 (LOS 94.6 %) |

### NPS (1 Thread, Median aus 3 Läufen)

| Netz | NPS | Netzgröße |
|---|---|---|
| chess-3m-old | 837k | 47.7 MB |
| chess-3m-kb0 | 837k | 0.96 MB |
| chess-3m-kb1 | 791k | 47.7 MB |
| crazyhouse-3m-old | 661k | 47.7 MB |
| crazyhouse-3m-kb0 | 693k | 0.96 MB |
| crazyhouse-3m-kb1 | 738k | 58.7 MB |
| 3check-old | 797k | 47.7 MB |
| 3check-gvn | 759k | 0.96 MB |

Die Streuung zwischen Läufen beträgt bis zu ±10 % (der Bench-Suchbaum hängt vom Netz ab);
die NPS-Unterschiede sind damit **nicht signifikant**.

### Konsistenz (cross_check_eval.py, 500 Positionen)

| Netz | Ø abs. Diff. | max. abs. Diff. | Korrelation |
|---|---|---|---|
| chess-500k-kb0 | 2.10 | 6.51 | 0.99997 |
| chess-500k-kb1 | 1.55 | 6.85 | 0.99999 |
| chess-3m-kb0 | 1.58 | 8.20 | 0.99998 |
| chess-3m-kb1 | 1.46 | 6.88 | 0.99999 |
| crazyhouse-500k-kb0 | 4.66 | 14.26 | 0.99999 |
| crazyhouse-500k-kb1 | 2.94 | 15.05 | 1.00000 |
| crazyhouse-3m-kb0 | 2.88 | 12.12 | 1.00000 |
| crazyhouse-3m-kb1 | 3.20 | 16.37 | 1.00000 |
| 3check-gvn | 2.25 | 7.57 | 0.99999 |

Die alten Netze konnten nicht geprüft werden: `cross_check_eval.py` auf `master` bricht mit
`NameError: make_fen_batch_provider` ab (vorbestehender Fehler im alten Trainer).

## Bug: doppelter 3check-Bonus mit GVN-Netzen

`Eval::evaluate` addiert bei Check-Counting-Varianten `6*(915+npm)/(5*checks_remaining(us)) - …`.
Das ist für alte Netze richtig, weil der alte Generator diesen Bonus vom Trainingsscore abzieht
und das Netz die Check-Zähler nicht sieht. GVN-Netze mit Check-Block lernen den Bonus dagegen aus
unkorrigierten Scores; die Engine addierte ihn ein zweites Mal.

Nachweis (Stellung mit 1 verbleibendem Schach für Weiß, `eval`):

| Engine | 3check-gvn | 3check-old |
|---|---|---|
| ungefixt | +15.60 | +4.76 |
| gefixt | +11.09 | +4.76 |

Fix: `Network::encodes_checks()` (für GVN `layout.has(GVN_CHECKS)`, für die alten
Architekturen `false`); der Bonus wird nur addiert, wenn das Netz die Checks nicht kodiert.
Alte Netze bitidentisch. Im Spiel: +31 ±39 Elo.

## Schlussfolgerungen

1. **King-Buckets zahlen sich bis 3M Positionen nicht aus.** In Schach ist kb0 bei beiden
   Datengrößen ~70–85 Elo stärker als kb1 und als HalfKAv2^; kb1 hat bei 3M lediglich zu
   HalfKAv2^ aufgeschlossen. Ein Break-even liegt, wenn überhaupt, deutlich oberhalb von
   3M Positionen.
2. In Crazyhouse gibt es bei 500k und 3M keinen messbaren Unterschied.
3. **Der Default `king_buckets=0` ist plausibel**: nie signifikant schwächer, in Schach klar
   stärker, 50x kleinere Netzdatei, ~40 % kürzere Trainingszeit, gleiche NPS.
4. **3check:** Die neue Pipeline ist mit +100 ±28.5 Elo deutlich stärker. Der Effekt ist eine
   Kombination aus Check-Block, unkorrigierten Scores, kleinerem Netz und neuem Generator; die
   Anteile wurden nicht getrennt.

## Empfehlungen

* `king_buckets=0` als Default beibehalten; `king_buckets=1` nur für große Datenmengen
  (≫ 3M Positionen). Ein Folgeexperiment mit 30M+ Positionen auf GPU würde den Break-even klären.
* Für Crazyhouse mehr Epochen bzw. Daten verwenden.
* Den Check-Bonus-Fix (`encodes_checks`) zusammen mit GVN ausliefern.

## Einschränkungen

* Nur ein Seed (42) pro Netz. Beide Data-Loader verwenden für `random-fen-skipping` ein
  ungeseedetes `std::random_device`; `--seed` seedet nur torch.
* CPU-Training mit kleinen Datenmengen; die absolute Spielstärke liegt weit unter
  Produktionsnetzen.
* Fehlerbalken der Paarungen ±40–48 Elo; Unterschiede unter ~50 Elo sind nicht aufgelöst.
* Der Lauf crazyhouse-3m-kb1 brach zunächst wegen eines vollen Datenträgers ab (Lightning
  speichert jede Epoche einen Checkpoint, ~4 GB pro Lauf) und wurde identisch neu gestartet.
