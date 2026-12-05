# Experiment: GVN vs. HalfKAv2 auf Game of the Amazons (und Ataxx als Nebenprüfung)

Stand: 2026-12-04. Engine/Trainer-Stand: Fairy-Stockfish `claude/vigilant-maxwell-q7t825`
(1670389), variant-nnue-pytorch `claude/vigilant-maxwell-q7t825` (1edb6f2),
variant-nnue-tools `claude/vigilant-maxwell-q7t825` (42a1978). Alter Pfad: variant-nnue-pytorch
`master` + variant-nnue-tools `tools`.

## Kurzfassung

* **Wall-Block ist der entscheidende Gewinn.** Auf identischen Daten/Budget: GVN^ (auto, fill)
  vs. alte HalfKAv2^-Netze: Val-Loss 0.1396 vs. 0.1613, Match +402 ± 137 Elo (91–9).
  Die Ablation ohne Wall-Block fällt fast auf das Niveau des alten Netzes zurück
  (Val-Loss 0.1586, −305 ± 102 Elo gegen GVN auto). Der Vorteil von GVN gegenüber dem alten Pfad
  in Amazons kommt also im Wesentlichen aus den Wall-Features.
* **bucket=fill vs. material/none: kleiner, nicht robust signifikanter Vorteil für fill.**
  Val-Loss 0.1396/0.1391 (2 Seeds) vs. 0.1423/0.1424; im Round-Robin 150 ± 33 vs. 92 ± 32 (none)
  und 59 ± 31 (material). Direkt: fill–none 53:53 (0 ± 67), fill–material 66:34 (+115 ± 73).
  material und none sind in Amazons strukturell identisch (Materialbucket ist konstant 7),
  ihre Elo-Differenz (33) ist also reines Trainingsrauschen – in derselben Größenordnung wie der
  Abstand fill–none. Fazit: fill schadet nicht, ist im Loss konsistent etwas besser, Elo-Vorteil
  unbewiesen.
* **Korrektheit:** `check_incremental` fehlerfrei für alle getesteten Optionen (Amazons, Ataxx,
  Flipello). `cross_check_eval.py` für alle GVN-Netze: Korrelation ≥ 0.9999, mittlere Abweichung
  0.8–4.5 interne Einheiten.
* **NPS:** GVN ist nicht langsamer als der alte Pfad (Amazons 456k vs. 352k, Ataxx 500–517k vs.
  449–468k, klassisch 300k bzw. 260–272k; Baumformen unterscheiden sich, siehe Vorbehalt).
* **Neuer Befund (Ataxx):** Die Material-Initialisierung der PSQT (`fsf_initial_psqt`, Stückwert
  503 je Stein) ist bei Varianten mit stark schwankender Steinzahl schädlich: Val-Loss nach
  4 Epochen 0.2375 vs. 0.1327 mit Null-Initialisierung (alter Pfad: 0.1320). Empfehlung unten.
* **Generator-Befunde:** (1) Remis-Adjudikation per Score erzeugt in remisfreien Varianten falsche
  Remis (~7 % der Partien in Amazons); (2) die klassische Eval liefert in Amazons fast nur 0
  (Median |score| = 0) → Ergebnissignal statt Score-Signal trainieren.

## Setup

* Rechner: 4 Kerne, nur CPU. Engine `ARCH=x86-64-bmi2 largeboards=yes`, Trainer-Lib
  `x86-64-avx2 largeboards=yes`.
* Netzgröße in beiden Trainern gleich: L1 = 512, L2 = 16, L3 = 32, 8 Layer-Stacks.
* Features Amazons:
  * alt: `HalfKAv2^` – 200 reale Features (2 × 100 Felder × 1 Stücktyp), keine Walls
    (das `.bin`-Format verliert die Walls ohnehin).
  * GVN^ auto: `GVN^:symmetry=mirrored,king_buckets=0,bucket=fill,flip=1` – Pieces 200 +
    Walls 100 = 300 reale Features.
  * GVN^ `bucket=material`, GVN^ `bucket=none`: sonst identisch.
  * GVN^ ohne Walls (Ablation, siehe Hack unten): 200 Features, bucket=fill.

### Daten (Generator)

Generator-Tests (4 Threads, klassische Eval): depth 1 ~1000 pos/s, depth 3 ~280 pos/s,
depth 4 ~150–275 pos/s, depth 5 ~95 pos/s. Die Zuggenerierung ist teuer (2176 legale Züge in der
Startstellung), daher klassische NPS nur 15–50k in der Eröffnung.

Gewählt:

```
generate_training_data depth 4 count 500000 random_move_count 6 random_move_max_ply 16
  write_min_ply 4 adjudicate_draws_by_score 0 adjudicate_draws_by_insufficient_material 0
  eval_limit 10000 seed <s>
```
(Threads 4, Hash 256, `Use NNUE=false`.)

| Datei | Records | Partien | Ø Partielänge | Ergebnisse (Partien) | Ø Walls | Median \|score\| |
|---|---|---|---|---|---|---|
| train.fsf | 500 000 | ~7 681 | 68 Plies | Weiß 3 463 / Schwarz 4 218 / Remis 0 | 36.9 | 0 |
| val.fsf (anderer Seed) | 40 000 | ~611 | 68 Plies | Weiß 255 / Schwarz 356 / Remis 0 | 36.9 | 0 |

Für den alten Pfad wurde dieselbe Datenmenge per `fsf → plain → convert_bin` (Tools-Branch
`tools`) in `.bin` konvertiert (0 Positionen gefiltert).

**Befund 1 – falsche Remis durch Score-Adjudikation.** Mit den Default-Optionen (Remis nach
8 aufeinanderfolgenden Plies mit Score 0 ab Ply 80) endeten ~7 % der Partien als Remis – in
Amazons unmöglich. Ursache ist Befund 2. Abgeschaltet mit `adjudicate_draws_by_score 0
adjudicate_draws_by_insufficient_material 0`, Daten neu erzeugt.
*Empfehlung:* Im Generator die Score-Remis-Adjudikation automatisch deaktivieren, wenn die
Variante kein Remis kennt (z. B. `stalemateValue`/`extinctionValue` ≠ Remis, kein
Zugwiederholungs-/50-Züge-Remis), oder zumindest eine Warnung ausgeben und es in der Doku der
Option vermerken.

**Befund 2 – flache klassische Eval in Amazons.** Der Term „Winnable“ (complexity ≈ −110 ohne
Bauern) zieht |eval| ≲ 60 auf 0. Ergebnis: Median |score| = 0, Mittel 8.7. Das Score-Signal ist
also fast wertlos, das Lernsignal steckt in den Partieergebnissen. Deshalb `--lambda 0.3`
(70 % Ergebnis) für alle Läufe.
*Empfehlung:* Für Amazons (und ähnliche bauernlose Spiele ohne Remis) den Winnable-Term in der
klassischen Eval nicht anwenden bzw. variantenabhängig skalieren; bis dahin in der Trainings-Doku
für solche Varianten kleines λ (≈ 0.3 oder weniger) empfehlen, alternativ Daten mit NNUE-Eval
eines ersten Netzes regenerieren.

### Training

Gleiche Parameter für alle Läufe:

```
--lambda 0.3 --batch-size 4096 --epoch-size 1000000 --validation-size 40000
--max_epochs 16 --threads 2 --num-workers 1 --accelerator cpu --seed <s>
```

Dauer: GVN ~66 s/Epoche, alt ~42 s/Epoche (je zwei Läufe parallel).

Mit nur ~7.7k Partien (und allen Positionen einer Partie mit demselben Ergebnis) **überfitten alle
Netze stark**: das beste Val-Loss liegt bei Epoche 0–1. Für Matches wurde daher Early Stopping per
Val-Loss gewählt (alt: Epoche 0, GVN: Epoche 1).

Val-Loss wurde deterministisch mit einem eigenen Skript über alle 40k Val-Positionen berechnet
(gleiche Formel wie im Trainer: q = σ(out·600/361), p = σ(score/410),
loss = λ(p−q)² + (1−λ)(q−t)², λ = 0.3). Referenz: konstante Vorhersage 0.5 → loss_result = 0.25.

## Ergebnisse Amazons

### Validierungsloss

| Lauf | bestes Loss (Epoche) | loss_result dort | Epoche 3 | Epoche 15 |
|---|---|---|---|---|
| alt HalfKAv2^ | 0.16127 (0) | 0.2253 | 0.1714 | 0.2113 |
| GVN^ auto (fill), Seed 1 | 0.13955 (1) | 0.1821 | 0.1539 | 0.1878 |
| GVN^ auto (fill), Seed 7 | 0.13912 (1) | 0.1809 | 0.1529 | 0.1872 |
| GVN^ bucket=material | 0.14231 (1) | 0.1854 | 0.1556 | 0.1789 |
| GVN^ bucket=none | 0.14239 (1) | 0.1855 | 0.1568 | 0.1854 |
| GVN^ ohne Walls (Hack) | 0.15859 (1) | 0.2199 | 0.1652 | 0.2059 |

Seed-Rauschen (fill, 2 Seeds) ≈ 0.0004; fill vs. material/none ≈ 0.0028; Walls vs. keine Walls
≈ 0.019; GVN ohne Walls vs. alt ≈ 0.003.

### Matches (Round-Robin)

variantfishtest, 6 Engines (alle derselbe Engine-Build, nur Netz/Option verschieden),
1500 Partien, 5 s + 0.05 s, 4 parallele Partien, Buch: 366 eindeutige Stellungen nach 4 Plies.
Remisquote 0 %, Zeitverluste: 1 (klassisch). Schwarz gewinnt 56 % (842:658).

Ratingliste (Elo relativ, Fehler laut variantfishtest):

| # | Engine | Elo | Fehler | Partien | Score |
|---|---|---|---|---|---|
| 1 | GVN^ auto (fill) | 150 | ± 33 | 506 | 70.4 % |
| 2 | GVN^ none | 92 | ± 32 | 502 | 62.9 % |
| 3 | GVN^ material | 59 | ± 31 | 496 | 58.5 % |
| 4 | klassisch (`Use NNUE=false`) | 57 | ± 31 | 494 | 58.1 % |
| 5 | GVN^ ohne Walls | −150 | ± 33 | 498 | 29.7 % |
| 6 | alt HalfKAv2^ | −236 | ± 38 | 504 | 20.4 % |

Paarungen (aus Sicht der ersten Engine):

| Paarung | W–L | Elo |
|---|---|---|
| alt – GVN auto | 9–91 | −402 ± 137 |
| alt – GVN material | 16–84 | −288 ± 99 |
| alt – GVN none | 18–82 | −263 ± 93 |
| alt – GVN ohne Walls | 34–68 | −120 ± 73 |
| alt – klassisch | 26–76 | −186 ± 80 |
| GVN auto – GVN material | 66–34 | +115 ± 73 |
| GVN auto – GVN none | 53–53 | 0 ± 67 |
| GVN auto – GVN ohne Walls | 87–15 | +305 ± 102 |
| GVN auto – klassisch | 59–39 | +72 ± 71 |
| GVN material – GVN none | 45–55 | −35 ± 69 |
| GVN material – GVN ohne Walls | 75–23 | +205 ± 84 |
| GVN material – klassisch | 52–46 | +21 ± 70 |
| GVN none – GVN ohne Walls | 80–18 | +259 ± 93 |
| GVN none – klassisch | 46–52 | −21 ± 70 |
| GVN ohne Walls – klassisch | 24–74 | −196 ± 83 |

Interpretation:

* Signifikant: alle GVN-Netze mit Walls ≫ GVN ohne Walls ≈ > alt; alt und GVN ohne Walls sind
  schwächer als die klassische Eval, die GVN-Netze mit Walls sind mindestens gleich stark
  (auto +72 ± 71 gegen klassisch, knapp).
* Nicht signifikant: die Reihenfolge fill > none > material. material und none sind
  architektonisch identisch (ein konstanter Bucket); ihr Abstand ist daher ein Maß für das
  Trainingsrauschen bei je einem Seed pro Konfiguration. Für eine Aussage zu fill bräuchte es
  mehrere Seeds und mehr Partien.
* Die absolute Spielstärke aller Netze ist durch die Datenmenge (7.7k Partien) begrenzt.

### cross_check_eval (1000 Val-Positionen)

| Netz | Korrelation | Ø \|Abw.\| | max \|Abw.\| |
|---|---|---|---|
| amazons-gvn-auto | 0.99998 | 1.91 | 6.38 |
| amazons-gvn-auto-s2 | 0.99999 | 1.82 | 5.83 |
| amazons-gvn-material | 0.99991 | 4.47 | 10.45 |
| amazons-gvn-none | 0.99991 | 3.64 | 9.67 |
| amazons-gvn-nowalls | 0.99997 | 1.37 | 4.42 |

Die Engine lädt das Netz ohne Wall-Block unverändert (Teilmenge der unterstützten Blöcke).

### check_incremental

`gvn.FeatureSet(name, 'amazons').check_incremental(30, 200)`: 0 Fehler für `GVN^`,
`bucket=material`, `bucket=none`, `symmetry=split`, `symmetry=tagged`, `flip=2`; ohne Walls
(20 Partien) ebenfalls 0 Fehler.

### NPS (Amazons)

40 Val-Stellungen × 200k Knoten, 1 Thread, Hash 64, zwei Durchläufe:

| Engine | NPS |
|---|---|
| klassisch | 304k / 298k |
| alt HalfKAv2^ | 353k / 351k |
| GVN^ auto (Walls, fill) | 456k / 456k |
| GVN^ none | 421k |
| GVN^ ohne Walls | 373k |

Vorbehalt: Bei festen Knoten unterscheiden sich die Suchbäume je Netz (andere Zugordnung, andere
TT-Treffer, andere Zuggenerierungslast), das ist also keine reine Messung der Eval-Kosten. Klar
ist aber: der Wall-Block kostet in der Praxis keine messbare Geschwindigkeit, und GVN ist nicht
langsamer als das alte Netz.

## Nebenprüfung Ataxx / Flipello (Flip-Varianten)

### Korrektheit

`check_incremental(30, 200)` mit 0 Fehlern für ataxx und flipello, jeweils `GVN^` (auto:
mirrored, fill, flip=1), `bucket=material`, `bucket=none`, `flip=2`. Bei Flip-Varianten nimmt die
Engine immer den Refresh-Pfad (Cache-Diff via `PieceState`); `check_incremental` deckt diesen
Pfad ab.

### Training Ataxx

Daten: 500k Trainings- und 40k Val-Positionen, `depth 4`, sonst wie oben (Default-Adjudikation;
Ataxx kennt Remis). Generator: ~8k pos/s. Partien Ø 82 Plies; Ergebnisse ausgeglichen.
Das klassische Score-Vorzeichen stimmt nur bei 55 % der Positionen (|score| ≥ 100) mit dem
Partieergebnis überein, deshalb liegt loss_result bei allen Netzen über 0.25; λ = 0.7.
4 Epochen à 1M Samples.

Der alte Pfad funktioniert für Ataxx nicht out of the box: `trainer_config` schreibt
`PIECE_COUNT 4` (Stückzahl der Startstellung), der Loader bricht ab („Position with 10 pieces
exceeds PIECE_COUNT“). Für den Vergleich lokal auf 49 gesetzt (nur im alten Trainer, nicht
committet).

| Lauf | Val-Loss Ep. 0 | Ep. 1 | Ep. 3 | loss_eval Ep. 3 |
|---|---|---|---|---|
| alt HalfKAv2^ | 0.1393 | 0.1355 | 0.1320 | 0.0638 |
| GVN^ auto (PSQT-Init mit Stückwerten) | 0.2834 | 0.2670 | 0.2375 | 0.1740 |
| GVN^ auto, PSQT-Init = 0 | 0.1396 | 0.1356 | 0.1327 | 0.0650 |

**Befund 3 – PSQT-Initialisierung.** `fsf_initial_psqt` initialisiert die PSQT mit dem
Stückwert (Ataxx: 503 je Stein, ± je Perspektive). Das untrainierte Modell korreliert damit zwar
0.83 mit dem Score, aber |out| liegt im Mittel bei ~2500 (Steindifferenzen bis ~20, keine
Tempo-Komponente – die klassische Eval gibt dem Ziehenden ~+2200), d. h. der Sigmoid ist von Anfang
an gesättigt: Startloss 0.279 (loss_eval) vs. 0.179 bei Null-Init, und das Training erholt sich in
4 Epochen nur langsam. Mit Null-Init (Monkeypatch, nur Experiment) ist GVN gleichauf mit dem alten
Pfad, der für Ataxx `PIECE_VALUES = 0` schreibt. In Amazons spielt die Initialisierung keine Rolle
(konstante Steinzahl, die PSQT hebt sich auf).
*Empfehlung:* Für Varianten, in denen die Steinzahl nicht monoton sinkt (Flip-/Drop-Varianten wie
Ataxx, Flipello, Reversi-artige), die PSQT mit 0 initialisieren oder die Stückwerte deutlich
skalieren; allgemein eine Trainer-Option `--psqt-init {material,zero}`. Nicht im Code geändert,
weil die Ursache „schlechte Initialisierung“, kein Implementierungsfehler, ist und die richtige
Regel eine Designentscheidung ist.

cross_check_eval (1000 Positionen): ataxx-gvn-auto Korrelation 1.00000, Ø 0.77, max 3.81;
ataxx-gvn-zeropsqt 0.99999, Ø 1.38, max 6.54.

### NPS (Ataxx)

40 Val-Stellungen × 200k Knoten, 1 Thread:

| Engine | NPS |
|---|---|
| klassisch | 260k / 272k |
| alt HalfKAv2^ | 468k / 449k |
| GVN^ (Null-Init-Netz) | 500k / 517k |
| GVN^ (Material-Init-Netz) | 353k |

Trotz des immer genommenen Refresh-Pfads ist GVN in Ataxx nicht langsamer als das alte Netz. Der
Unterschied zwischen den beiden GVN-Netzen (gleiche Architektur) zeigt nochmals, wie stark die
Baumform die NPS-Zahl beeinflusst.

### Matches (Ataxx)

Round-Robin, 300 Partien, 5 s + 0.05 s, Buch: 3 536 eindeutige Stellungen nach 6 Plies aus den
Trainingsdaten. Keine Remis, keine Zeitverluste, Weiß/Schwarz 150:150.

| Paarung | W–L | Elo |
|---|---|---|
| alt HalfKAv2^ – GVN^ (Null-Init) | 30–70 | −147 ± 76 |
| alt HalfKAv2^ – klassisch | 95–7 | +453 ± 165 |
| GVN^ (Null-Init) – klassisch | 97–1 | (nicht schätzbar, ≫ +400) |

Ratingliste: GVN^ 293 ± 69, alt 84 ± 50, klassisch −552 ± 148.

Bei fast gleichem Val-Loss ist das GVN-Netz im Spiel signifikant stärker als das alte
(+147 ± 76). Eine Ursache wurde nicht isoliert (Kandidaten: Fill-Layer-Stacks, flip-Behandlung);
mit je einem Seed und einem Netz pro Seite ist das ein Hinweis, kein Beweis. Das GVN-Netz mit
Material-Init wurde wegen des klar schlechteren Loss nicht mitgespielt.

## Gefundene Bugs / Änderungen

* Keine Implementierungsfehler in GVN, Generator oder Trainer gefunden (check_incremental und
  cross_check durchweg sauber).
* **EXPERIMENT-HACK, kein Feature-Vorschlag:** Fairy-Stockfish Commit `4ee8bba` auf Branch
  `claude/gvn-amazons-experiment` – `FSF_GVN_NO_WALLS=1` entfernt in `make_feature_set`
  (`src/trainer/trainer_lib.cpp`) den Wall-Block aus dem Layout, nur für die Ablation. Die Engine
  braucht dafür keine Änderung. Nicht gepusht (Push aus dieser Session blockiert) und nicht zur
  Übernahme gedacht.
* Optionsdefaults/Design-Befunde siehe Befund 1–3 (Generator-Adjudikation, klassische Eval in
  Amazons, PSQT-Initialisierung).
* Alter Pfad: `trainer_config` setzt `PIECE_COUNT` auf die Stückzahl der Startstellung; für
  Varianten mit wachsender Steinzahl (Ataxx, Drop-Varianten ohne Taschen) bricht der Loader ab.
  Nur informativ, da der alte Pfad abgelöst wird.

## Empfehlungen zu den Architekturentscheidungen

1. **Wall-Block beibehalten und automatisch aktivieren** (wie jetzt). Für Amazons ist er der
   Hauptgrund für den Gewinn gegenüber dem alten Pfad (−0.019 Val-Loss, ~+300 Elo).
2. **bucket=fill als Auto-Wahl für Wall-/Fill-Varianten ist vertretbar**: konsistent leicht
   besseres Val-Loss (−0.003), kein messbarer Nachteil, Elo-Vorteil aber nicht nachgewiesen.
   bucket=material ist in Amazons gleichbedeutend mit none (konstant) und daher dort keine
   sinnvolle Wahl; die Auto-Wahl fill ist hier also klar besser als material.
3. **PSQT-Initialisierung für Flip-/wachsende-Steinzahl-Varianten auf 0** (oder Option), siehe
   Befund 3 – sonst ist GVN dort deutlich schlechter als der alte Pfad.
4. **Generator:** Score-Remis-Adjudikation in remisfreien Varianten automatisch aus; Doku-Hinweis.
5. **Datenmenge:** Für belastbare Aussagen zu fill/material/none mehr Partien (≫ 10k) und
   mehrere Seeds je Konfiguration; die aktuellen Netze überfitten nach 1–2 Epochen.

## Reproduktion

Skripte (lokal, nicht committet) unter `/home/user/exp/scripts/`: `gen.sh` (Datengenerierung),
`train_run.sh` (Training, gemeinsame Argumente), `valloss.py` (deterministisches Val-Loss),
`nps.py` (NPS), `datastats.py`, `fsf2plain.py` (fsf → plain für `convert_bin`),
`train_zeropsqt.py` (Null-PSQT-Monkeypatch). Netze: `amazons-old-halfkav2.nnue`,
`amazons-gvn-auto.nnue`, `amazons-gvn-auto-s2.nnue`, `amazons-gvn-material.nnue`,
`amazons-gvn-none.nnue`, `amazons-gvn-nowalls.nnue`, `ataxx-old-halfkav2.nnue`,
`ataxx-gvn-auto.nnue`, `ataxx-gvn-zeropsqt.nnue`.
