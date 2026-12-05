# Experiment: GVN-Symmetriewahl für Horde

Frage: Ist die automatische Wahl von GVN für Horde (`symmetry=split`, getrennte Gewichte pro
Perspektive, faktorisiert über einen gemeinsamen Faktor) plausibel, verglichen mit der alten
Architektur (HalfKAv2^, nimmt Farbsymmetrie an) und den anderen GVN-Symmetrie-Modi?

**Kurzantwort:** Ja, plausibel, aber nicht klar belegt. `split` (auto) hat bei beiden Seeds den
niedrigsten Validierungsverlust (etwa 1,7 % unter HalfKAv2^). In der Spielstärke unterscheiden
sich alle NNUE-Netze nicht signifikant. Signifikant ist nur der Abstand aller NNUE-Netze zur
klassischen Evaluation (+230 bis +300 Elo).

## Setup

| Komponente | Branch | Commit |
|---|---|---|
| Fairy-Stockfish (Engine, Trainer-Lib) | `claude/vigilant-maxwell-q7t825` | `1670389` |
| variant-nnue-tools (neuer Generator, `.fsf`) | `claude/vigilant-maxwell-q7t825` | `42a1978` |
| variant-nnue-pytorch (neuer Trainer) | `claude/vigilant-maxwell-q7t825` | `1edb6f2` |
| variant-nnue-tools (alter Generator, `.bin`) | `tools` | `f638781` |
| variant-nnue-pytorch (alter Trainer) | `master` | `bd58091` (+ `variant.py`/`variant.h` per `trainer_config horde`) |
| variantfishtest | `master` | `b5dc167` |

Alle Binaries mit `ARCH=x86-64-avx2 largeboards=yes`; alle Spiele und Benchmarks mit derselben
Engine-Binary. Hardware: 4 vCPUs, nur CPU.

### Daten

Beide Generatoren mit identischen Parametern und Seeds (`Threads 1`, `Hash 64`, `Use NNUE false`,
`PruneAtShallowDepth false`):

```
generate_training_data depth 5 count 500000 random_multi_pv 4 random_multi_pv_diff 100
  random_move_count 8 random_move_max_ply 20 write_min_ply 5 eval_limit 10000 seed <s>
```

* Training: Seeds 1–4 mit je 500k, zusammen 2M Positionen, als `.bin` (alt) und `.fsf` (neu).
  Validierung: Seed 99, 100k Positionen.
* Beide Generatoren erzeugen bei `Threads=1` und gleichem Seed exakt dieselben Positionen
  (0 Unterschiede bei FEN, Score, Ergebnis und Ply); sie unterscheiden sich nur im Format.
* Weiß ist in etwa 58 % der Positionen am Zug, Remisanteil etwa 4–5 %.

### Kandidaten

| # | Name | Trainer | `--features` | Features (real + virtuell) |
|---|---|---|---|---|
| 1 | old | alt | `HalfKAv2^` | 768 + 768 |
| 2 | split (auto) | neu | `GVN^` (automatisch `split`, `king_buckets=0`) | 1544 + 772 |
| 3 | tagged | neu | `GVN^:symmetry=tagged` | 773 + 0 |
| 4 | mirrored | neu | `GVN^:symmetry=mirrored` | 772 + 0 |
| 5 | splitnofact | neu | `GVN:symmetry=split` (ohne Faktorisierung) | 1544 + 0 |

`king_buckets=1` ist für Horde nicht möglich, weil Weiß keinen König hat; die Engine lehnt es
ab. Als Ersatz wurde `split` ohne Faktorisierung trainiert, um den gemeinsamen Faktor isoliert
zu prüfen.

### Training

```
train.py <train> <val> --features <F> --accelerator cpu --threads 2 --num-workers 1
  --batch-size 4096 --epoch-size 1000000 --validation-size 100000 --max_epochs 40
  --seed <42|43> --no-smart-fen-skipping --random-fen-skipping 3
```

* Architektur und Optimizer in beiden Trainern identisch (L1=512, L2=16, L3=32, Ranger,
  LR 1.5e-3, StepLR 0.987, 8 Layer-Stacks); die Verlustformel ist identisch.
* Smart-FEN-Skipping ist deaktiviert, weil es im alten Loader wirkungslos ist, im neuen aber
  Schach- und Schlagstellungen überspringt.
* Läufe: `big_*` (2M, Seed 42), `big2_*` (2M, Seed 43), `small_*` (500k, Seed 42).

### Auswertung des Verlusts

Eigenes deterministisches Skript über alle 100k Validierungspositionen ohne Skipping, mit der
Verlustfunktion des Trainers; `loss_eval` mit lambda=1, `loss_result` mit lambda=0. Wegen des
Rauschens ab Epoche ~15 wird der Mittelwert über die Epochen 21–40 berichtet.

## Ergebnisse

### Validierungsverlust (2M Daten, Mittel der Epochen 21–40, ×10⁻³)

| Kandidat | Seed 42 | Seed 43 | Mittel | Δ zu old | loss_result (S42/S43) |
|---|---|---|---|---|---|
| old (HalfKAv2^) | 5.118 | 5.126 | 5.122 | – | 0.1320 / 0.1326 |
| **split (auto)** | **5.025** | **5.041** | **5.033** | **−1.7 %** | 0.1325 / 0.1345 |
| tagged | 5.120 | 5.165 | 5.143 | +0.4 % | 0.1340 / 0.1342 |
| mirrored | 5.115 | 5.181 | 5.148 | +0.5 % | 0.1351 / 0.1339 |
| splitnofact | 5.084 | 5.137 | 5.111 | −0.2 % | 0.1336 / 0.1347 |

Standardabweichung zwischen Epochen: 0.09–0.25·10⁻³. `split` liegt bei beiden Seeds vorne,
etwa um das 1-σ-Epochenrauschen; die übrigen GVN-Varianten sind von old nicht unterscheidbar.

### Sample-Effizienz (500k Daten, Seed 42)

| Kandidat | Mittel Epochen 21–40 (×10⁻³) | Minimum (Epoche) |
|---|---|---|
| old | 7.202 | 6.585 (10) |
| split | 7.048 | 6.306 (16) |
| tagged | 7.059 | 6.329 (15) |
| mirrored | 7.207 | 6.681 (11) |
| splitnofact | 7.201 | 6.472 (13) |

Alle Läufe überanpassen ab Epoche ~10–16. `split` und `tagged` erreichen das niedrigste Minimum
(etwa 4 % unter old); Faktorisierung hilft bei wenig Daten (split besser als splitnofact).

### Spielstärke (Round Robin)

```
variantfishtest.py -v horde --scheduler roundrobin -T 2 -n 1200 -t 10000 -i 100
  -b horde_book.epd   (alle Engines: nodestime=100)
```

Buch: 1000 zufällige 8-Ply-Eröffnungen mit klassischer Eval (Tiefe 10) innerhalb ±120 cp.
Netze `big_*`, 2400 Partien (400 pro Engine), Remisrate 3,0 %.

| Rang | Engine | Elo | ± | Score |
|---|---|---|---|---|
| 1 | splitnofact | +74 | 35 | 60.5 % |
| 2 | tagged | +63 | 34 | 59.0 % |
| 3 | split (auto) | +27 | 34 | 53.9 % |
| 4 | mirrored | +25 | 33 | 53.6 % |
| 5 | old (HalfKAv2^) | +8 | 33 | 51.1 % |
| 6 | klassisch | −221 | 41 | 21.9 % |

Direkte Duelle gegen old (je 80 Partien, Elo aus Sicht von old):

| old vs. | W/L/D | Elo | LOS (old) |
|---|---|---|---|
| split | 35/41/4 | −26 ± 76 | 24.5 % |
| tagged | 28/48/4 | −89 ± 78 | 0.9 % |
| mirrored | 33/39/8 | −26 ± 73 | 23.9 % |
| splitnofact | 39/40/1 | −4 ± 77 | 45.5 % |
| klassisch | 59/17/4 | +203 ± 90 | 100 % |

Nur NNUE vs. klassisch ist klar signifikant. Unter den NNUE-Netzen überlappen alle
Fehlerbalken, und die Elo-Reihenfolge widerspricht der Loss-Reihenfolge. Belastbar ist: Alle
GVN-Varianten sind mindestens so stark wie HalfKAv2^.

### Konsistenz Engine ↔ Trainer (`cross_check_eval.py`, 1000 Positionen)

Alle 12 GVN-Netze (big, big2, small × split, tagged, mirrored, splitnofact): Korrelation
≥ 0.99999, mittlere absolute Abweichung 2.4–4.7 bei Evals um 1000, maximal 22.

### Geschwindigkeit (1 Thread, 3 Wiederholungen)

| Netz | NPS | relativ zu old |
|---|---|---|
| old (HalfKAv2^) | 862k | – |
| split | 836k | −3.1 % |
| tagged | 833k | −3.4 % |
| mirrored | 831k | −3.7 % |
| splitnofact | 839k | −2.7 % |
| klassisch | 563k | −35 % |

Streuung zwischen Wiederholungen etwa ±5 %; praktisch gleich schnell.

## Weitere Befunde

1. HalfKAv2^ enthält für Horde einen redundanten Faktor: Mit `KING_SQUARES=1` ist der
   virtuelle "A"-Faktor eine Kopie der realen Features (verdoppelt effektiv die Lernrate der
   Input-Schicht). GVN vermeidet das.
2. `king_buckets=1` ist für Varianten mit königloser Seite unzulässig; die Fehlermeldung nennt
   das inzwischen ausdrücklich.
3. Smart-FEN-Skipping wirkt im alten und im neuen Loader unterschiedlich; für Vergleiche
   `--no-smart-fen-skipping` setzen.
4. Der alte Loader blockiert mit `cyclic=False` am Dateiende (nur alter Trainer, nicht behoben).
5. split und tagged nutzen 4 Material-Buckets × 2 (Seite am Zug), mirrored und old 8
   Material-Buckets; da tagged und mirrored im Loss gleichauf liegen, scheint das
   Bucket-Schema hier keinen großen Effekt zu haben.

Keine Bugs in GVN, Generator oder Trainer gefunden.

## Schlussfolgerungen

* Die automatische Wahl `split` ist plausibel und mindestens nicht schlechter als die
  Alternativen (niedrigster Verlust bei beiden Seeds, beste Sample-Effizienz zusammen mit
  tagged, Spielstärke im Rauschen gleichauf).
* Ein signifikanter Vorteil ist mit diesem Budget nicht nachweisbar (1–2 % Loss, < 2σ Elo).
* Farbsymmetrische Modelle verlieren in Horde nicht dramatisch; die Netze lernen die
  Asymmetrie offenbar großteils über die Perspektive und die Seite am Zug.
* Für eine belastbare Rangfolge: 10M+ Positionen bei Tiefe 6–8, ≥ 3 Seeds, ≥ 2000 Partien pro
  Paarung (z. B. split vs. tagged vs. old per SPRT).
