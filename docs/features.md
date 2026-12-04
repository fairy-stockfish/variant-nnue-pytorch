# Features

The networks use the generic variant features (GVN) of Fairy-Stockfish. The engine defines them
(`src/nnue/features/generic_variant.h`), and the trainer gets them through the trainer library
(`gvn.py`), so that the features of the trainer and the engine are always the same.

The input consists of feature blocks. The engine derives the blocks a variant supports from its rules:

| Block    | Content                                                        |
|----------|----------------------------------------------------------------|
| pieces   | pieces on squares and in hand, optionally per king square      |
| walls    | wall squares (walling rules, petrification)                    |
| checks   | remaining checks of both sides as thermometer (check counting) |
| castling | castling rights of both sides                                  |
| gates    | gating squares of both sides (S-chess)                         |
| promoted | promoted pieces of both sides (pieces that return demoted)     |
| color    | the color of the perspective (tagged symmetry)                 |
| counting | whether a counting rule is active and the plies left           |

A network file describes its blocks and options after the header, so networks stay valid
when the engine learns to encode more of the state of a game.

The options of a feature set (`--features="GVN^:option=value,..."`):

- `symmetry`: `mirrored` (shared weights for both perspectives, for variants that are symmetric
  for both colors), `tagged` (shared weights plus a color feature and layer stacks per side to move,
  for variants with a symmetric board but asymmetric rules), `split` (separate weights per perspective,
  for asymmetric variants like horde).
- `king_buckets`: 1 to use king relative piece features (like HalfKAv2), 0 for plain piece-square features.
  King buckets need exactly one king per side, so they are not available e.g. in horde.
- `bucket`: how the layer stack is selected: `material` (pieces on the board), `fill` (occupied squares
  including walls, for filling games like amazons), `none`.
- `flip`: how the board is seen from the black perspective: 0 as is, 1 ranks flipped, 2 rotated, 3 files flipped.

Options that are not given are chosen by the engine for the variant (the symmetry from the start position
and the rules).

Factorization (`GVN^`) adds virtual features that are summed into the real ones when serializing:
a shared factor for both perspectives with `symmetry=split`, and the piece-square factor with `king_buckets=1`.

The trainer keeps the feature set in checkpoints, so `serialize.py` converts a `.ckpt` without further options.
To read a `.nnue` file, pass `--variant` (and `--variants-file` if needed); the options are read from the file.
