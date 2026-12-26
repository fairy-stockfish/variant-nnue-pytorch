# Networks for Janggi-Stockfish

[Janggi-Stockfish](https://github.com/ianfab/Janggi-Stockfish) uses the features of the Janggi networks of
Fairy-Stockfish, but its networks have 16 instead of 8 PSQT buckets and layer stacks. The option `--buckets=janggi`
of `train.py` and `serialize.py` selects them. Fairy-Stockfish can not load these networks. With the default,
`--buckets=material`, the result is a network for Fairy-Stockfish, which Janggi-Stockfish can also use.

With `n` pieces on the board, generals included, the bucket is the sum of

* `min((n - 1) / 8, 3)`
* 4 if the side to move would win by material counting: chariot 13, cannon 7, horse 5, elephant 3, advisor 3,
  soldier 2, and 1.5 points for Black
* 8 if Black is to move

## Settings

Replace the contents of `variant.h` and build the data loader again:

```
#define FILES 9
#define RANKS 10
#define PIECE_TYPES 7
#define PIECE_COUNT 32
#define POCKETS false
#define KING_SQUARES 9
#define HAS_KING 1
#define DATA_SIZE 512
```

Replace the contents of `variant.py`:

```
RANKS = 10
FILES = 9
SQUARES = RANKS * FILES
KING_SQUARES = 9
PIECE_TYPES = 7
PIECES = 2 * PIECE_TYPES
USE_POCKETS = False
POCKETS = 2 * FILES if USE_POCKETS else 0

PIECE_VALUES = {
    1 : 1300,
    2 : 700,
    3 : 200,
    4 : 500,
    5 : 300,
    6 : 300,
}
```

The order of the pieces is chariot, cannon, soldier, horse, elephant, advisor, general.

## Training

Janggi-Stockfish generates the training data itself:

```
setoption name Threads value 4
generate_training_data depth 8 count 10000000 book openings.epd output_file_name train
```

Set `UCI_Variant` to `janggi` or `janggimodern` first to choose the rules. Generate the validation data in the same way
with another `seed`. Then train and convert the network:

```
python train.py train.bin val.bin --buckets=janggi
python serialize.py logs/lightning_logs/version_0/checkpoints/last.ckpt janggi.nnue --buckets=janggi
```

To start from an existing network, for example one of the default networks in `src/` of Janggi-Stockfish, convert it first:

```
python serialize.py old.nnue old.pt --features=HalfKAv2 --buckets=janggi
python train.py train.bin val.bin --buckets=janggi --resume-from-model old.pt
```

The option `EvalFile` of the engine loads the new network.
