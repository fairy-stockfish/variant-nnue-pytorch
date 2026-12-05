# Variant NNUE trainer

This is the chess variant NNUE training code for [Fairy-Stockfish](https://github.com/ianfab/Fairy-Stockfish). See the documentation in the [wiki](https://github.com/fairy-stockfish/variant-nnue-pytorch/wiki) for more details on the training process and [join our discord](https://discord.gg/FYUGgmCFB4) to ask questions. This project is derived from the [trainer for standard chess](https://github.com/glinscott/nnue-pytorch) used for official Stockfish.

# Setup

A [CUDA capable GPU](https://developer.nvidia.com/cuda-gpus) is strongly recommended.
Note: you don't need to download the CUDA Toolkit

Training on CPU only is also possible (see below), but much slower. In that case CuPy is not required,
and you can use requirements-CPU.txt instead of requirements.txt.

#### Package dependencies

At least Python 3.9 needed.

```
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

PyTorch with CUDA 11.8 will be automatically installed, along with the matching CuPy version.
PyTorch builds for CUDA 11.8 are only available up to Python 3.13.
If your GPU is CUDA 12.8 capable you can use requirements-CUDA128.txt instead of requirements.txt.

To check that the CUDA build of PyTorch was installed, run
`python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`:
the version should end in `+cu118` (or `+cu128`) and CUDA should be available.

#### Build the trainer library of Fairy-Stockfish
The input features of the networks and the data loader are part of the engine, so the trainer
always matches the engine it trains for. Build the library in the `src` directory of
[Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish) (requires a C++17 compiler):
```
make trainer-lib ARCH=x86-64-avx2 largeboards=yes
```
and copy the library (`libfsf_trainer.so` on Linux, `libfsf_trainer.dll` on Windows, `libfsf_trainer.dylib` on macOS)
next to `train.py` or set the environment variable `FSF_TRAINER_LIB` to its path. On Windows, build it with
MinGW (e.g. MSYS2) like the engine; the library needs no further DLLs.

#### Training data
The training data uses the format of Fairy-Stockfish version 2 (`.fsf`): FEN based records that
contain the whole state of the game (remaining checks, walls, gates, counting, etc.) and a header
that names the variant. It is written by `generate_training_data` of
[variant-nnue-tools](https://github.com/fairy-stockfish/variant-nnue-tools), see `src/trainer/training_data.h`
in Fairy-Stockfish for the specification. The old `.bin` format is no longer supported.

Training data can be compressed with gzip to about a quarter of its size, e.g. with `gzip data.fsf`,
`python -m gzip data.fsf` or 7-Zip (archive format gzip). Compressed files (e.g. `data.fsf.gz`) are
read directly; they are recognized by their content, so the file name does not matter.

# Train a network

```
source env/bin/activate
python train.py train_data.fsf val_data.fsf
```

## Resuming from a checkpoint
```
python train.py --resume_from_checkpoint <path> ...
```

## Training on GPU
```
python train.py --gpus 1 ...
```

## Training on CPU
```
python train.py --accelerator cpu --batch-size 1024 --threads 8 ...
```
Without a GPU (or without CuPy) the feature transformer falls back to a pure PyTorch implementation.

`scripts/cpu_smoke_test.sh <path to variant-nnue-tools stockfish>` runs the whole workflow (data generation, CPU training,
serialization, loading the net in the engine) on a tiny data set in about a minute. CI runs it on every push.
## Variant and feature set selection
The variant is read from the header of the training data (or `--variant`, and `--variants-file` for variants
defined in a variants.ini). The networks use the generic variant features (GVN) of Fairy-Stockfish,
which the engine derives from the rules of the variant; see `docs/features.md`. The default is
```
python train.py ... --features="GVN^"
```
where `^` denotes factorization. Options can be appended, e.g. `--features="GVN^:symmetry=split,king_buckets=1"`;
options not given are chosen automatically for the variant.

The PSQT weights of a new network start from the piece values of the variant, except in variants where
stones are flipped or only added (e.g. ataxx, flipello, connect games), where material is no good guess
and they start from zero. `--psqt-init=zero` starts from zero in any variant.

Reports of the experiments that checked the architecture decisions (horde, amazons and ataxx, king buckets
and 3check) are in `docs/experiments`.

`python cross_check_eval.py --net <net> --engine <stockfish> --data <val.fsf>` compares the evaluations of a
network in the engine and in the trainer.

# Logging

```
pip install tensorboard
tensorboard --logdir=logs
```
Then, go to http://localhost:6006/

