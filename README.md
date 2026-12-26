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

#### Build the fast DataLoader
This requires a C++17 compiler and cmake.

Windows:
```
compile_data_loader.bat
```

Linux/Mac:
```
sh compile_data_loader.bat
```

# Train a network

```
source env/bin/activate
python train.py train_data.bin val_data.bin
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
## Feature set selection
By default the trainer uses a factorized HalfKAv2 feature set (named "HalfKAv2^")
If you wish to change the feature set used then you can use the `--features=NAME` option. For the list of available features see `--help`
The default is:
```
python train.py ... --features="HalfKAv2^"
```

## Buckets
The option `--buckets` selects how the PSQT bucket and the layer stack of a position are chosen. The default `material`
is the one of Fairy-Stockfish. `janggi` is for networks of [Janggi-Stockfish](https://github.com/ianfab/Janggi-Stockfish),
see [docs/janggi.md](docs/janggi.md). Use the same value for `train.py` and `serialize.py`.

# Logging

```
pip install tensorboard
tensorboard --logdir=logs
```
Then, go to http://localhost:6006/

