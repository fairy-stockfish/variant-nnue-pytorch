'''
Compares the evaluations of a network in the engine with those of the model
in the trainer, for positions from a training data file (format v2).

  python cross_check_eval.py --net 3check-x.nnue --engine ./stockfish --data val.fsf [--count 1000]

The variant is taken from the header of the data unless --variant is given.
'''

import argparse
import re
import subprocess

import torch

import features
import serialize

# The engine prints evaluations in pawns
PAWN_VALUE_EG = 208

re_nnue_eval = re.compile(r'NNUE evaluation\s+([+-]?\d*\.?\d+)')


def model_evals(model, feature_set, fens):
  '''Evaluations of the model in internal units from the white point of view (None if not supported).'''
  evals = []
  for fen in fens:
    f = feature_set.position_features(fen)
    if f is None:
      evals.append(None)
      continue
    white, black, bucket, white_to_move = f
    n = max(len(white), len(black), 1)
    def tensors(idx):
      i = torch.full((1, n), -1, dtype=torch.int32)
      v = torch.zeros((1, n), dtype=torch.float32)
      i[0, :len(idx)] = torch.tensor(idx, dtype=torch.int32)
      v[0, :len(idx)] = 1.0
      return i, v
    wi, wv = tensors(white)
    bi, bv = tensors(black)
    us = torch.tensor([[1.0 if white_to_move else 0.0]])
    b = torch.tensor([bucket], dtype=torch.long)
    with torch.no_grad():
      v = model.forward(us, 1.0 - us, wi, wv, bi, bv, b, b).item() * 600.0
    evals.append(v if white_to_move else -v)
  return evals


def engine_evals(engine_path, net_path, variant, variants_file, fens):
  '''Evaluations of the engine in internal units from the white point of view (None if not available).'''
  engine = subprocess.Popen([engine_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, universal_newlines=True)
  parts = ['uci']
  if variants_file:
    parts.append('setoption name VariantPath value {}'.format(variants_file))
  parts += ['setoption name UCI_Variant value {}'.format(variant),
            'setoption name EvalFile value {}'.format(net_path)]
  for fen in fens:
    parts += ['position fen {}'.format(fen), 'eval', 'echo-separator']
  parts.append('quit')
  out = engine.communicate(input='\n'.join(parts) + '\n')[0]
  # Unknown commands are echoed, which separates the output of the positions
  blocks = re.split(r"Unknown command.*echo-separator.*", out)
  evals = []
  for block in blocks[:len(fens)]:
    m = re_nnue_eval.search(block)
    evals.append(float(m.group(1)) * PAWN_VALUE_EG if m else None)
  return evals


def main():
  parser = argparse.ArgumentParser(description='Compares the evaluations of the engine and the model.')
  parser.add_argument('--net', type=str, required=True, help='path to a .nnue net')
  parser.add_argument('--engine', type=str, required=True, help='path to Fairy-Stockfish')
  parser.add_argument('--data', type=str, required=True, help='path to training data (format v2)')
  parser.add_argument('--count', type=int, default=1000, help='number of positions')
  features.add_argparse_args(parser)
  args = parser.parse_args()

  import gvn
  variant = features.get_variant(args, args.data)
  fens = []
  for r in gvn.read_data_records(args.data):
    fens.append(r['fen'])
    if len(fens) >= args.count:
      break

  with open(args.net, 'rb') as f:
    reader = serialize.NNUEReader(f, variant, args.variants_file)
  model = reader.model
  model.eval()

  m = model_evals(model, reader.feature_set, fens)
  e = engine_evals(args.engine, args.net, variant, args.variants_file, fens)
  pairs = [(a, b) for a, b in zip(e, m) if a is not None and b is not None]
  if not pairs:
    raise Exception('No positions could be compared')

  diffs = [abs(a - b) for a, b in pairs]
  print('Positions compared: {} of {}'.format(len(pairs), len(fens)))
  print('Avg abs engine eval: {:.1f}'.format(sum(abs(a) for a, _ in pairs) / len(pairs)))
  print('Avg abs model eval: {:.1f}'.format(sum(abs(b) for _, b in pairs) / len(pairs)))
  print('Avg abs difference: {:.2f}'.format(sum(diffs) / len(diffs)))
  print('Max abs difference: {:.2f}'.format(max(diffs)))
  corr = torch.corrcoef(torch.tensor(pairs).T)[0, 1].item()
  print('Correlation: {:.5f}'.format(corr))


if __name__ == '__main__':
  main()
