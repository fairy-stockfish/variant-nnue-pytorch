'''
Interface to libfsf_trainer, the trainer library of Fairy-Stockfish.

The engine defines the input features of the generic variant networks (GVN),
so the trainer gets them from the engine instead of reimplementing them:
the library describes the features of a variant (the schema), reads the
training data, and converts positions to features.

Build the library in the src directory of Fairy-Stockfish with
  make trainer-lib ARCH=x86-64-avx2 largeboards=yes
and either copy the library (libfsf_trainer.so, .dll or .dylib) next to this file or point the environment
variable FSF_TRAINER_LIB to it.
'''

import ctypes
import glob
import gzip
import json
import os
import struct

import numpy as np

# Values from the engine (nnue/features/generic_variant.h, nnue/nnue_architecture.h)
FEATURE_HASH = 0x3C9A4F1D
NETWORK_VERSION = 0x7AF32F30
SCHEMA_MAGIC = 0x534E5647  # "GVNS"
SCHEMA_VERSION = 1

SYMMETRY_NAMES = ['mirrored', 'tagged', 'split']
BUCKET_NAMES = ['material', 'fill', 'none']

_lib = None
_initialized = None


def _find_library():
  path = os.environ.get('FSF_TRAINER_LIB')
  if path:
    return path
  here = os.path.dirname(os.path.abspath(__file__))
  for d in (here, os.getcwd()):
    for ext in ('so', 'dylib', 'dll'):
      candidates = glob.glob(os.path.join(d, 'libfsf_trainer.' + ext))
      if candidates:
        return candidates[0]
  raise Exception('Cannot find libfsf_trainer. Build it with "make trainer-lib" in Fairy-Stockfish '
                  'and copy it next to gvn.py or set FSF_TRAINER_LIB.')


def lib():
  global _lib
  if _lib is None:
    _lib = ctypes.cdll.LoadLibrary(os.path.abspath(_find_library()))
    _lib.fsf_init.restype = ctypes.c_bool
    _lib.fsf_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    _lib.fsf_last_error.restype = ctypes.c_char_p
    _lib.fsf_schema.restype = ctypes.c_char_p
    _lib.fsf_schema.argtypes = [ctypes.c_char_p]
    _lib.fsf_factor_table.restype = ctypes.c_bool
    _lib.fsf_factor_table.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    _lib.fsf_initial_psqt.restype = ctypes.c_bool
    _lib.fsf_initial_psqt.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_float)]
    _lib.fsf_position_features.restype = ctypes.c_bool
    _lib.fsf_position_features.argtypes = [ctypes.c_char_p, ctypes.c_char_p] + [ctypes.POINTER(ctypes.c_int)] * 6
    _lib.fsf_check_incremental.restype = ctypes.c_int
    _lib.fsf_check_incremental.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
  return _lib


def _error():
  e = lib().fsf_last_error()
  return e.decode() if e else 'unknown error'


def init(variant, variants_file=None):
  '''Selects the variant. Must be called before features are used.'''
  global _initialized
  key = (variant, variants_file or '')
  if _initialized == key:
    return
  if not lib().fsf_init(variant.encode(), (variants_file or '').encode()):
    raise Exception('Cannot initialize variant {}: {}'.format(variant, _error()))
  _initialized = key


def _read_header(f, filename):
  if f.read(8) != b'FSFTRAIN':
    raise Exception('{} is not a training data file of format v2'.format(filename))
  version, size = struct.unpack('<II', f.read(8))
  if version != 2:
    raise Exception('{} has unsupported format version {}'.format(filename, version))
  header = {}
  for line in f.read(size).decode('utf-8').splitlines():
    if '=' in line:
      key, value = line.split('=', 1)
      header[key] = value
  return header


def _open_data(filename):
  '''Opens a training data file, which may be compressed with gzip.'''
  with open(filename, 'rb') as f:
    compressed = f.read(2) == b'\x1f\x8b'
  return gzip.open(filename, 'rb') if compressed else open(filename, 'rb')


def read_data_header(filename):
  '''Returns the header (key/value pairs) of a training data file in format v2.'''
  with _open_data(filename) as f:
    return _read_header(f, filename)


def read_data_records(filename):
  '''Yields the records of a training data file as dicts.'''
  with _open_data(filename) as f:
    _read_header(f, filename)
    while True:
      b = f.read(2)
      if len(b) < 2:
        return
      fen = f.read(struct.unpack('<H', b)[0]).decode()
      score, result, flags, ply, move_len = struct.unpack('<hbBHB', f.read(7))
      move = f.read(move_len).decode()
      yield dict(fen=fen, score=score, result=result, flags=flags, ply=ply, move=move)


def schema_bytes(schema):
  '''The description of the features in a network file (GvnLayout::write).'''
  b = struct.pack('<IIBBBBI', SCHEMA_MAGIC, SCHEMA_VERSION, schema['symmetry'], schema['king_buckets'],
                  schema['bucket'], schema['flip'], len(schema['blocks']))
  for block in schema['blocks']:
    b += struct.pack('<II', block['id'], block['size'])
  return b


def read_schema_bytes(f):
  '''Reads the description of the features from a network file.'''
  magic, version, symmetry, king_buckets, bucket, flip, n = struct.unpack('<IIBBBBI', f.read(16))
  if magic != SCHEMA_MAGIC or version != SCHEMA_VERSION:
    raise Exception('Not a generic variant network')
  blocks = [struct.unpack('<II', f.read(8)) for _ in range(n)]
  return dict(symmetry=symmetry, king_buckets=king_buckets, bucket=bucket, flip=flip,
              blocks=[dict(id=t, size=s) for t, s in blocks])


def options_name(schema, factorized):
  '''The feature set name that selects the options of a schema.'''
  return '{}:symmetry={},king_buckets={},bucket={},flip={}'.format(
    'GVN^' if factorized else 'GVN', SYMMETRY_NAMES[schema['symmetry']], schema['king_buckets'],
    BUCKET_NAMES[schema['bucket']], schema['flip'])


class FeatureSet:
  '''
  The features of a generic variant network as the engine defines them.

  The name is "GVN" or "GVN^" (factorized), optionally followed by options,
  for example "GVN^:symmetry=split,king_buckets=1,bucket=fill,flip=1".
  Options that are not given are chosen automatically for the variant.

  The object holds plain data only, so that it can be pickled with the model
  and the model can be serialized without the library.
  '''

  def __init__(self, name, variant, variants_file=None):
    init(variant, variants_file)
    s = lib().fsf_schema(name.encode())
    if not s:
      raise Exception('Invalid feature set {} for {}: {}'.format(name, variant, _error()))
    schema = json.loads(s)

    self.variant = variant
    self.variants_file = variants_file
    self.schema = schema
    self.factorized = schema['factorized']
    # Normalized name: the options chosen are explicit
    self.name = options_name(schema, self.factorized)
    self.hash = FEATURE_HASH
    self.num_real_features = schema['num_real_features']
    self.num_features = schema['num_virtual_features']
    self.num_virtual_features = self.num_features - self.num_real_features
    self.num_psqt_buckets = schema['psqt_buckets']
    self.num_ls_buckets = schema['layer_stacks']
    self.max_factors = schema['max_factors']
    self.max_active_features = schema['max_active_features']

    if self.max_factors:
      table = (ctypes.c_int * (self.num_real_features * self.max_factors))()
      if not lib().fsf_factor_table(name.encode(), table, self.max_factors):
        raise Exception('Cannot get the factors of {}: {}'.format(name, _error()))
      self.factor_table = np.ctypeslib.as_array(table).reshape(self.num_real_features, self.max_factors).copy()
    else:
      self.factor_table = np.zeros((self.num_real_features, 0), dtype=np.int32)

    psqt = (ctypes.c_float * self.num_real_features)()
    if not lib().fsf_initial_psqt(name.encode(), psqt):
      raise Exception('Cannot get the initial PSQT of {}: {}'.format(name, _error()))
    self.initial_psqt = np.ctypeslib.as_array(psqt).copy()

  @staticmethod
  def from_network_schema(schema, variant, variants_file=None, factorized=False):
    fs = FeatureSet(options_name(schema, factorized), variant, variants_file)
    if [(b['id'], b['size']) for b in fs.schema['blocks']] != [(b['id'], b['size']) for b in schema['blocks']]:
      raise Exception('The feature blocks of the network do not match those of {} in this engine version'.format(variant))
    return fs

  def unfactorized_name(self):
    return self.name.replace('GVN^', 'GVN', 1)

  def get_virtual_feature_ranges(self):
    return [(self.num_real_features, self.num_features)] if self.num_virtual_features else []

  def get_real_feature_ranges(self):
    return [(0, self.num_real_features)]

  def get_feature_factors(self, idx):
    return [idx] + [int(f) for f in self.factor_table[idx] if f >= 0]

  def get_virtual_to_real_features_gather_indices(self):
    return [self.get_feature_factors(i) for i in range(self.num_real_features)]

  def get_initial_psqt_features(self):
    return list(self.initial_psqt) + [0.0] * self.num_virtual_features

  def schema_bytes(self):
    return schema_bytes(self.schema)

  def position_features(self, fen):
    '''The active features (including the virtual ones) of a position for both perspectives,
       the bucket, and whether white is to move. Returns None if the position is not supported.'''
    init(self.variant, self.variants_file)
    n = self.max_active_features
    white, black = (ctypes.c_int * n)(), (ctypes.c_int * n)()
    nw, nb, bucket, wtm = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    if not lib().fsf_position_features(self.name.encode(), fen.encode(), white, ctypes.byref(nw), black,
                                       ctypes.byref(nb), ctypes.byref(bucket), ctypes.byref(wtm)):
      return None
    return list(white[:nw.value]), list(black[:nb.value]), bucket.value, bool(wtm.value)

  def check_incremental(self, games=20, plies=200, seed=1):
    '''Self-check of the engine: incremental updates must match a refresh. Returns the number of errors.'''
    init(self.variant, self.variants_file)
    return lib().fsf_check_incremental(self.name.encode(), games, plies, seed)
