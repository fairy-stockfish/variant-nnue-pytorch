'''
The feature sets of the trainer. The input features of the generic variant
networks (GVN) are defined by the engine, see gvn.py.
'''

import gvn


def add_argparse_args(parser):
  parser.add_argument("--features", dest='features', default='GVN^',
                      help="The feature set: \"GVN\" or \"GVN^\" (factorized), optionally with options, "
                           "e.g. \"GVN^:symmetry=split,king_buckets=1,bucket=fill,flip=1\". "
                           "symmetry: mirrored, tagged or split; king_buckets: 0 or 1; "
                           "bucket: material, fill or none; flip: 0 (none), 1 (ranks), 2 (rotation), 3 (files). "
                           "Options not given are chosen automatically for the variant.")
  parser.add_argument("--variant", dest='variant', default=None,
                      help="The variant. Defaults to the variant in the header of the training data.")
  parser.add_argument("--variants-file", dest='variants_file', default=None,
                      help="A variants.ini file defining the variant.")


def get_variant(args, data_file=None):
  if args.variant:
    return args.variant
  if data_file:
    variant = gvn.read_data_header(data_file).get('variant')
    if variant:
      return variant
  raise Exception('The variant is unknown, please specify --variant')


def get_feature_set_from_name(name, variant, variants_file=None):
  return gvn.FeatureSet(name, variant, variants_file)


def get_feature_set(args, data_file=None):
  return get_feature_set_from_name(args.features, get_variant(args, data_file), args.variants_file)
