"""Load and validate the experiment YAML, applying command-line overrides."""
import yaml

REQUIRED = {
    'num_blocks': int, 'prune_mlp': bool, 'percentages': list,
    'vit_model_name': str, 'vit_pretrained': bool, 'vit_alphas_path': str,
    'batch_size': int, 'eval_batch_size': int, 'max_epochs': int, 'epochs_to_eval': int,
    'learning_rate': float, 'mlp_learning_rate': float, 'weight_decay': float,
    'data_path': str, 'train_split': float, 'split_seed': int, 'loader_seed': int,
    'limit_data_value': int, 'num_workers': int, 'threads': int,
}

# Optional keys and their defaults (older configs without them run on CIFAR-10).
OPTIONAL = {'dataset': 'cifar10', 'imagenet_classes': 0, 'imagenet_pretrained_head': True,
            'medmnist_flag': 'pathmnist', 'medmnist_size': 28, 'medmnist_official_val': True,
            'flops_counter': 'hooks'}

DATASETS = ('cifar10', 'cifar100', 'imagenet', 'medmnist')
# MedMNIST 2D single-label datasets (chestmnist is multi-label) and image sizes.
MEDMNIST_FLAGS = ('pathmnist', 'dermamnist', 'octmnist', 'pneumoniamnist', 'retinamnist',
                  'breastmnist', 'bloodmnist', 'tissuemnist', 'organamnist',
                  'organcmnist', 'organsmnist')
MEDMNIST_SIZES = (28, 64, 128, 224)

# CLI flags that, when given, replace the config value.
OVERRIDES = ('data_path', 'limit_data_value', 'threads')


def load_config(args: dict) -> dict:
    with open(args['config_file'], encoding='utf-8') as f:
        params = yaml.safe_load(f)

    for key, expected in REQUIRED.items():
        if key not in params:
            raise KeyError(f"'{key}' not found in {args['config_file']}.")
        if not isinstance(params[key], expected):
            raise TypeError(f"'{key}' should be {expected.__name__} but is "
                            f"{type(params[key]).__name__}.")

    for key, default in OPTIONAL.items():
        params.setdefault(key, default)
    if params['dataset'] not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {params['dataset']!r}.")
    if params['dataset'] == 'medmnist':
        if params['medmnist_flag'] not in MEDMNIST_FLAGS:
            raise ValueError(f"medmnist_flag must be one of {MEDMNIST_FLAGS} (2D, single-label), "
                             f"got {params['medmnist_flag']!r}.")
        if params['medmnist_size'] not in MEDMNIST_SIZES:
            raise ValueError(f"medmnist_size must be one of {MEDMNIST_SIZES}, "
                             f"got {params['medmnist_size']!r}.")
        if not isinstance(params['medmnist_official_val'], bool):
            raise TypeError("medmnist_official_val must be true or false.")
    if params['flops_counter'] not in ('hooks', 'pytorch'):
        raise ValueError("flops_counter must be 'hooks' (original, Linear/Conv only) or "
                         f"'pytorch' (FlopCounterMode), got {params['flops_counter']!r}.")
    if not isinstance(params['imagenet_classes'], int) or params['imagenet_classes'] < 0:
        raise ValueError("imagenet_classes must be an int >= 0 (0 = all classes).")

    for percent in params['percentages']:
        if not isinstance(percent, int) or not 0 < percent <= 100:
            raise ValueError(f"percentages must be ints in (0, 100], got {percent!r}.")
    # Ascending, so a +/-1 gene mutation is a one-step change in the percentage.
    params['percentages'] = sorted(params['percentages'])

    if params['epochs_to_eval'] >= params['max_epochs']:
        raise ValueError('epochs_to_eval must be < max_epochs.')

    # One head gene per block, plus one MLP gene per block when pruning the MLP.
    params['num_genes'] = params['num_blocks'] * (2 if params['prune_mlp'] else 1)

    for key in OVERRIDES:
        if args.get(key) is not None:
            params[key] = args[key]
    params['seed'] = args['seed']
    return params
