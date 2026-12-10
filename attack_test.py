"""Evaluate a saved UAP on an ImageNet CNN model."""

import argparse

import torch

from atruap import get_fooling_rate
from functions import (
    TORCH_HUB_DIR,
    get_data_loader,
    get_uap,
    prepare_for_model,
    validate_arguments,
)
from presets import MODEL_NAMES


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_model', default='vgg19', choices=MODEL_NAMES,
                        help='The target model used for evaluation')
    parser.add_argument('--val_dataset_name', default='imagenet', choices=['imagenet'],
                        help='The evaluation dataset')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='The evaluation batch size')
    parser.add_argument('--uap_path', required=True, help='Path to a saved .npy UAP')
    parser.add_argument('--epsilon', default=10 / 255,
                        help='The infinite-norm limitation of the UAP')
    parser.add_argument('--delta_size', default=224, help='The size of the UAP')
    parser.add_argument('--seed', type=int, default=123, help='Dataset split seed')
    parser.add_argument('--dev', type=int, default=0, help='CUDA device index')
    return parser


def main():
    args = build_parser().parse_args()
    validate_arguments(args.test_model)
    torch.hub.set_dir(TORCH_HUB_DIR)

    if args.dev == 0:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    elif args.dev == 1:
        device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')

    model = prepare_for_model(args, args.test_model, device, initialize=True)
    uap = get_uap(args.uap_path, device)
    data_loader = get_data_loader(
        args.val_dataset_name,
        batch_size=args.batch_size,
        shuffle=False,
        analyze=True,
        seed=args.seed,
    )
    fooling_rate = get_fooling_rate(
        model,
        torch.clamp(uap, -args.epsilon, args.epsilon),
        data_loader,
        device,
    )
    print(f'Final fooling rate of UAP on {args.test_model}: {fooling_rate}')


if __name__ == '__main__':
    main()
