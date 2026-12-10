import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch

from atruap import get_fooling_rate, truncated_ratio_maximization
from functions import (
    TORCH_HUB_DIR,
    get_data_loader,
    prepare_for_model,
    validate_arguments,
)
from presets import MODEL_NAMES, MODEL_PRESETS


torch.hub.set_dir(TORCH_HUB_DIR)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--surrogate_model', default='alexnet', choices=MODEL_NAMES,
                        help='The substitute network, e.g. vgg19')
    parser.add_argument('--target_model', default='alexnet',
                        help='The target model, e.g. vgg19')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='The batch size to use for training and testing')
    parser.add_argument('--patience_interval', type=int, default=5,
                        help='The number of iterations to wait to verify convergence')
    parser.add_argument('--val_dataset_name', default='imagenet', choices=['imagenet'],
                        help='The dataset to be used as test')

    parser.add_argument('--p_active', default=True, type=bool,
                        help='maximize the positive activation the conv layer')
    parser.add_argument('--p_rate', default=1.0, type=float,
                        help='positive proportion of conv layer used')
    parser.add_argument('--n_active', default=True, type=bool,
                        help='minimize the negative activation the conv layer')
    parser.add_argument('--n_rate', default=0.4, type=float,
                        help='negative proportion of conv layer used(deactivation)')

    parser.add_argument('--seed', default=55567, help='random seed')
    parser.add_argument('--epsilon', default=10 / 255,
                        help='the infinite norm limitation of UAP')
    parser.add_argument('--delta_size', default=224, help='the size of delta')
    parser.add_argument('--uap_lr', default=0.1, type=float,
                        help='the learning rate of UAP')

    parser.add_argument('--prior', default='gauss', choices=['gauss', 'jigsaw', None, 'agg'],
                        help='the range prior of perturbations')
    parser.add_argument('--prior_batch', default=1, help='the batch size of prior')
    parser.add_argument('--std', default=10,
                        help='initialize the standard deviation of gaussian noise')
    parser.add_argument('--fre', default=1,
                        help='initialize the frequency of jigsaw image')
    parser.add_argument('--gauss_t0', default=400,
                        help='the threshold to adjust gaussian standard deviation')
    parser.add_argument('--gauss_gamma', default=2, help='the step size (gauss)')
    parser.add_argument('--jigsaw_t0', default=600,
                        help='the threshold to adjust jigsaw frequency')
    parser.add_argument('--jigsaw_gamma', default=1, help='the step size (jigsaw)')
    parser.add_argument('--jigsaw_end_iter', default=6200,
                        help='the iteration which stops the frequency increment')

    parser.add_argument('--dev', type=int, default=0, help='device')
    parser.add_argument('--li_rate', type=float, default=0.99,
                        help='limit to keep only results greater than the threshold')
    parser.add_argument('--w_beta', type=float, default=1, help='weight regularization')
    parser.add_argument('--w_gamma', type=int, default=50, help='weight step parameter')
    parser.add_argument('--p_lam', type=float, default=1.0, help='positive loss weight')
    parser.add_argument('--p_norm_lam', type=float, default=1.1,
                        help='positive normalization loss weight')
    parser.add_argument('--n_lam', type=float, default=0.1, help='negative loss weight')
    parser.add_argument('--beta_p', type=float, default=0.2, help='positive EMA beta')
    parser.add_argument('--beta_n', type=float, default=0.1, help='negative EMA beta')
    return parser


def parse_args():
    parser = build_parser()
    selected, _ = parser.parse_known_args()
    parser.set_defaults(**MODEL_PRESETS[selected.surrogate_model])
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    print('Pn-{}_P-{}_N-{}_lr-{}_PN_{}{}_betaPN-{}{}_Wgamma-{}'.format(args.p_norm_lam, args.p_lam, args.n_lam, args.uap_lr, args.p_rate,
                                                 args.n_rate,args.beta_p,args.beta_n, args.w_gamma))
    validate_arguments(args.surrogate_model)
    validate_arguments(args.target_model)

    args.seed = int(args.seed)
    args.p_rate = float(args.p_rate)
    args.n_rate = float(args.n_rate)
    args.std = int(args.std)
    args.gauss_t0 = int(args.gauss_t0)
    args.gauss_gamma = int(args.gauss_gamma)
    if torch.cuda.is_available():
        # set the random seed
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)  # cpu
        torch.cuda.manual_seed(args.seed)  # gpu
        torch.cuda.manual_seed_all(args.seed)  # all gpus
        os.environ['PYTHONHASHSEED'] = str(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    if int(args.dev) == 0:
        device = torch.device('cuda:0' if torch.cuda.is_available() else "cpu")
    elif int(args.dev) == 1:
        device = torch.device('cuda:1' if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device('cuda:2' if torch.cuda.is_available() else "cpu")

    # Prepare the surrogate and target models.
    model = prepare_for_model(args, args.surrogate_model, device, initialize=True)
    target_model = prepare_for_model(args, args.target_model, device, initialize=False)

    uap, best_uap, best_fooling_rate = truncated_ratio_maximization(
        model, args, device, prior=args.prior
    )
    print(f'Generated a UAP for {args.surrogate_model}.')

    if best_fooling_rate > 0.:
        output_dir = Path('outputs')
        output_dir.mkdir(exist_ok=True)
        filename_prefix = (
            f'UAP_{args.surrogate_model}_Plam{args.p_lam}_Nlam{args.n_lam}'
            f'_Pn{args.p_norm_lam}_seed={args.seed}'
        )
        test_loader = get_data_loader(args.val_dataset_name, batch_size=args.batch_size, shuffle=False, analyze=True, seed=args.seed)

        final_fooling_rate_best = get_fooling_rate(target_model, torch.clamp(best_uap, -args.epsilon, args.epsilon),
                                                   test_loader,
                                                   device)
        print(f'best---the FR of UAP ({args.surrogate_model}) on ({args.target_model}) is {final_fooling_rate_best}')

        if final_fooling_rate_best > args.li_rate:
            best_dir = output_dir / 'best'
            best_dir.mkdir(exist_ok=True)
            filename = f'{filename_prefix}_ASR={final_fooling_rate_best}.npy'
            np.save(best_dir / filename, best_uap.cpu().detach().numpy())

        final_fooling_rate_last = get_fooling_rate(target_model, torch.clamp(uap, -args.epsilon, args.epsilon), test_loader,
                                              device)
        print(f'last---the FR of UAP ({args.surrogate_model}) on ({args.target_model}) is {final_fooling_rate_last}')

        if final_fooling_rate_last > args.li_rate:
            last_dir = output_dir / 'last'
            last_dir.mkdir(exist_ok=True)
            filename = f'{filename_prefix}_ASR={final_fooling_rate_last}.npy'
            np.save(last_dir / filename, uap.cpu().detach().numpy())

        with (output_dir / f'{args.surrogate_model}_Wgamma.csv').open('a', newline='') as file:
            csv.writer(file).writerow([
                args.surrogate_model, args.w_gamma,
                final_fooling_rate_best, final_fooling_rate_last,
            ])

    print('finish')

