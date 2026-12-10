"""Curriculum schedules used by the five surrogate-model presets."""


def curriculum_strategy_gauss(iter_num, args):
    """Update the Gaussian prior exactly as in the original model scripts."""
    milestones = (1600, 2400, 3200, 4800) if args.surrogate_model == "vgg19" else (1600, 2400, 3200)
    if iter_num in milestones:
        args.prior_batch = args.prior_batch * 2
    if iter_num % args.gauss_t0 == 0 and args.std < 127:
        args.std = args.std + args.gauss_gamma
    if args.std > 127:
        args.std = 127
    return args.std


def curriculum_strategy_jigsaw(iter_num, args):
    """Generic jigsaw schedule used by AlexNet, VGG16, and VGG19."""
    if iter_num == 1600 or iter_num == 3200:
        args.prior_batch = args.prior_batch * 2
    if iter_num % args.jigsaw_t0 == 0 and iter_num < args.jigsaw_end_iter:
        args.fre = args.fre + args.jigsaw_gamma
    return args.fre


def curriculum_strategy_jigsaw_resnet152(iter_num, args):
    """ResNet152 schedule copied from trmuap_up.py."""
    if iter_num == 1600 or iter_num == 3000 or iter_num == 4000 or iter_num == 5000:
        args.prior_batch = args.prior_batch * 2

    if iter_num < 1600:
        if iter_num % 200 == 0:
            args.fre += 1

    if iter_num >= 1600:
        if iter_num % 400 == 0:
            args.fre += 1

    return args.fre


def curriculum_strategy_jigsaw_googlenet(iter_num, args):
    """GoogLeNet schedule copied from trmuap_g.py."""
    if iter_num == 1600 or iter_num == 2400 or iter_num == 3200:
        args.prior_batch = args.prior_batch * 2

    if iter_num < 1600:
        if iter_num % 400 == 0:
            args.fre += 1

    if iter_num > 1600:
        if iter_num % 600 == 0:
            args.fre += 2

    return args.fre
