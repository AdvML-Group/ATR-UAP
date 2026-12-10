import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import json
from torchvision import datasets
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch.autograd import Variable
import matplotlib.pyplot as plt
import math
from functions import *
from skimage import filters
from skimage.morphology import disk
from strategy import (
    curriculum_strategy_gauss,
    curriculum_strategy_jigsaw,
    curriculum_strategy_jigsaw_googlenet,
    curriculum_strategy_jigsaw_resnet152,
)

debug = False


def get_conv_layers(model):
    '''
    Get all the convolution layers in the network.
    '''
    return [module for module in model.modules() if type(module) == nn.Conv2d]


def l2_layer_loss(model, delta, args, device, w_p_rate, w_n_rate,norm_rate, sign=False):
    '''
    Compute the loss of TRM
    '''
    loss = torch.tensor(0.)
    activations = []
    p_activations = []
    p_activations_add = []

    deactivations = []
    deactivations_add = []
    remove_handles = []
    delta_len = len(delta)
    loss_matrix_p = torch.zeros_like(w_p_rate).to(device)
    loss_matrix_p_2 = torch.zeros_like(w_p_rate).to(device)

    loss_matrix_n = torch.zeros_like(w_n_rate).to(device)

    def check_zero(tensor):
        if tensor.equal(torch.zeros_like(tensor)):
            return False
        else:
            return True

    def activation_recorder_hook(self, input, output):
        activations.append(output.clone())
        return None

    for conv_layer in get_conv_layers(model):
        handle = conv_layer.register_forward_hook(activation_recorder_hook)
        remove_handles.append(handle)

    model.eval()
    model.zero_grad()
    model(delta)

    # unregister hook so activation tensors have no references
    for handle in remove_handles:
        handle.remove()

    # calculation of truncated positive activation
    if args.p_active == True:
        # calculate the number of retained layers
        truncate = int(len(activations))
        if truncate <= 0 and args.p_rate != 0.0:
            # avoid the zero of the number of the retained layer, i.e. truncated>=1
            truncate += 1
        for i in range(truncate):
            for j in range(len(activations[i])):
                ac_tensor = activations[i][j].view(-1) * w_p_rate[j][i]
                # Keep positive activations, as with ReLU.
                ac_tensor = torch.where(ac_tensor > 0, ac_tensor, torch.zeros_like(ac_tensor))
                p_activations.append(ac_tensor)

        for i in range(int(truncate*norm_rate)):
            for j in range(len(activations[i])):
                ac_tensor = activations[i][j].view(-1)
                # Collect centered positive activations for the normalization term.
                ac_tensor = torch.where(ac_tensor > 0, ac_tensor, torch.zeros_like(ac_tensor))
                p_activations_add.append(ac_tensor[torch.nonzero(ac_tensor)])


        truncate = int(len(activations))
        # calculation of truncated negative activation
        if truncate <= 0 and args.n_rate != 0.0:
            truncate += 1
        for i in range(truncate):
            for j in range(len(activations[i])):
                ac_tensor = activations[i][j].view(-1) * w_n_rate[j][i]
                # Keep negative activations.
                ac_tensor = torch.where(ac_tensor < 0, ac_tensor, torch.zeros_like(ac_tensor))
                deactivations.append(ac_tensor)

    else:
        # maximize the positive activation of all layers
        for i in range(len(activations)):
            for j in range(len(activations[i])):
                activations[i][j] = torch.where(activations[i] > 0, activations[i], torch.zeros_like(activations[i])).to(
                    device) * w_p_rate[j][i]

    # calculate the loss by truncated ratio maximization problem
    if args.p_active == True:
        # Add a small constant to avoid taking the logarithm of zero.
        loss_list_p_norm2 = list(
            map(lambda activation: torch.log(torch.norm(activation - torch.mean(activation), 2) / 2 + 1e-9),
                p_activations_add))
        p_loss_2 = sum(loss_list_p_norm2)
        loss_list_p = list(map(lambda activation: torch.log(torch.sum(torch.square(activation)) / 2 + 1e-9), p_activations))
        p_loss = sum(loss_list_p)
        loss = -p_loss
        n_loss = 0
        for idx_loss_p in range(len(loss_list_p)):
            row_num = idx_loss_p % delta_len
            col_num = idx_loss_p // delta_len
            loss_matrix_p[row_num, col_num] = loss_list_p[idx_loss_p]

        # compute the loss of the negative part
        if args.n_active == True:
            loss_list_n = list(map(lambda deactivation: torch.log(torch.norm(deactivation, 2) / 2 + 1e-9 + 1), deactivations))
            n_loss = sum(loss_list_n)

            for idx_loss_n in range(len(loss_list_n)):
                row_num = idx_loss_n % delta_len
                col_num = idx_loss_n // delta_len
                loss_matrix_n[row_num, col_num] = loss_list_n[idx_loss_n]
            if sign:
                loss = args.p_norm_lam * p_loss_2 - args.p_lam * p_loss + args.n_lam * n_loss
                return loss
            return p_loss, n_loss, loss_matrix_p, loss_matrix_n
        return loss, p_loss, n_loss, loss_matrix_p, loss_matrix_p

    else:
        # calculate the loss of maximizing the positive activation of all layers
        loss_list_p = list(map(lambda activation: torch.log(torch.sum(torch.square(activation)) / 2 + 1e-9), activations))
        loss = -sum(loss_list_p) / delta_len
        loss_list_n = torch.zeros((len(loss_list_p)))
        return loss, loss, 0.0, loss_list_p, loss_list_n


def get_fooling_rate(model, delta, data_loader, device):
    """
    Computes the fooling rate of the UAP on the dataset.
    """
    flipped = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for batch in data_loader:
            images, labels = batch
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(normalize(images))
            _, predicted = torch.max(outputs.data, 1)

            adv_images = torch.add(delta, images).clamp(0, 1)
            adv_outputs = model(normalize(adv_images))

            _, adv_predicted = torch.max(adv_outputs.data, 1)

            total += images.size(0)
            flipped += (predicted != adv_predicted).sum().item()

    return flipped / total


def get_rate_of_saturation(delta, xi):
    """
    Returns the proportion of pixels in delta
    that have reached the max-norm limit xi
    """
    return np.sum(np.equal(np.abs(delta), xi)) / np.size(delta)


def get_gauss_prior(args):
    '''
    The Gaussian noise is used
    as range-prior to simulate the real image.
    '''

    for i in range(args.prior_batch):
        im = None
        if args.prior == 'gauss' or args.prior == 'agg':
            im = make_some_noise_gauss(args.std, args.delta_size)
        else:
            return None
        prior = img_preprocess(im=im, size=args.delta_size, augment=True)
        prior = np.moveaxis(prior, -1, 1) / 255
        prior = torch.Tensor(prior)
        if i == 0:
            prior_batch = prior
        else:
            prior_batch = torch.cat([prior_batch, prior], dim=0)

    return prior_batch


def get_jigsaw(img, args, min=0, max=256, filter=False):
    img_shape = torch.zeros_like(img.cpu().detach()).squeeze(0)
    img_batch = torch.zeros_like(img.cpu().detach()).squeeze(0)

    for j in range(args.prior_batch):
        ximg = shuffle(img_shape, args.fre, args.fre, min, max)

        if filter == True:
            ximg = ximg.numpy()
            for i in range(len(ximg)):
                ximg[i] = filters.median(ximg[i], disk(5))
            ximg = torch.Tensor(ximg)
        ximg = ximg.unsqueeze(0)
        ximg = ximg / 255
        if j == 0:
            img_batch = ximg
        else:
            img_batch = torch.cat([img_batch, ximg], dim=0)
    return img_batch


def prox_ell12(a, lamd, eps=1e-9):
    # Proximal Operator: min_w ||w - a||_2^2 + lambda*||w||_1^2 (a: d-by-1)
    def search(a, lamd):  # assume: a_1 >= a_2 >= ... >= a_d >= 0
        tau, mu = len(a), np.sum(a) / len(a)
        while tau > 1 and a[tau - 1] - (lamd * tau / (1 + lamd * tau)) * mu < 0:
            mu = tau / (tau - 1) * mu - 1 / (tau - 1) * a[tau - 1]
            tau -= 1
        return tau, mu

    if np.sqrt(np.sum(a ** 2)) < eps:  # ||a||_2 = 0
        return np.zeros(a.shape)
    S = np.argsort(np.abs(a))[::-1]  # descending order w.r.t |a|: |a_S1| >= |a_S2| >= ... >= |a_Sd|
    tau, mu = search(np.abs(a)[S], lamd)
    w = np.sign(a) * np.maximum(np.abs(a) - (lamd * tau / (1 + lamd * tau)) * mu, 0)
    return w


def truncated_ratio_maximization(model, args, device, prior=False):
    """
    Compute the UAP with the truncated ratio maximization.
    Return a single UAP tensor.
    """

    max_iter = 10000
    size = args.delta_size

    sat_threshold = 0.00001
    sat_prev = 0
    sat = 0
    sat_change = 0
    sat_min = 0.5
    sat_should_rescale = False

    iter_since_last_fooling = 0
    iter_since_last_best = 0
    best_fooling_rate = 0
    iter_num = 0

    xi_min = -args.epsilon
    xi_max = args.epsilon
    delta = (xi_min - xi_max) * torch.rand((1, 3, size, size), device=device) + xi_max
    best_uap = delta
    delta.requires_grad = True

    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")

    model_layer_length = len(get_conv_layers(model))

    p_rate = int(args.p_rate * model_layer_length)
    n_rate = int(args.n_rate * model_layer_length)
    w_p_rate_org = np.expand_dims(np.concatenate((np.ones(p_rate), np.zeros(model_layer_length - p_rate))), axis=0)
    w_n_rate_org = np.expand_dims(np.concatenate((np.ones(n_rate), np.zeros(model_layer_length - n_rate))), axis=0)
    if prior == 'agg':
        w_p_rate_org = np.vstack((w_p_rate_org, w_p_rate_org))
        w_n_rate_org = np.vstack((w_n_rate_org, w_n_rate_org))
    w_p_rate = w_p_rate_org
    w_n_rate = w_n_rate_org
    w_p_rate_ema = w_p_rate_org
    w_n_rate_ema = w_n_rate_org

    optimizer = optim.Adam([delta], lr=args.uap_lr)

    val_loader, _ = get_data_loader(args.val_dataset_name, batch_size=args.batch_size, shuffle=False, seed=args.seed)

    norm_rate = min(args.p_rate, args.n_rate)

    for i in tqdm(range(max_iter)):
        iter_num += 1
        iter_since_last_fooling += 1
        optimizer.zero_grad()
        # Sample artificial images from Gaussian or jigsaw distributions.
        if prior != None:

            if prior == 'gauss':
                args.std = curriculum_strategy_gauss(iter_num, args)
                random_batch = get_gauss_prior(args=args)

            elif prior == 'jigsaw':
                if args.surrogate_model == 'resnet152':
                    args.fre = curriculum_strategy_jigsaw_resnet152(iter_num, args)
                elif args.surrogate_model == 'googlenet':
                    args.fre = curriculum_strategy_jigsaw_googlenet(iter_num, args)
                else:
                    args.fre = curriculum_strategy_jigsaw(iter_num, args)
                random_batch = get_jigsaw(delta, args, filter=True)
            elif prior == 'agg':
                args.std = curriculum_strategy_gauss(iter_num, args)
                random_batch = get_gauss_prior(args=args)
                if iter_num > 400:
                    args.fre = curriculum_strategy_jigsaw(iter_num, args)
                    random_batch_j = get_jigsaw(delta, args, filter=True)
                    random_batch = torch.cat((random_batch,random_batch_j),dim=0)


            if random_batch != None:
                example_prior = delta + random_batch.to(device)
            else:
                example_prior = delta
        else:
            example_prior = delta
        if w_p_rate_org.shape[0] != example_prior.shape[0]:
            w_p_rate = np.vstack((w_p_rate, w_p_rate))
            w_n_rate = np.vstack((w_n_rate, w_n_rate))
            w_p_rate_org = np.vstack((w_p_rate_org, w_p_rate_org))
            w_n_rate_org = np.vstack((w_n_rate_org, w_n_rate_org))
            w_p_rate_ema = np.vstack((w_p_rate_ema, w_p_rate_ema))
            w_n_rate_ema = np.vstack((w_n_rate_ema, w_n_rate_ema))

        w_p_rate = torch.as_tensor(w_p_rate).to(device)
        w_n_rate = torch.as_tensor(w_n_rate).to(device)
        p_loss, n_loss, loss_list_p, loss_list_n = l2_layer_loss(model, example_prior, args, device,w_p_rate,w_n_rate,norm_rate,False)
        loss_list_p = loss_list_p.clone().detach().cpu().numpy()
        loss_list_n = loss_list_n.clone().detach().cpu().numpy()
        w_p_rate = w_p_rate.clone().detach().cpu().numpy()
        w_n_rate = w_n_rate.clone().detach().cpu().numpy()
        for w_i in range(len(w_p_rate_org)):
            w_p_rate[w_i] = prox_ell12(w_p_rate_org[w_i] + args.p_lam / (2 * args.w_gamma) * loss_list_p[w_i], args.w_beta / args.w_gamma)
            w_n_rate[w_i] = prox_ell12(w_n_rate_org[w_i] - args.n_lam / (2 * args.w_gamma) * loss_list_n[w_i], args.w_beta / args.w_gamma)


        w_p_rate = w_p_rate_ema * args.beta_p + w_p_rate * (1 - args.beta_p)
        w_n_rate = w_n_rate_ema * args.beta_n + w_n_rate * (1 - args.beta_n)
        w_p_rate_ema = w_p_rate
        w_n_rate_ema = w_n_rate

        w_p_rate = torch.as_tensor(w_p_rate).to(device)
        w_n_rate = torch.as_tensor(w_n_rate).to(device)
        loss = l2_layer_loss(model, example_prior, args, device, w_p_rate,w_n_rate, norm_rate,sign=True)
        w_p_rate = w_p_rate.clone().detach().cpu().numpy()
        w_n_rate = w_n_rate.clone().detach().cpu().numpy()
        loss.backward()

        optimizer.step()

        # Clip the UAP to satisfy the restrain of the infinite norm
        with torch.no_grad():
            delta.clamp_(xi_min, xi_max)

        # Compute rate of saturation on a clamped UAP
        sat_prev = np.copy(sat)
        sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
        sat_change = np.abs(sat - sat_prev)

        if sat_change < sat_threshold and sat > sat_min:
            if debug:
                print(
                    f"Saturated delta in iter {i} with {sat} > {sat_min}\nChange in saturation: {sat_change} < {sat_threshold}\n")
            sat_should_rescale = True

        # fooling rate is measured every 200 iterations if saturation threshold is crossed
        # otherwise, fooling rate is measured every 400 iterations
        if iter_since_last_fooling > 400 or (sat_should_rescale and iter_since_last_fooling > 200):
            iter_since_last_fooling = 0

            current_fooling_rate = get_fooling_rate(model, torch.clamp(delta, xi_min, xi_max), val_loader, device)
            if current_fooling_rate > best_fooling_rate:
                best_fooling_rate = current_fooling_rate
                best_uap = delta.clone().detach()
            else:
                iter_since_last_best += 1

            # if the best fooling rate has not been overcome after patience_interval iterations
            # then training is considered complete
            if iter_since_last_best >= args.patience_interval:
                break

        if sat_should_rescale:
            # if the UAP is saturated, then compress it
            if iter_since_last_best < args.patience_interval - 1:
                with torch.no_grad():
                    delta.data = delta.data / 2
            else:
                with torch.no_grad():
                    delta.data = delta.data * 0.8
            sat_should_rescale = False

    return delta, best_uap, best_fooling_rate
