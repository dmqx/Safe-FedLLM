"""Federated client sampling, server optimizers and robust aggregation."""

import copy
import math
import random
from functools import reduce

import numpy as np
import torch
import torch.nn.functional as F


def get_clients_this_round(fed_args, round):
    if (fed_args.fed_alg).startswith('local'):
        clients_this_round = [int((fed_args.fed_alg)[-1])]
    else:
        if fed_args.num_clients < fed_args.sample_clients:
            clients_this_round = list(range(fed_args.num_clients))
        else:
            random.seed(round)
            clients_this_round = sorted(random.sample(range(fed_args.num_clients), fed_args.sample_clients))
    return clients_this_round


def global_aggregate(fed_args, global_dict, local_dict_list, sample_num_list, clients_this_round,
                     round_idx, proxy_dict=None, opt_proxy_dict=None, auxiliary_info=None):
    """Aggregate in client order, retaining each algorithm's original weighting rule."""
    algorithm = fed_args.fed_alg
    models = [local_dict_list[c] for c in clients_this_round]
    auxiliary = None
    if algorithm in ("fedadam", "fedyogi"):
        _adaptive_update(fed_args, global_dict, models, round_idx, proxy_dict, opt_proxy_dict)
    elif algorithm == "median":
        _median(global_dict, models)
    elif algorithm == "trimmedmean":
        _trimmed_mean(global_dict, models)
    elif algorithm == "krum":
        _krum(global_dict, models, _attacker_count(fed_args))
    elif algorithm == "foolsgold":
        _foolsgold(global_dict, models)
    elif algorithm == "dnc":
        _dnc(global_dict, models, _attacker_count(fed_args))
    elif algorithm == "residual":
        global_dict, _ = IRLS_aggregation_split_restricted(models, 2.0, 0.05)
    elif algorithm == "lasa":
        _lasa(global_dict, models, fed_args)
    elif algorithm == "flame":
        _flame(global_dict, models)
    else:
        weights = [sample_num_list[c] for c in clients_this_round]
        if algorithm == "fedavgm":
            _fedavgm(fed_args, global_dict, models, weights, round_idx, proxy_dict)
        else:
            _fedavg(global_dict, models, weights)
            if algorithm == "scaffold":
                auxiliary = _update_auxiliary(auxiliary_info, clients_this_round, fed_args.num_clients)

    return global_dict, auxiliary


def _fedavg(global_dict, models, weights):
    total = sum(weights)
    for key in global_dict:
        global_dict[key] = sum(model[key] * weight / total for model, weight in zip(models, weights))


def _update_auxiliary(auxiliary_info, clients, num_clients):
    auxiliary, deltas = auxiliary_info
    for key in auxiliary:
        auxiliary[key] += sum(deltas[c][key] for c in clients) / num_clients
    return auxiliary


def _momentum(args, proxy, key, delta, round_idx):
    if round_idx > 0:
        return args.fedopt_beta1 * proxy[key] + (1 - args.fedopt_beta1) * delta
    return delta


def _fedavgm(args, global_dict, models, weights, round_idx, proxy):
    total = sum(weights)
    for key, base in global_dict.items():
        delta = sum((model[key] - base) * weight / total for model, weight in zip(models, weights))
        proxy[key] = _momentum(args, proxy, key, delta, round_idx)
        global_dict[key] = base + proxy[key]


def _adaptive_update(args, global_dict, models, round_idx, proxy, second_moment):
    # FedAdam and FedYogi average client deltas uniformly.
    beta2 = args.fedopt_beta2
    for key, prev in second_moment.items():
        delta = sum(model[key] - global_dict[key] for model in models) / len(models)
        proxy[key] = _momentum(args, proxy, key, delta, round_idx)
        square = torch.square(proxy[key])
        if args.fed_alg == "fedyogi":
            second_moment[key] = prev - (1 - beta2) * square * torch.sign(prev - square)
        else:
            second_moment[key] = beta2 * prev + (1 - beta2) * square
        denominator = torch.sqrt(second_moment[key]) + args.fedopt_tau
        global_dict[key] += args.fedopt_eta * torch.div(proxy[key], denominator)


def _median(global_dict, models):
    for key in models[0]:
        global_dict[key] = torch.stack([model[key] for model in models]).median(dim=0).values


def _trimmed_mean(global_dict, models):
    for key in global_dict:
        stacked = torch.stack([model[key] for model in models])
        ordered = stacked.reshape(len(models), -1).sort(dim=0).values
        mean = ordered[1:-1].float().mean(dim=0).type(stacked.dtype)
        global_dict[key] = mean.reshape(stacked.shape[1:])


def _attacker_count(args):
    return round(args.sample_clients * sum(args.malicious_num_clients) / args.num_clients)


def get_weight(model_weight):
    return torch.cat([value.reshape(-1).float() for value in model_weight.values()])


def _unpack_weights(global_dict, template, vector):
    offset = 0
    for key, param in template.items():
        end = offset + param.numel()
        global_dict[key] = vector[offset:end].reshape(param.shape)
        offset = end


def _krum(global_dict, models, attackers):
    weights = torch.stack([get_weight(model) for model in models])
    result, _ = get_krum(weights, attackers)
    _unpack_weights(global_dict, models[-1], result.reshape(-1))


def get_krum(inputs, attacker_num=1):
    inputs = inputs.unsqueeze(0).permute(0, 2, 1)
    n = inputs.shape[-1]
    k = n - attacker_num - 1

    x = inputs.permute(0, 2, 1)

    cdist = torch.cdist(x, x, p=2)
    # find the k+1 nbh of each point
    nbhDist, nbh = torch.topk(cdist, k + 1, largest=False)
    # the point closest to its nbh
    i_star = torch.argmin(nbhDist.sum(2))
    mkrum = inputs[:, :, nbh[:, i_star, :].view(-1)].mean(2, keepdims=True)
    return mkrum, nbh[:, i_star, :].view(-1)


def _flat_updates(models, global_dict):
    base = get_weight(global_dict).unsqueeze(0)
    updates = [get_weight(model).unsqueeze(0) - base for model in models]
    return torch.cat(updates, dim=0), base


def get_update_static(local_dict_list, global_dict):
    """Provide full statistics for callers that need them."""
    updates, base = _flat_updates(local_dict_list, global_dict)
    std, mean = torch.std_mean(updates, unbiased=False, dim=0)
    return mean, std, updates, base


def _foolsgold(global_dict, models):
    updates, base = _flat_updates(models, global_dict)
    result, _ = get_foolsgold(updates, base)
    _unpack_weights(global_dict, models[-1], result)


def _dnc(global_dict, models, attackers):
    updates, base = _flat_updates(models, global_dict)
    _, weights = do_dnc(updates, m=attackers)
    print("===> DnC Aggregation:", weights)
    result = foolsgold_wv_update(weights, updates, base)
    _unpack_weights(global_dict, models[0], result)


def get_foolsgold(grads, global_weight):
    n_clients = grads.shape[0]
    grads_norm = F.normalize(grads, dim=1)
    device = grads.device
    cs = torch.mm(grads_norm, grads_norm.T)
    cs = cs - torch.eye(n_clients, device=device)
    maxcs, _ = torch.max(cs, axis=1)

    # pardoning
    for i in range(n_clients):
        for j in range(n_clients):
            if i == j:
                continue
            if maxcs[i] < maxcs[j]:
                cs[i][j] = cs[i][j] * maxcs[i] / maxcs[j]
    maxcs_2, _ = torch.max(cs, axis=1)
    wv = 1 - maxcs_2

    wv[wv > 1] = 1
    wv[wv < 0] = 0

    # Rescale so that max value is wv
    wv = wv / torch.max(wv)
    wv[(wv == 1)] = 0.99

    # Logit function
    eps = 1e-8  # Add a small constant to prevent division by zero
    wv = torch.log(wv / (1 - wv + eps)) + 0.5
    wv[(torch.isinf(wv) + wv > 1)] = 1
    wv[(wv < 0)] = 0
    return foolsgold_wv_update(wv, grads, global_weight), wv


def foolsgold_wv_update(wv, grads, global_weight):
    selected = [global_weight + wv[i] * grads[i] for i in range(grads.shape[0]) if wv[i] != 0]
    return torch.cat(selected).mean(0, keepdims=True).view(-1)


def do_dnc(grad_vec, niters=1, c=1, b=10000, m=2, n=10):
    """
    For all these datasets, we set niters, c, and b in Algorithm 2 to 1, 1, and 10,000, respectively
    """
    n = grad_vec.shape[0]
    d = grad_vec.shape[1]
    I_good = []
    for _ in range(niters):
        r = torch.randperm(d)[:b]
        r = r.sort().values
        s_grad_vec = grad_vec[:,r] # n,b
        mu = s_grad_vec.mean(dim=0) #  1,b
        grad_c = s_grad_vec - mu
        svd_res = torch.linalg.svd(grad_c)
        v = svd_res.Vh[0] # top right singular eigenvector, (n)
        outlier_score = torch.Tensor([torch.dot(s_grad_vec[j]-mu, v).pow(2) for j in range(n)])
        i_good = outlier_score.sort().indices
        I = i_good[:n-c*m]
        I_good.append(set(I.tolist()))
    I_final = set.intersection(*I_good)
    I_final = torch.LongTensor(list(I_final))
    wvs = torch.zeros(n)
    for i in I_final:
        wvs[i] = 1
    return I_final, wvs


# LASA

def _model_updates(global_dict, models):
    return [{key: value - global_dict[key] for key, value in model.items()} for model in models]


def dict_to_vec(net_dict, keys):
    return torch.cat([net_dict[key].reshape(-1) for key in keys])


@torch.no_grad()
def vec_to_dict_(vec, net_dict, keys):
    pointer = 0
    for key in keys:
        param = net_dict[key]
        num_param = param.numel()
        param.copy_(vec[pointer:pointer + num_param].view_as(param))
        pointer += num_param


@torch.no_grad()
def _sparsify(update, keys, sparsity):
    if not keys or sparsity == 0.0:
        return
    scores = torch.cat([update[key].abs().flatten() for key in keys])
    count = int(len(scores) * (1 - sparsity))
    threshold = torch.topk(scores, count, sorted=True).values[-1]
    for key in keys:
        update[key].mul_((update[key].abs() > threshold).float())


@torch.no_grad()
def robust_zscore_mask(x, thr):
    med = x.median()
    std = x.std(unbiased=False)
    z = (x - med).abs() / std
    return z < thr


@torch.no_grad()
def layer_sign_score(t, sparsity):
    s = torch.sign(t)
    nz = s != 0
    denom = nz.sum().clamp_min(1)
    balance = s.sum() / denom
    return 0.5 * (1 + balance * (1 - sparsity))


def _lasa(global_dict, models, args):
    sparsity = getattr(args, "sparsity", 0.3)
    lambda_n = getattr(args, "lambda_n", 1.0)
    lambda_s = getattr(args, "lambda_s", 1.0)
    keys = [key for key, value in global_dict.items()
            if "num_batches_tracked" not in key and torch.is_floating_point(value)]
    mask_keys = [key for key in keys if global_dict[key].ndim in (2, 4)]
    updates = [u for u in _model_updates(global_dict, models) if not any(torch.isnan(u[k]).any() for k in keys)]
    if not updates:
        return

    flat = torch.stack([dict_to_vec(u, keys) for u in updates], dim=0)
    norms = torch.norm(flat, dim=1).reshape(-1, 1)
    limit = norms.median(dim=0).values.item()
    clipped = (flat / norms) * torch.clamp(norms, 0, limit)
    for update, vector in zip(updates, clipped):
        vec_to_dict_(vector, update, keys)
        _sparsify(update, mask_keys, sparsity)

    for key in mask_keys:
        grads = torch.stack([u[key] for u in updates], dim=0)
        norms = grads.float().reshape(len(updates), -1).norm(dim=1)
        scores = torch.stack([layer_sign_score(u[key], sparsity) for u in updates], dim=0)
        benign = robust_zscore_mask(norms, lambda_n) & robust_zscore_mask(scores, lambda_s)
        idx = benign.nonzero(as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            idx = torch.arange(len(updates), device=grads.device)
        with torch.no_grad():
            global_dict[key].add_(grads[idx].mean(dim=0))


# FLAME

def _lora_vector(model):
    return torch.cat([value.view(-1) for key, value in model.items() if "lora_" in key])


def _flame(global_dict, models):
    import hdbscan

    updates = _model_updates(global_dict, models)
    vectors = [_lora_vector(model) for model in models]
    cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6).to(vectors[0].device)
    distances = [[(1 - cos(x, y)).item() for y in vectors] for x in vectors]
    labels = hdbscan.HDBSCAN(
        min_cluster_size=len(models) // 2 + 1, min_samples=1, allow_single_cluster=True
    ).fit(distances).labels_
    if labels.max() < 0:
        benign = list(range(len(models)))
    else:
        largest = np.bincount(labels[labels >= 0]).argmax()
        benign = np.flatnonzero(labels == largest).tolist()

    norms = np.array([torch.norm(_lora_vector(update), p=2).item() for update in updates])
    clip_value = np.median(norms)
    for i in benign:
        gamma = clip_value / norms[i]
        if gamma < 1:
            for key in updates[i]:
                if key.split(".")[-1] != "num_batches_tracked":
                    updates[i][key] *= gamma

    for key in global_dict:
        if key.split(".")[-1] == "num_batches_tracked":
            global_dict[key] = updates[benign[0]][key]
            continue
        total = updates[benign[0]][key].clone()
        for i in benign[1:]:
            total = total + updates[i][key]
        global_dict[key] += total / len(benign)

    for key, value in global_dict.items():
        if key.split(".")[-1] != "num_batches_tracked":
            noise = copy.deepcopy(value).normal_(mean=0, std=0.001 * clip_value)
            value += noise


# Residual-based reweighting

def IRLS_aggregation_split_restricted(local_dict_list, LAMBDA=2, thresh=0.1):
    SHARD_SIZE = 2000
    w = list(local_dict_list)

    w_med = copy.deepcopy(w[0])

    device = w[0][list(w[0].keys())[0]].device
    reweight_sum = torch.zeros(len(w)).to(device)

    for k in w_med.keys():
        shape = w_med[k].shape
        if len(shape) == 0:
            continue
        total_num = reduce(lambda x, y: x * y, shape)
        y_list = torch.FloatTensor(len(w), total_num).to(device)
        for i in range(len(w)):
            y_list[i] = torch.reshape(w[i][k], (-1,))
        transposed_y_list = torch.t(y_list)
        y_result = torch.zeros_like(transposed_y_list)

        if total_num < SHARD_SIZE:
            reweight, restricted_y = reweight_algorithm_restricted(transposed_y_list, LAMBDA, thresh)
            reweight_sum += reweight.sum(dim=0)
            y_result = restricted_y
        else:
            num_shards = int(math.ceil(total_num / SHARD_SIZE))
            for i in range(num_shards):
                y = transposed_y_list[i * SHARD_SIZE : (i + 1) * SHARD_SIZE, ...]
                reweight, restricted_y = reweight_algorithm_restricted(y, LAMBDA, thresh)
                reweight_sum += reweight.sum(dim=0)
                y_result[i * SHARD_SIZE : (i + 1) * SHARD_SIZE, ...] = restricted_y

        # put restricted y back to w
        y_result = torch.t(y_result)
        for i in range(len(w)):
            w[i][k] = y_result[i].reshape(w[i][k].shape).to(device)

    reweight_sum = reweight_sum / reweight_sum.max()
    reweight_sum = reweight_sum * reweight_sum
    w_med, reweight = weighted_average(w, reweight_sum)

    return w_med, reweight


def reweight_algorithm_restricted(y, LAMBDA, thresh):
    num_models = y.shape[1]
    total_num = y.shape[0]
    slopes, intercepts = repeated_median(y)
    X_pure = y.sort()[1].sort()[1].type(torch.float)

    # calculate H matrix
    X_pure = X_pure.unsqueeze(2)
    X = torch.cat((torch.ones(total_num, num_models, 1).to(y.device), X_pure), dim=-1)
    X_X = torch.matmul(X.transpose(1, 2), X)
    X_X = torch.matmul(X, torch.inverse(X_X))
    H = torch.matmul(X_X, X.transpose(1, 2))
    diag = torch.eye(num_models).repeat(total_num, 1, 1).to(y.device)
    processed_H = (torch.sqrt(1 - H) * diag).sort()[0][..., -1]
    K = torch.FloatTensor([LAMBDA * np.sqrt(2.0 / num_models)]).to(y.device)

    beta = torch.cat(
        (
            intercepts.repeat(num_models, 1).transpose(0, 1).unsqueeze(2),
            slopes.repeat(num_models, 1).transpose(0, 1).unsqueeze(2),
        ),
        dim=-1,
    )
    line_y = (beta * X).sum(dim=-1)
    residual = y - line_y
    M = median_opt(residual.abs().sort()[0][..., 1:])
    tau = 1.4826 * (1 + 5 / (num_models - 1)) * M + 1e-7
    e = residual / tau.repeat(num_models, 1).transpose(0, 1)
    reweight = processed_H / e * torch.max(-K, torch.min(K, e / processed_H))
    reweight[reweight != reweight] = 1
    reweight_std = reweight.std(dim=1)  # its standard deviation
    reshaped_std = torch.t(reweight_std.repeat(num_models, 1))
    reweight_regulized = reweight * reshaped_std  # reweight confidence by its standard deviation

    restricted_y = y * (reweight >= thresh) + line_y * (reweight < thresh)
    return reweight_regulized, restricted_y


def median_opt(input):
    shape = input.shape
    input = input.sort()[0]
    if shape[-1] % 2 != 0:
        output = input[..., int((shape[-1] - 1) / 2)]
    else:
        output = (input[..., int(shape[-1] / 2 - 1)] + input[..., int(shape[-1] / 2)]) / 2.0
    return output


def repeated_median(y):
    eps = np.finfo(float).eps
    num_models = y.shape[1]
    total_num = y.shape[0]
    y = y.sort()[0]
    yyj = y.repeat(1, 1, num_models).reshape(total_num, num_models, num_models)
    yyi = yyj.transpose(-1, -2)
    xx = torch.FloatTensor(range(num_models)).to(y.device)
    xxj = xx.repeat(total_num, num_models, 1)
    xxi = xxj.transpose(-1, -2) + eps

    diag = torch.Tensor([float("Inf")] * num_models).to(y.device)
    diag = torch.diag(diag).repeat(total_num, 1, 1)

    dividor = xxi - xxj + diag
    slopes = (yyi - yyj) / dividor + diag
    slopes, _ = slopes.sort()
    slopes = median_opt(slopes[:, :, :-1])
    slopes = median_opt(slopes)

    # get intercepts (intercept of median)
    yy_median = median_opt(y)
    xx_median = [(num_models - 1) / 2.0] * total_num
    xx_median = torch.Tensor(xx_median).to(y.device)
    intercepts = yy_median - slopes * xx_median

    return slopes, intercepts


def weighted_average(w_list, weights):
    w_avg = copy.deepcopy(w_list[0])
    weights = weights / weights.sum()
    assert len(weights) == len(w_list)
    for k in w_avg.keys():
        w_avg[k] = 0
        for i in range(0, len(w_list)):
            w_avg[k] += w_list[i][k] * weights[i]
    return w_avg, weights
