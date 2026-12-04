import torch
import torch.nn as nn


# -------- PRUNING FUNCTION 1 --------

@torch.no_grad()
def prune_geglu_ffn(ff, ratio=0.20, alignment=32):
    """
    Structurally prune a GEGLU feed-forward network.

    Input and output dimensions remain unchanged.
    """

    if not 0 <= ratio < 1:
        raise ValueError("ratio must be in [0, 1)")

    if ratio == 0:
        return 0

    proj_in = ff.net[0].proj
    proj_out = ff.net[2]

    if not isinstance(proj_in, nn.Linear):
        return 0

    if not isinstance(proj_out, nn.Linear):
        return 0

    hidden_dim = proj_out.in_features

    # GEGLU has separate value and gate projections.
    if proj_in.out_features != 2 * hidden_dim:
        return 0

    device = proj_in.weight.device
    dtype = proj_in.weight.dtype

    # Calculate importance scores in FP32.
    value_weights = proj_in.weight[:hidden_dim].float()
    gate_weights = proj_in.weight[hidden_dim:].float()

    value_score = value_weights.norm(p=2, dim=1)
    gate_score = gate_weights.norm(p=2, dim=1)

    output_score = proj_out.weight.float().norm(
        p=2, dim=0
    )

    importance = (
        value_score + gate_score
    ) * output_score

    # Retain hardware-friendly dimensions.
    keep_count = int(hidden_dim * (1 - ratio))
    keep_count = max(
        alignment,
        (keep_count // alignment) * alignment
    )
    keep_count = min(keep_count, hidden_dim)

    keep_indices = torch.topk(
        importance,
        keep_count
    ).indices.sort().values

    # Retain matching GEGLU value and gate neurons.
    input_indices = torch.cat([
        keep_indices,
        keep_indices + hidden_dim
    ])

    # Construct physically smaller layers.
    new_proj_in = nn.Linear(
        proj_in.in_features,
        2 * keep_count,
        bias=proj_in.bias is not None,
        device=device,
        dtype=dtype
    )

    new_proj_out = nn.Linear(
        keep_count,
        proj_out.out_features,
        bias=proj_out.bias is not None,
        device=device,
        dtype=dtype
    )

    new_proj_in.weight.copy_(
        proj_in.weight[input_indices]
    )

    if proj_in.bias is not None:
        new_proj_in.bias.copy_(
            proj_in.bias[input_indices]
        )

    new_proj_out.weight.copy_(
        proj_out.weight[:, keep_indices]
    )

    if proj_out.bias is not None:
        new_proj_out.bias.copy_(proj_out.bias)

    new_proj_in.train(proj_in.training)
    new_proj_out.train(proj_out.training)

    ff.net[0].proj = new_proj_in
    ff.net[2] = new_proj_out

    return hidden_dim - keep_count


# -------- PRUNING FUNCTION 2 --------

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def prune_unet_ffn(unet, ratio=0.20, region="all"):

    before = count_parameters(unet)

    for name, module in list(unet.named_modules()):

        if module.__class__.__name__ != "FeedForward":
            continue

        if region != "all" and not name.startswith(region):
            continue

        removed = prune_geglu_ffn(
            module,
            ratio=ratio
        )

        if removed > 0:
            print(f"{name}: removed {removed} neurons")

    after = count_parameters(unet)

    print(f"Original parameters: {before:,}")
    print(f"Pruned parameters:   {after:,}")

    reduction = 100 * (before - after) / before

    print(f"Parameter reduction: {reduction:.2f}%")

    return unet
