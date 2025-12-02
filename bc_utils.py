import torch.nn.functional as F
import torch
import re
import numpy as np

def move_to_opts(vocab, full_move, return_index = False):
    (main, aux, num), idx = full_move
    main = vocab[main]
    if aux:
        add = []
        for a in aux.split(','):
            try:
                add.append(vocab[a])
            except:
                print(aux)
    else:
        add = [0]

    if return_index:
        return main, add, np.array(num), idx
    else:
        return main, add, np.array(num)

def expectile_loss(diff, tau = 0.7):
    w = torch.where(diff >= 0, tau, 1-tau)
    return (w*diff.pow(2)).mean()



def compute_action_loss(logits, targets, mask, weights = None):
    logits = logits.reshape(logits.size(0)*logits.size(1), -1)
    targets = targets.view(-1).to(logits.device)
    mask = mask.view(-1).to(logits.device)
    logits = logits[mask]
    targets = targets[mask]
    assert (targets >= 0).all()
    assert logits[torch.arange(targets.size(0)),targets].isinf().sum() == 0
    loss = F.cross_entropy(logits, targets, reduction = "none")
    if weights is not None:
        weights = weights.view(-1).to(logits.device)
        weights = weights[mask]
        loss = (loss * weights).sum()/(weights.sum()+1e-8)
    else:
        loss = loss.mean()

    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        top1 = ((preds == targets)).float().mean()

        top2_idx = torch.topk(logits, k=2, dim=-1).indices 
        top2 = (top2_idx == targets.unsqueeze(1)).any(dim=1).float().mean()


    return loss, top1, top2

def compute_value_loss(values, rewards, mask, use_expectile_loss = False):
    mask = mask.to(values.device)
    values = values.squeeze(-1)
    values = values[mask]
    rewards = rewards[mask].to(values.device)
    if use_expectile_loss:
        diff = rewards-torch.sigmoid(values)
        loss = expectile_loss(diff)
    else:
        loss = F.binary_cross_entropy_with_logits(values, rewards)
    with torch.no_grad():
        prob = torch.sigmoid(values)
    return loss, prob.detach()

def turn_to_actions(turn):
    turn = turn.item()
    moves = re.findall(r"<move>\s+(\w+)", turn)
    switches = re.findall(r"<switch>\s+(\w+)", turn)
    movesets = re.findall(r"<moveset>\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", turn)

    return moves, switches, movesets