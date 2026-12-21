"""The oracle of the trainings (Language.md 8.14): PyTorch's own layers, losses and optimizers on the same data, starts and
seeds, in float64. Nothing here reads moqui-math. Run it where PyTorch is installed and keep its output as training.json:

    podman run --rm -v "$PWD/test/fixtures/training:/w:ro" <an image with torch> python -I /w/training.py > training.json
"""
import json
import sys

import torch

torch.set_default_dtype(torch.float64)
torch.use_deterministic_algorithms(True)


def data(rows, cols, k, scale=8.0):
    """Numbers in [-1, 1] that need no generator."""
    return torch.tensor([[((i * cols + j) * 37 + k * 11) % 17 - 8 for j in range(cols)] for i in range(rows)]) / scale


def train(params, loss_of, n, optimizer, epochs, batch=None, seed=42, shuffle=True, module=None, scheduler=None,
          per="epoch", clip_norm=None, clip_value=None):
    """A plain training loop. `loss_of(rows)` is the loss on those rows; without a batch, on all of them. `module` is what
    tells a training from an evaluation, `scheduler(optimizer)` makes the scheduler of the learning rate, stepped after each
    epoch (`per="epoch"`), after each epoch with the loss on all the rows (`"loss"`, ReduceLROnPlateau) or after each step
    (`"step"`, OneCycleLR). The gradients are clipped by value, then by norm, before each step. `curve` is, for each
    epoch, the epoch, the loss on all the rows after it, in evaluation, and the learning rate of its last step."""
    module = module or torch.nn.Identity()
    torch.manual_seed(seed)
    everything = torch.arange(n)
    module.eval()
    before = loss_of(everything).item()
    module.train()
    steps = 0
    curve = []
    lr_of = scheduler(optimizer) if scheduler else None
    for epoch in range(1, epochs + 1):
        if batch is None:
            parts = [everything]
        else:
            parts = (torch.randperm(n) if shuffle else everything).split(batch)
        for rows in parts:
            optimizer.zero_grad()
            loss_of(rows).backward()
            if clip_value:
                torch.nn.utils.clip_grad_value_(list(params.values()), clip_value)
            if clip_norm:
                torch.nn.utils.clip_grad_norm_(list(params.values()), clip_norm)
            rate = optimizer.param_groups[0]["lr"]
            optimizer.step()
            steps += 1
            if lr_of and per == "step":
                lr_of.step()
        module.eval()
        with torch.no_grad():
            curve.append([epoch, loss_of(everything).item(), rate])
        module.train()
        if lr_of and per == "epoch":
            lr_of.step()
        if lr_of and per == "loss":
            lr_of.step(curve[-1][1])
    module.eval()
    return {"before": before, "objective": loss_of(everything).item(), "steps": steps, "curve": curve,
            **{k: p.detach().tolist() for k, p in params.items()}}


def leaf(t):
    return t.clone().requires_grad_(True)


out = {"torch": torch.__version__}

# a regression, all the rows at each step, Sgd with momentum and weight decay, from 0
X, y = data(10, 3, 1), data(10, 1, 2)[:, 0]
w, b = leaf(torch.zeros(3)), leaf(torch.zeros(()))
out["regression"] = {
    "X": X.tolist(), "y": y.tolist(),
    "expected": train({"w": w, "b": b}, lambda r: torch.nn.functional.mse_loss(X[r] @ w + b, y[r]), 10,
                      torch.optim.SGD([w, b], lr=0.1, momentum=0.9, weight_decay=0.01), 20)}

# two layers and a cross entropy, batches of 4 of 10 rows (the last holds 2) in the order of the seed, Adam
classes = torch.tensor([0, 1, 2, 1, 0, 2, 2, 1, 0, 1])
Y = torch.nn.functional.one_hot(classes, 3).to(torch.float64)
U0, V0 = data(3, 5, 3), data(5, 3, 4)
U, u, V, v = leaf(U0), leaf(torch.zeros(5)), leaf(V0), leaf(torch.zeros(3))
out["net"] = {
    "X": X.tolist(), "Y": Y.tolist(), "U0": U0.tolist(), "V0": V0.tolist(),
    "expected": train({"U": U, "u": u, "V": V, "v": v},
                      lambda r: torch.nn.functional.cross_entropy(torch.relu(X[r] @ U + u) @ V + v, classes[r]), 10,
                      torch.optim.Adam([U, u, V, v], lr=0.01), 50, batch=4, seed=7)}

# a classifier whose loss is a sum, batches in the order of the rows, AdamW
c = torch.tensor([1.0, 0, 1, 1, 0, 0, 1, 0, 1, 0])
w, b = leaf(torch.full((3,), 0.5)), leaf(torch.tensor(0.25))
out["classifier"] = {
    "X": X.tolist(), "c": c.tolist(),
    "expected": train({"w": w, "b": b},
                      lambda r: torch.nn.functional.binary_cross_entropy_with_logits(X[r] @ w + b, c[r], reduction="sum"),
                      10, torch.optim.AdamW([w, b], lr=0.05, weight_decay=0.1, betas=(0.8, 0.99), eps=1e-6), 15,
                      batch=3, shuffle=False)}

# the network again with dropout, on its data (torch draws the order of an epoch, then a mask at each step), and the loss
# written with one: `before` and `objective` are without it
U, u, V, v = leaf(U0), leaf(torch.zeros(5)), leaf(V0), leaf(torch.zeros(3))
drop = torch.nn.Dropout(0.3)


def dropped(r):
    return torch.nn.functional.cross_entropy(drop(torch.relu(X[r] @ U + u)) @ V + v, classes[r], label_smoothing=0.1)


out["dropped"] = {
    "X": X.tolist(), "y": (classes + 1).tolist(), "U0": U0.tolist(), "V0": V0.tolist(),
    "expected": train({"U": U, "u": u, "V": V, "v": v}, dropped, 10, torch.optim.Adam([U, u, V, v], lr=0.01), 12,
                      batch=4, seed=7, module=drop)}

# the learning rate over the epochs: the network with Sgd and a rate halved every 3 epochs, the regression with Adam and half
# a cosine, the classifier with AdamW and a rate times 0.9 every epoch
U, u, V, v = leaf(U0), leaf(torch.zeros(5)), leaf(V0), leaf(torch.zeros(3))
out["stepped"] = {
    "X": X.tolist(), "Y": Y.tolist(), "U0": U0.tolist(), "V0": V0.tolist(),
    "expected": train({"U": U, "u": u, "V": V, "v": v},
                      lambda r: torch.nn.functional.cross_entropy(torch.relu(X[r] @ U + u) @ V + v, classes[r]), 10,
                      torch.optim.SGD([U, u, V, v], lr=0.2, momentum=0.9), 10, batch=4, seed=7,
                      scheduler=lambda o: torch.optim.lr_scheduler.StepLR(o, step_size=3, gamma=0.5))}
w, b = leaf(torch.zeros(3)), leaf(torch.zeros(()))
out["cosine"] = {
    "X": X.tolist(), "y": y.tolist(),
    "expected": train({"w": w, "b": b}, lambda r: torch.nn.functional.mse_loss(X[r] @ w + b, y[r]), 10,
                      torch.optim.Adam([w, b], lr=0.1), 20,
                      scheduler=lambda o: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=20, eta_min=0.001))}
w, b = leaf(torch.full((3,), 0.5)), leaf(torch.tensor(0.25))
out["exponential"] = {
    "X": X.tolist(), "c": c.tolist(),
    "expected": train({"w": w, "b": b},
                      lambda r: torch.nn.functional.binary_cross_entropy_with_logits(X[r] @ w + b, c[r], reduction="sum"),
                      10, torch.optim.AdamW([w, b], lr=0.05, weight_decay=0.1, betas=(0.8, 0.99), eps=1e-6), 15,
                      batch=3, shuffle=False,
                      scheduler=lambda o: torch.optim.lr_scheduler.ExponentialLR(o, gamma=0.9))}

# the rate cut when the loss stops falling: the regression with Adam, the rate halved after 2 epochs without a fall of 1 %,
# then one epoch of rest, never below 0.002
w, b = leaf(torch.zeros(3)), leaf(torch.zeros(()))
out["plateau"] = {
    "X": X.tolist(), "y": y.tolist(),
    "expected": train({"w": w, "b": b}, lambda r: torch.nn.functional.mse_loss(X[r] @ w + b, y[r]), 10,
                      torch.optim.Adam([w, b], lr=0.1), 40, per="loss",
                      scheduler=lambda o: torch.optim.lr_scheduler.ReduceLROnPlateau(
                          o, factor=0.5, patience=2, threshold=0.01, cooldown=1, min_lr=0.002))}

# one cycle over the steps: the network with Adam, whose beta1 goes from 0.95 to 0.85 and back as the rate rises and falls
U, u, V, v = leaf(U0), leaf(torch.zeros(5)), leaf(V0), leaf(torch.zeros(3))
out["onecycle"] = {
    "X": X.tolist(), "Y": Y.tolist(), "U0": U0.tolist(), "V0": V0.tolist(),
    "expected": train({"U": U, "u": u, "V": V, "v": v},
                      lambda r: torch.nn.functional.cross_entropy(torch.relu(X[r] @ U + u) @ V + v, classes[r]), 10,
                      torch.optim.Adam([U, u, V, v], lr=0.01), 10, batch=4, seed=7, per="step",
                      scheduler=lambda o: torch.optim.lr_scheduler.OneCycleLR(o, max_lr=0.05, total_steps=30))}

# the same with Sgd, whose momentum the cycle moves, and the gradients held to a norm of 0.25
U, u, V, v = leaf(U0), leaf(torch.zeros(5)), leaf(V0), leaf(torch.zeros(3))
out["clipped"] = {
    "X": X.tolist(), "Y": Y.tolist(), "U0": U0.tolist(), "V0": V0.tolist(),
    "expected": train({"U": U, "u": u, "V": V, "v": v},
                      lambda r: torch.nn.functional.cross_entropy(torch.relu(X[r] @ U + u) @ V + v, classes[r]), 10,
                      torch.optim.SGD([U, u, V, v], lr=0.5, momentum=0.9), 10, batch=4, seed=7, per="step",
                      clip_norm=0.25,
                      scheduler=lambda o: torch.optim.lr_scheduler.OneCycleLR(
                          o, max_lr=0.5, total_steps=30, pct_start=0.25, div_factor=10, final_div_factor=100))}

# the regression with Adam and every element of the gradient held within ±0.05
w, b = leaf(torch.zeros(3)), leaf(torch.zeros(()))
out["clamped"] = {
    "X": X.tolist(), "y": y.tolist(),
    "expected": train({"w": w, "b": b}, lambda r: torch.nn.functional.mse_loss(X[r] @ w + b, y[r]), 10,
                      torch.optim.Adam([w, b], lr=0.1), 20, clip_value=0.05)}

json.dump(out, sys.stdout, indent=1)
print()
