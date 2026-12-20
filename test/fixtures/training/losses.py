"""The oracle of the losses (Language.md 8.4): torch.nn.functional on the same numbers, with the gradient autograd gives, in
float64. Nothing here reads moqui-math. Run it as training.py and keep its output as losses.json. The classes are written
from 1, as .math counts them; torch takes them from 0.
"""
import json
import sys

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)

Z = torch.tensor([[0.5, -1.0, 2.0], [40.0, 0.0, -3.0], [1.0, 1.0, 1.0], [-0.25, 0.75, 0.0]])
P = torch.tensor([[0.2, 0.3, 0.5], [1.0, 0.0, 0.0], [0.0, 0.6, 0.4], [0.1, 0.1, 0.8]])
classes = torch.tensor([2, 1, 0, 1])
w = torch.tensor([0.5, 2.0, 3.0])
# two rows, three classes, two places: the classes are the second axis
Z3 = torch.tensor([[[0.1, 1.2], [-0.7, 0.4], [2.0, -1.1]], [[0.0, 0.3], [1.5, -0.2], [0.6, 0.9]]])
classes3 = torch.tensor([[0, 2], [1, 1]])
# a score so large that the probability is 1 to the last digit, and a term that is only in log1p
X, Y = torch.tensor([0.0, 1.5, -2.0, 40.0, -40.0]), torch.tensor([1.0, 0.0, 0.25, 1.0, 0.0])

cases = {}


def case(name, loss, x, y, **given):
    for reduction in ["mean", "sum", "none"]:
        z = x.clone().requires_grad_(True)
        value = loss(z, y, reduction=reduction, **given)
        value.sum().backward()
        cases[f"{name}_{reduction}"] = {"value": value.tolist(), "gradient": z.grad.tolist()}


case("mse", F.mse_loss, X, Y)
case("l1", F.l1_loss, X, Y)
case("bce", F.binary_cross_entropy_with_logits, X, Y)
case("class", F.cross_entropy, Z, classes)
case("class_weights", F.cross_entropy, Z, classes, weight=w)
case("class_smooth", F.cross_entropy, Z, classes, weight=w, label_smoothing=0.2)
case("probability", F.cross_entropy, Z, P)
case("probability_smooth", F.cross_entropy, Z, P, weight=w, label_smoothing=0.2)
case("vector", F.cross_entropy, Z[0], classes[0])
case("vector_probability", F.cross_entropy, Z[0], P[0])
case("places", F.cross_entropy, Z3, classes3)

json.dump({"torch": torch.__version__, "Z": Z.tolist(), "P": P.tolist(), "k": (classes + 1).tolist(), "w": w.tolist(),
           "Z3": Z3.tolist(), "k3": (classes3 + 1).tolist(), "X": X.tolist(), "Y": Y.tolist(), "cases": cases},
          sys.stdout, indent=1)
print()
