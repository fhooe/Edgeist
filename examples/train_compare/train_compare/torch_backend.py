"""PC training with PyTorch: the same recipe as ``numpy_backend``, on the ``torch.nn`` module.

.. note::

   PyTorch was not available where this file was written. ``tests/test_torch.py`` runs it
   against the numpy backend and skips itself without PyTorch; with PyTorch 2.15 it
   passed for the first time on 2026-11-24.

What the recipe means in PyTorch:

- the module is in evaluation mode throughout, so BatchNorm layers use their running
  statistics (this is the model that was exported) and nothing is random;
- ``requires_grad`` is true for the parameters the recipe trains, false for all others;
- ``softmax_cross_entropy`` = ``nn.CrossEntropyLoss()`` on logits and labels, ``mse`` =
  ``nn.MSELoss()`` and ``sigmoid_bce`` = ``nn.BCEWithLogitsLoss()`` on logits and one-hot
  targets, each with the default ``reduction='mean'``;
- ``sgd`` and ``momentum`` = ``torch.optim.SGD(lr, momentum)`` (no dampening, no Nesterov,
  no weight decay), ``adam`` = ``torch.optim.Adam(lr, betas, eps)`` (no AMSGrad, no weight
  decay);
- a step is ``zero_grad``, forward on the micro-batch, ``backward``, optional
  ``clip_grad_norm_``, ``step``; samples are taken in the order stored in ``recipe.bin``;
- ``bptt_window`` below the sequence length runs the first steps without gradient and
  backpropagates through the rest (``RecurrentClassifier.forward_truncated``).

An int8 case is trained here in fp32 as well: PyTorch has no counterpart of the runtime's
quantised update (int8 weights that are rounded to their scale after every step, gradients
on a grid of 1/64). The result is the fp32 training of the same model, which ``compare.py``
shows beside the device (``--fp32``); what the device is compared with is the simulation of
``int8_backend.py``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from train_compare import numpy_backend
from train_compare.case import Case
from train_compare.numpy_backend import TrainingRun
from train_compare.recipe import trained_names
from train_compare.torch_models import build_module, state_of


def train(case: Case) -> tuple[TrainingRun, dict[str, str]]:
    """Evaluates, trains as the recipe says, evaluates again. Returns the run and the PyTorch version."""
    config, recipe, data = case.config, case.packed.recipe, case.data
    module = build_module(config, case.state)
    names = trained_names(recipe, config)
    for name, parameter in module.named_parameters():
        parameter.requires_grad_(name in names)
    parameters = [parameter for name, parameter in module.named_parameters() if name in names]

    if recipe.optimizer == "adam":
        optimizer: torch.optim.Optimizer = torch.optim.Adam(
            parameters, lr=recipe.learning_rate, betas=(recipe.beta1, recipe.beta2), eps=recipe.epsilon
        )
    else:
        momentum = recipe.momentum if recipe.optimizer == "momentum" else 0.0
        optimizer = torch.optim.SGD(parameters, lr=recipe.learning_rate, momentum=momentum)
    loss_function = {
        "softmax_cross_entropy": nn.CrossEntropyLoss(),
        "mse": nn.MSELoss(),
        "sigmoid_bce": nn.BCEWithLogitsLoss(),
    }[recipe.loss]

    train_inputs = torch.from_numpy(data.samples_float("train", config.input_shape))
    train_labels = torch.from_numpy(data.labels("train"))
    train_targets = torch.from_numpy(data.targets("train"))
    eval_inputs = torch.from_numpy(data.samples_float("eval", config.input_shape))
    eval_labels, eval_targets = data.labels("eval"), data.targets("eval")

    def evaluate() -> numpy_backend.Evaluation:
        with torch.no_grad():
            outputs = module(eval_inputs).numpy().astype(np.float32)
        return numpy_backend.evaluate(outputs, eval_labels, eval_targets, recipe.loss)

    truncated = config.is_recurrent and recipe.mode == "full" and recipe.bptt_window < config.seq_len
    before = evaluate()
    batch = recipe.micro_batch_size
    step_loss = np.zeros(recipe.steps, dtype=np.float32)
    norms = np.zeros(recipe.steps, dtype=np.float32)
    for step in range(recipe.steps):
        indices = torch.from_numpy(case.packed.order[step * batch : (step + 1) * batch].astype(np.int64))
        inputs = train_inputs[indices]
        optimizer.zero_grad()
        outputs = module.forward_truncated(inputs, recipe.bptt_window) if truncated else module(inputs)
        if recipe.loss == "softmax_cross_entropy":
            loss = loss_function(outputs, train_labels[indices])
        else:
            loss = loss_function(outputs, train_targets[indices])
        loss.backward()
        # With max_norm = inf this only measures the norm; with the recipe's value it also clips.
        limit = recipe.gradient_clip_norm if recipe.gradient_clip_norm > 0.0 else float("inf")
        norms[step] = float(nn.utils.clip_grad_norm_(parameters, limit))
        optimizer.step()
        step_loss[step] = float(loss.detach())
        if not np.isfinite(step_loss[step]):
            raise numpy_backend.TrainingError(f"the loss of step {step} is not finite; lower the learning rate")
    after = evaluate()
    return TrainingRun(step_loss, before, after, state_of(module), list(names), norms), {"torch": torch.__version__}
