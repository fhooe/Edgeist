"""Golden cases for SigmoidBinaryCrossEntropy on a model that ends in a sigmoid.

Loaded by python_golden_model.py (see load_extension_cases there); the C++
counterparts are tests/test_losses.cpp (a final Sigmoid layer) and
tests/test_fused_activation.cpp (a fused Sigmoid in the last layer).

The loss expects logits and applies the sigmoid itself. A model whose output
already is p = sigmoid(z) must not get a second sigmoid: the runtime then
evaluates the loss on the probabilities and takes the gradient (p - t) / n at
the *input* of the sigmoid, which the sigmoid passes through unchanged. This is
the "sigmoid_bce_prob" loss of python_golden_model.py. The parameters therefore
train exactly like those of the same network without the sigmoid; only the
model output (probabilities instead of logits) and the last digits of the loss
value differ. Both properties are checked here before any number is printed.

Only the standard library is used, like in the base file.
"""

from __future__ import annotations

from typing import Iterable

import python_golden_model as pgm

# BINARY_MLP of python_golden_model.py (case bce_binary_training) with a sigmoid at the end.
SIGMOID_LAYER_MLP = pgm.BINARY_MLP + [("sigmoid", 1)]
FUSED_SIGMOID_MLP = pgm.BINARY_MLP[:-1] + [pgm.BINARY_MLP[-1] + ("sigmoid",)]
# More than one output, so that the 1/n of the reduction is visible.
WIDE_LOGITS = [("linear", 3, 4), ("relu", 4), ("linear", 4, 3)]
WIDE_SIGMOID_LAYER = WIDE_LOGITS + [("sigmoid", 3)]
WIDE_FUSED_SIGMOID = WIDE_LOGITS[:-1] + [WIDE_LOGITS[-1] + ("sigmoid",)]


def sigmoid_training_case(spec: list[tuple], logits_spec: list[tuple]) -> dict[str, Iterable[float] | float]:
    result = pgm.training_case(spec, "sigmoid_bce_prob", "binary", "sgd", 0.05, 2, 8)
    logits = pgm.training_case(logits_spec, "sigmoid_bce", "binary", "sgd", 0.05, 2, 8)
    if result["final_trainable"] != logits["final_trainable"]:
        raise SystemExit("golden_sigmoid_bce: a final sigmoid must not change how the parameters train")
    if any(abs(a - b) > 1.0e-12 for a, b in zip(result["losses"], logits["losses"])):
        raise SystemExit("golden_sigmoid_bce: the loss on probabilities must equal the loss on logits")
    if result["final_output"] != [pgm.sigmoid(z) for z in logits["final_output"]]:
        raise SystemExit("golden_sigmoid_bce: the model output must be the sigmoid of the logits")
    result["logit_losses"] = logits["losses"]
    result["final_logits"] = logits["final_output"]
    return result


def case_bce_sigmoid_layer_training() -> dict[str, Iterable[float] | float]:
    return sigmoid_training_case(SIGMOID_LAYER_MLP, pgm.BINARY_MLP)


def case_bce_fused_sigmoid_training() -> dict[str, Iterable[float] | float]:
    return sigmoid_training_case(FUSED_SIGMOID_MLP, pgm.BINARY_MLP)


def case_bce_sigmoid_layer_wide_training() -> dict[str, Iterable[float] | float]:
    return sigmoid_training_case(WIDE_SIGMOID_LAYER, WIDE_LOGITS)


def case_bce_fused_sigmoid_wide_training() -> dict[str, Iterable[float] | float]:
    return sigmoid_training_case(WIDE_FUSED_SIGMOID, WIDE_LOGITS)


def case_sigmoid_bce_probabilities() -> dict[str, Iterable[float] | float]:
    """The two loss kernels for probabilities, also where the clamp at 1e-7 acts."""
    logits = [0.5, -1.25, 2.0, 0.25]
    target = [1.0, 0.0, 1.0, 0.0]
    probabilities = [pgm.sigmoid(z) for z in logits]
    # Exactly 1 and 0 are what a float32 sigmoid returns for large |z|.
    saturated = [1.0, 0.0, 0.5, 0.25, 1.0, 0.0]
    saturated_target = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
    return {
        "logits": logits,
        "target": target,
        "probabilities": probabilities,
        "value": pgm.loss_value("sigmoid_bce_prob", probabilities, target),
        "gradient": pgm.loss_gradient("sigmoid_bce_prob", probabilities, target),
        "logit_value": pgm.loss_value("sigmoid_bce", logits, target),
        "logit_gradient": pgm.loss_gradient("sigmoid_bce", logits, target),
        "saturated": saturated,
        "saturated_target": saturated_target,
        "saturated_value": pgm.loss_value("sigmoid_bce_prob", saturated, saturated_target),
        "saturated_gradient": pgm.loss_gradient("sigmoid_bce_prob", saturated, saturated_target),
    }


CASES = {
    "bce_sigmoid_layer_training": case_bce_sigmoid_layer_training,
    "bce_fused_sigmoid_training": case_bce_fused_sigmoid_training,
    "bce_sigmoid_layer_wide_training": case_bce_sigmoid_layer_wide_training,
    "bce_fused_sigmoid_wide_training": case_bce_fused_sigmoid_wide_training,
    "sigmoid_bce_probabilities": case_sigmoid_bce_probabilities,
}
