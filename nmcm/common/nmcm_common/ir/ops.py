"""Operation kinds, activation kinds and data encodings of the framework-neutral model representation.

Everything in :mod:`nmcm_common.ir` is plain Python and numpy. The names of the
operation kinds are the names of the matching layers of the C++ runtime
(``LayerId`` in ``runtime/include/edgeist/runtime/model_format.hpp`` and
section 3.2 of ``doc/next_version_plan.md``).
"""

from __future__ import annotations

#: Layer id written to the model image for every operation kind.
KIND_IDS: dict[str, int] = {
    "Linear": 1,
    "Flatten": 2,
    "Conv2d": 3,
    "Dropout": 4,
    "MaxPool2d": 5,
    "ReLU": 6,
    "Softmax": 7,
    "AdaptiveAvgPool1d": 8,
    "AdaptiveAvgPool2d": 9,
    "BatchNorm1d": 10,
    "BatchNorm2d": 11,
    "ReLU6": 12,
    "Sigmoid": 13,
    "Tanh": 14,
    "HardSigmoid": 15,
    "HardSwish": 16,
    "Add": 17,
    "Mul": 18,
    "LSTM": 19,
    "GRU": 20,
}

#: Reverse lookup of :data:`KIND_IDS`.
ID_KINDS: dict[int, str] = {value: key for key, value in KIND_IDS.items()}

#: ``ActivationKind`` of the runtime (plan section 4).
ACTIVATION_IDS: dict[str, int] = {
    "None": 0,
    "ReLU": 1,
    "ReLU6": 2,
    "Sigmoid": 3,
    "Tanh": 4,
    "HardSigmoid": 5,
    "HardSwish": 6,
}

#: Reverse lookup of :data:`ACTIVATION_IDS`.
ID_ACTIVATIONS: dict[int, str] = {value: key for key, value in ACTIVATION_IDS.items()}

#: ``DataEncodingId`` of the runtime. Only float32, float16 and int8 can be executed by it.
ENCODING_IDS: dict[str, int] = {
    "float32": 0,
    "float16": 1,
    "float64": 2,
    "int32": 3,
    "int64": 4,
    "int8": 5,
}

#: Reverse lookup of :data:`ENCODING_IDS`.
ID_ENCODINGS: dict[int, str] = {value: key for key, value in ENCODING_IDS.items()}

#: Encodings the runtime executes (``is_supported_runtime_encoding``).
RUNTIME_ENCODINGS: tuple[str, ...] = ("float32", "float16", "int8")

#: Bytes per element of every encoding.
ENCODING_BYTES: dict[str, int] = {"float32": 4, "float16": 2, "float64": 8, "int32": 4, "int64": 8, "int8": 1}

#: Element-wise activation functions that exist as standalone layers and as fused ``activation`` field.
ACTIVATION_KINDS: tuple[str, ...] = ("ReLU", "ReLU6", "Sigmoid", "Tanh", "HardSigmoid", "HardSwish")

#: Kinds that carry a fused ``activation`` field in layout 3.
FUSABLE_KINDS: tuple[str, ...] = ("Conv2d", "Linear", "Add", "Mul")

#: Recurrent kinds and their number of gates (LSTM: i, f, g, o; GRU: r, z, n).
RECURRENT_GATES: dict[str, int] = {"LSTM": 4, "GRU": 3}

#: Kinds with two inputs. ``Mul``: the second input has the shape of the first or one value per
#: channel (the scale of a squeeze-and-excitation block).
BINARY_KINDS: tuple[str, ...] = ("Add", "Mul")

#: Kinds that own parameter blocks in the model format.
PARAMETER_KINDS: tuple[str, ...] = ("Linear", "Conv2d", "BatchNorm1d", "BatchNorm2d", "LSTM", "GRU")

#: Kinds a graph may contain: every layer id of the format.
SUPPORTED_KINDS: tuple[str, ...] = tuple(KIND_IDS)

#: Epsilon the runtime uses for every BatchNorm layer (``model_runtime.cpp``); the format has no field for it.
RUNTIME_BATCHNORM_EPS: float = 1.0e-5

#: Index used in :attr:`Node.inputs` for the model input.
MODEL_INPUT: int = -1
