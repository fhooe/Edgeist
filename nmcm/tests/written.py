"""What the exporter writes for a graph, said without the exporter's writer or reader.

The records below are derived from the graph alone (kinds, shapes, edges,
parameters, scales) and from ``doc/file_format.md``. They are what a correct
reader must find in an image the exporter wrote for that graph:

- ``tests/test_exporter_crosscheck.cpp`` compares them field by field with the
  ``LayerInfo`` of the C++ reader (``make_crosscheck_cases.py`` writes them into
  the manifest),
- ``test_validate_model_tool.py`` compares them with the ``--dump`` output of
  ``tools/validate_model.py``.
"""

from __future__ import annotations

import os
import struct
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402, F401  (path setup)
from nmcm_common.ir import ACTIVATION_IDS, ENCODING_IDS, KIND_IDS, MODEL_INPUT, Graph, shape_elements  # noqa: E402
from nmcm_common.numeric import float32_to_float16_bits  # noqa: E402

# Header type per layer kind (every kind that is not listed has the Unary header) and the size of
# the headers in bytes (doc/file_format.md, sections 4 and 7).
HEADER_TYPES = {
    "Linear": "Linear",
    "Conv2d": "Conv2d",
    "MaxPool2d": "MaxPool2d",
    "BatchNorm1d": "BatchNorm1d",
    "BatchNorm2d": "BatchNorm2d",
    "AdaptiveAvgPool1d": "AdaptiveAvgPool1d",
    "AdaptiveAvgPool2d": "AdaptiveAvgPool2d",
    "Dropout": "Dropout",
    "Add": "Binary",
    "Mul": "Binary",
    "LSTM": "Recurrent",
    "GRU": "Recurrent",
}
HEADER_BYTES = {
    2: {"Linear": 54, "Conv2d": 75, "MaxPool2d": 27, "Unary": 11, "BatchNorm1d": 54, "BatchNorm2d": 58,
        "AdaptiveAvgPool1d": 15, "AdaptiveAvgPool2d": 23, "Dropout": 15},
    3: {"Linear": 69, "Conv2d": 91, "MaxPool2d": 40, "Unary": 24, "BatchNorm1d": 67, "BatchNorm2d": 71,
        "AdaptiveAvgPool1d": 28, "AdaptiveAvgPool2d": 36, "Dropout": 28, "Binary": 28, "Recurrent": 72},
}  # fmt: skip

#: ``kPredecessorModelInput`` and ``kPredecessorNone`` of ``model_format.hpp``.
SOURCE_MODEL_INPUT = 0xFFFF
SOURCE_NONE = 0xFFFE


def float_bits(value: float) -> int:
    """Bit pattern of ``value`` as float32."""
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def short_float(value: float) -> str:
    """A float32 value as ``tools/validate_model.py`` and the C++ tests print it."""
    return f"{float(np.float32(value)):.9g}"


@dataclass
class LayerRecord:
    """One layer as a reader has to understand it (``LayerInfo`` of the C++ reader)."""

    index: int
    id: int
    header_bytes: int
    #: Entries of the predecessor table; the exporter always writes one per input.
    predecessor_count: int
    #: Resolved inputs: a layer number, ``SOURCE_MODEL_INPUT`` or ``SOURCE_NONE`` (second entry of one-input layers).
    sources: tuple[int, int]
    #: ``TensorShape`` ``(channels, height, width)`` of the first input and of the output.
    input_shape: tuple[int, int, int]
    output_shape: tuple[int, int, int]
    second_input: int = 0
    has_parameters: bool = False
    data_encoding: int = 0
    bias_encoding: int = 0
    weights_frozen: int = 0
    weights_trainable: int = 0
    bias_frozen: int = 0
    bias_trainable: int = 0
    #: kH, kW, padH, padW, strideH, strideW.
    kernel: tuple[int, ...] = (1, 1, 0, 0, 1, 1)
    dilation: tuple[int, int] = (1, 1)
    groups: int = 1
    dropout_rate: float = 0.0
    activation: int = 0
    output_scale: float = 0.0
    output_zero_point: int = 0
    weight_scales: list[float] = field(default_factory=list)
    input_size: int = 0
    hidden_size: int = 0
    time_steps: int = 0
    return_sequences: bool = False

    def manifest_fields(self) -> list[int]:
        """The record as the integers of a ``layer`` line of the cross-check manifest (floats as bit patterns)."""
        return [
            self.id,
            self.header_bytes,
            self.predecessor_count,
            *self.sources,
            *self.input_shape,
            *self.output_shape,
            self.second_input,
            self.data_encoding,
            self.bias_encoding,
            self.weights_frozen,
            self.weights_trainable,
            self.bias_frozen,
            self.bias_trainable,
            *self.kernel,
            *self.dilation,
            self.groups,
            float_bits(self.dropout_rate),
            self.activation,
            float_bits(self.output_scale),
            self.output_zero_point,
            len(self.weight_scales),
            self.input_size,
            self.hidden_size,
            self.time_steps,
            int(self.return_sequences),
        ]

    def dump_line(self) -> str:
        """The line ``tools/validate_model.py --dump`` prints for this layer."""
        sources = [source for source in self.sources if source != SOURCE_NONE]
        preds = ",".join("input" if source == SOURCE_MODEL_INPUT else str(source) for source in sources)
        params = "-"
        if self.has_parameters:
            amounts = (self.weights_frozen, self.weights_trainable, self.bias_frozen, self.bias_trainable)
            params = ",".join(str(value) for value in (self.data_encoding, self.bias_encoding) + amounts)
        line = (
            f"layer {self.index}: id={self.id} header={self.header_bytes} preds={preds} "
            f"in={int(np.prod(self.input_shape))} out={int(np.prod(self.output_shape))} in2={self.second_input} "
            f"act={self.activation} groups={self.groups} params={params} "
            f"quant={short_float(self.output_scale)},{self.output_zero_point},{len(self.weight_scales)}"
        )
        if self.time_steps:
            line += f" rnn={self.input_size},{self.hidden_size},{self.time_steps},{int(self.return_sequences)}"
        return line


def _parameter_blocks(node) -> tuple[tuple[int, bool], tuple[int, bool]] | None:
    """``(values, trainable)`` of the weight block and of the bias block of a node."""
    params = node.params
    if node.kind in ("Linear", "Conv2d"):
        outputs = params["weight"].data.shape[0]
        # A layer without a bias gets a zero bias, which is not trainable.
        bias_trainable = params["bias"].trainable if "bias" in params else False
        return (params["weight"].data.size, params["weight"].trainable), (outputs, bias_trainable)
    if node.kind in ("BatchNorm1d", "BatchNorm2d"):
        channels = params["weight"].data.size  # gamma + running mean, beta + running variance
        return (2 * channels, params["weight"].trainable), (2 * channels, params["bias"].trainable)
    if node.kind in ("LSTM", "GRU"):
        weights = params["weight_ih_l0"].data.size + params["weight_hh_l0"].data.size
        bias = params["bias_ih_l0"].data.size + params["bias_hh_l0"].data.size
        return (
            (weights, params["weight_ih_l0"].trainable or params["weight_hh_l0"].trainable),
            (bias, params["bias_ih_l0"].trainable or params["bias_hh_l0"].trainable),
        )
    return None


def _shapes(graph: Graph, node) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Input and output ``TensorShape`` the reader derives from the header (the "Shapes" lines of the document)."""
    in_shape, out_shape = graph.shape_of(node.inputs[0]), node.output_shape
    kind = node.kind
    if kind in ("Conv2d", "MaxPool2d", "AdaptiveAvgPool2d"):
        return tuple(in_shape), tuple(out_shape)
    if kind == "AdaptiveAvgPool1d":
        return (in_shape[0], 1, in_shape[1]), (out_shape[0], 1, out_shape[1])
    if kind in ("BatchNorm2d", "Add", "Mul"):
        # {channels, 1, elements / channels}; a vector has one channel
        channels = in_shape[0] if len(in_shape) > 1 else 1
        shape = (channels, 1, shape_elements(in_shape) // channels)
        return shape, shape
    if kind in ("LSTM", "GRU"):
        steps = in_shape[0]
        return (steps, 1, in_shape[1]), (steps if node.attrs["return_sequences"] else 1, 1, node.attrs["hidden_size"])
    return (1, 1, shape_elements(in_shape)), (1, 1, shape_elements(out_shape))


def layer_records(
    graph: Graph, layout: int, param_encoding: str = "float32", frozen_placement: str = "trainable"
) -> list[LayerRecord]:
    """The layers of ``graph`` as the exporter writes them in ``layout`` with these writer options."""
    records = []
    for index, node in enumerate(graph.nodes):
        sources = [SOURCE_MODEL_INPUT if source == MODEL_INPUT else source for source in node.inputs]
        input_shape, output_shape = _shapes(graph, node)
        record = LayerRecord(
            index=index,
            id=KIND_IDS[node.kind],
            header_bytes=HEADER_BYTES[layout][HEADER_TYPES.get(node.kind, "Unary")],
            predecessor_count=len(node.inputs),
            sources=(sources[0], sources[1] if len(sources) == 2 else SOURCE_NONE),
            input_shape=input_shape,
            output_shape=output_shape,
            second_input=shape_elements(graph.shape_of(node.inputs[1])) if len(node.inputs) == 2 else 0,
            activation=ACTIVATION_IDS[node.activation],
        )
        blocks = _parameter_blocks(node)
        if blocks is not None:
            quantised = node.weight_scales is not None
            record.has_parameters = True
            record.data_encoding = ENCODING_IDS["int8" if quantised else param_encoding]
            record.bias_encoding = ENCODING_IDS["float32" if quantised else param_encoding]
            amounts = []
            for count, trainable in blocks:
                in_trainable_image = trainable or frozen_placement == "trainable"
                amounts += [0, count] if in_trainable_image else [count, 0]
            record.weights_frozen, record.weights_trainable, record.bias_frozen, record.bias_trainable = amounts
        if node.kind == "Conv2d":
            weight = node.params["weight"].data
            record.kernel = (weight.shape[2], weight.shape[3], *node.attrs["padding"], *node.attrs["stride"])
            record.dilation = tuple(node.attrs["dilation"])
            record.groups = node.attrs["groups"]
        elif node.kind == "MaxPool2d":
            kernel, padding = node.attrs["kernel_size"][0], node.attrs["padding"][0]
            stride, dilation = node.attrs["stride"][0], node.attrs["dilation"][0]
            record.kernel = (kernel, kernel, padding, padding, stride, stride)
            record.dilation = (dilation, dilation)
        elif node.kind == "Dropout":
            record.dropout_rate = float(np.float32(node.attrs["p"]))
        elif node.kind in ("LSTM", "GRU"):
            record.input_size = node.attrs["input_size"]
            record.hidden_size = node.attrs["hidden_size"]
            record.time_steps = graph.shape_of(node.inputs[0])[0]
            record.return_sequences = bool(node.attrs["return_sequences"])
        if layout == 3:
            record.output_scale = float(np.float32(node.output_scale))
            record.output_zero_point = int(node.output_zero_point)
            if node.weight_scales is not None:
                record.weight_scales = [float(value) for value in np.asarray(node.weight_scales, dtype=np.float32)]
        records.append(record)
    return records


def stored_parameters(node, param_encoding: str = "float32") -> bytes:
    """The weight block followed by the bias block of a node, as the bytes a model stores (section 9 of the document).

    ``Linear``/``Conv2d``: the weight tensor in PyTorch order and the bias (zeros
    when the layer has none). BatchNorm: gamma then running mean, beta then
    running variance; the runtime adds ``1e-5`` to the variance, so the variance
    of a layer with another eps is stored shifted by the difference. ``LSTM``/
    ``GRU``: ``W_ih`` then ``W_hh``, ``b_ih`` then ``b_hh``. int8 weights are
    stored as they are with a float32 bias; float values in ``param_encoding``,
    float16 rounded like the runtime rounds (exact halves away from zero).
    """
    params = node.params
    if node.kind in ("Linear", "Conv2d"):
        weights = params["weight"].data.reshape(-1)
        bias = params["bias"].data if "bias" in params else np.zeros(params["weight"].data.shape[0], dtype=np.float32)
    elif node.kind in ("BatchNorm1d", "BatchNorm2d"):
        variance = params["running_var"].data.astype(np.float64) + (float(node.attrs["eps"]) - 1.0e-5)
        weights = np.concatenate([params["weight"].data, params["running_mean"].data])
        bias = np.concatenate([params["bias"].data, variance.astype(np.float32)])
    elif node.kind in ("LSTM", "GRU"):
        weights = np.concatenate([params["weight_ih_l0"].data.reshape(-1), params["weight_hh_l0"].data.reshape(-1)])
        bias = np.concatenate([params["bias_ih_l0"].data, params["bias_hh_l0"].data])
    else:
        return b""

    def encode(values: np.ndarray, encoding: str) -> bytes:
        if encoding == "float16":
            return float32_to_float16_bits(values.astype(np.float32)).astype("<u2").tobytes()
        return values.astype("<f4").tobytes()

    if weights.dtype == np.int8:
        return weights.tobytes() + encode(bias, "float32")
    return encode(weights, param_encoding) + encode(bias, param_encoding)


def model_dump_line(graph: Graph, layout: int) -> str:
    """The ``model:`` line of ``tools/validate_model.py --dump``."""
    quant = f"{short_float(graph.input_scale)},{graph.input_zero_point}" if layout == 3 else "0,0"
    return f"model: in={shape_elements(graph.input_shape)} out={shape_elements(graph.output_shape)} input_quant={quant}"
