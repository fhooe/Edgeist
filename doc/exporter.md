# Exporter (`nmcm`)

The exporter turns a PyTorch model into the two binary images the Edgeist
runtime loads: the *model image* (`model.hex`) and the *trainable image*
(`model_trainable.hex`). This document describes the pipeline, every option
with its default, what is and is not supported, and what could not be executed
in the development sandbox.

```
PyTorch model ──front end──▶ model graph ──passes──▶ binary writer ──▶ model.hex, model_trainable.hex
 (torch needed)              (numpy only)  each one verified with      model.json, model_*.h
                                           the reference executor
```

Everything behind the front end is framework neutral and needs numpy only. The
packages live in `nmcm/common/nmcm_common`:

| Package | Content | Needs |
| --- | --- | --- |
| `ir` | model graph: nodes, parameters, shapes, graph files (`.npz`) | numpy |
| `executor` | numpy reference executor (float) and int8 simulation | numpy |
| `passes` | BatchNorm folding, activation fusion, recurrent splitting, calibration, verification | numpy |
| `nmcf` | layout tables, binary writer, reader | numpy |
| `export` | the pipeline (`export_graph`, `write_outputs`) | numpy |
| `frontends.modules`, `frontends.trace` | everything that decides what a PyTorch module or call means | numpy |
| `frontends.torch_fx`, `torch_hooks`, `torch_verify` | thin adapters that obtain modules and traces from PyTorch | torch |

`import nmcm_common` never imports `torch`.

Related pages: [`file_format.md`](file_format.md) (the format that is written),
[`quantisation.md`](quantisation.md) (how the runtime executes int8 models and frozen
blocks), [`activations.md`](activations.md) (fused activations), [`testing.md`](testing.md)
(the cross-check against the runtime),
[`../examples/train_compare/README.md`](../examples/train_compare/README.md) (the exporter
in a complete workflow); index: [`README.md`](README.md).

## 1. Quick start

```bash
pip install -e nmcm/common          # or put nmcm/common, nmcm/parser, nmcm/checker on PYTHONPATH

# plain sequential model, read with forward hooks, written as layout 3
python -m nmcm_parser --model model.pth --input_size "(1,28,28)" --hex_out_dir out --header_out_dir out

# model with skip connections or recurrent layers: torch.fx front end
python -m nmcm_parser --model mobilenet.pth --frontend fx --input_size "(3,96,96)" \
    --fold_batchnorm --fuse_activations --hex_out_dir out

# int8 model for 8-bit camera pixels
python -m nmcm_parser --model mobilenet.pth --frontend fx --input_size "(3,96,96)" \
    --fold_batchnorm --fuse_activations --freeze_all \
    --quantize --calibration_data pixels.npy --inference_u8 --u8_std 0.5,0.5,0.5 --hex_out_dir out

# check what was written
python -m nmcm_checker --model out/model.hex --json out/checked.json
```

A graph can also be exported without PyTorch: build an `nmcm_common.ir.Graph`,
store it with `save_graph(graph, "model.npz")` and pass `--graph model.npz`
instead of `--model`.

The same from Python, for tests and for tools that are not PyTorch:

```python
import numpy as np
from nmcm_common.executor import run_graph
from nmcm_common.export import ExportOptions, export_graph, write_outputs
from nmcm_common.ir import MODEL_INPUT, Graph

rng = np.random.default_rng(0)
graph = Graph((3, 16, 16))                                   # C, H, W; no batch dimension
index = graph.conv2d(MODEL_INPUT, rng.standard_normal((8, 3, 3, 3)), np.zeros(8), stride=2, padding=1)
index = graph.activation("ReLU6", index)
index = graph.flatten(graph.adaptive_avg_pool2d(index, 1))
graph.linear(index, rng.standard_normal((4, 8)), np.zeros(4))

result = export_graph(graph, ExportOptions(fuse_activations=True))
print(result.report())                                       # what every pass did and how it was verified
write_outputs(result, "out", header_out_dir=None)            # out/model.hex, out/model_trainable.hex, out/model.json
expected = run_graph(graph, rng.standard_normal((2, 3, 16, 16)), np.float32)
```

## 2. Model graph

A `Graph` is a list of nodes in execution order. A node has an operation kind,
attributes, parameters as numpy arrays (each with a `trainable` flag, PyTorch's
`requires_grad`), the indices of its predecessors (`MODEL_INPUT` for the model
input) and an output shape. The last node is the model output. Shapes carry no
batch dimension:

| Tensor | Shape in the graph | `TensorShape` in the runtime |
| --- | --- | --- |
| vector | `(N,)` | `{1, 1, N}` |
| image, feature map | `(C, H, W)` | `{C, H, W}` |
| 1-D feature map | `(C, L)` | `{C, 1, L}` |
| sequence, time major | `(T, I)` | `{T, 1, I}` |

Operation kinds and where they come from:

| Kind (layer id) | PyTorch modules | Calls in `forward()` (fx front end) | Notes |
| --- | --- | --- | --- |
| `Linear` (1) | `nn.Linear` | | input must be a vector; `bias=False` is written as a zero bias |
| `Flatten` (2) | `nn.Flatten` | `torch.flatten(x, 1)`, `x.flatten(1)`, `x.view(x.size(0), -1)`, `x.reshape(-1, N)` | only "everything behind the batch dimension" |
| `Conv2d` (3) | `nn.Conv2d` | | groups (depthwise, grouped), dilation, non-square kernels; zero padding only, symmetric; `padding='same'` where it is symmetric |
| `Dropout` (4) | `nn.Dropout` | `F.dropout` | identity at inference |
| `MaxPool2d` (5) | `nn.MaxPool2d` | `F.max_pool2d` | square kernel, stride, padding, dilation; no `ceil_mode` |
| `ReLU` (6), `ReLU6` (12), `Sigmoid` (13), `Tanh` (14), `HardSigmoid` (15), `HardSwish` (16) | `nn.ReLU`, `nn.ReLU6`, `nn.Sigmoid`, `nn.Tanh`, `nn.Hardsigmoid`, `nn.Hardswish` | `F.relu`, `F.relu6`, `torch.sigmoid`, `torch.tanh`, `F.hardsigmoid`, `F.hardswish`, `x.relu()`, in-place variants | |
| `Softmax` (7) | `nn.Softmax(dim=1)` | `F.softmax(x, dim=1)` | over the features of a vector |
| `AdaptiveAvgPool1d` (8) | `nn.AdaptiveAvgPool1d` | `F.adaptive_avg_pool1d` | |
| `AdaptiveAvgPool2d` (9) | `nn.AdaptiveAvgPool2d`, `nn.AvgPool2d` | `F.adaptive_avg_pool2d`, `F.avg_pool2d`, `x.mean((2, 3))` | `AvgPool2d` only where it equals adaptive pooling (stride = kernel, no padding, kernel divides the input); `mean` adds a `Flatten` unless `keepdim=True` |
| `BatchNorm1d` (10), `BatchNorm2d` (11) | `nn.BatchNorm1d`, `nn.BatchNorm2d` | | needs running statistics; `BatchNorm1d` on vectors only |
| `Add` (17) | | `a + b`, `torch.add(a, b)`, `a.add(b)`, `a += b` | two tensors of the same shape; layout 3 |
| `Mul` (18) | | `a * b`, `torch.mul(a, b)`, `a.mul(b)`, `a *= b` | two tensors of the same shape, or a tensor of `C` channels and one value per channel (`(C, 1, 1)` or `(C,)`, the squeeze-and-excitation of MobileNetV3); the full tensor becomes the first input whatever the order of the operands; no constant factors; layout 3 |
| `LSTM` (19), `GRU` (20) | `nn.LSTM`, `nn.GRU` | `out[:, -1, :]`, `out[-1]`, `h_n[-1]`, `h_n.squeeze(0)` select the last step | unidirectional, no `proj_size`, zero initial state; layout 3 |

`nn.Identity` and `x.contiguous()` disappear.
Anything else (`torch.cat`, multiplication with a constant, indexing a tensor, a parameter used
outside of a module, several inputs or outputs, ...) raises an error that names
the call; calls whose result is not needed for the model output are ignored.

Parameters are exported as float32 values. Stacked recurrent modules
(`num_layers > 1`) become one node that the split pass turns into single
layers.

## 3. Front ends

| `--frontend` | How | Use for |
| --- | --- | --- |
| `hooks` (default) | forward hooks on the leaf modules record the layers in call order (the path of the previous exporter) | plain sequential models |
| `fx` | `torch.fx.symbolic_trace`; `call_module`, `call_function` and `call_method` nodes become graph nodes with their true predecessors | operations in `forward()`, skip connections, `nn.LSTM`/`nn.GRU` |

Both run the model in evaluation mode and leave its mode and its BatchNorm
statistics as they were. Extra parameters of `forward()` keep their default
values (the fx front end passes them as `concrete_args`, so `if return_probs:`
in `SimpleNN` traces). Hooks cannot see operations written directly in
`forward()`: the hook front end compares the tensor shapes it observed with the
shapes of the chain and refuses a model whose tensors change between modules.

`--verify_frontend` (default on) runs the PyTorch model and the numpy reference
executor on the same random inputs and stops if they disagree
(`|difference| <= 1e-5 + 1e-4 * max|output|`). `--batch_dim 1` tells it that
the model input is time major (`(T, B, I)`).

### 3.1 torchvision's weight files without PyTorch

Two modules need numpy only and read pretrained networks of torchvision
straight from their weight files:

- `nmcm_common.frontends.torch_pickle.load_state_dict(path)` returns the
  tensors of a `state_dict` saved with `torch.save`, by name, as numpy arrays.
  It reads both formats: the zip archive of PyTorch 1.6 and later (`data.pkl`
  and one file per storage) and the earlier sequence of pickles followed by the
  storages, with storage offsets and strides. A weight file is a pickle, and a
  pickle can call any function it names; this reader's unpickler knows only the
  names of a state_dict of tensors (`collections.OrderedDict`,
  `torch._utils._rebuild_tensor_v2`, `_rebuild_parameter`, the storage types)
  and stands in for each with a function of its own. Any other name stops it
  with `UnsafeWeightFile`, before anything is called: what
  `torch.load(..., weights_only=True)` allows as well.
- `nmcm_common.frontends.torchvision.torchvision_graph(architecture, state,
  input_size, trainable, classes)` writes out `mobilenet_v2` (width 1.0) and
  `mobilenet_v3_small` block by block as torchvision defines them
  (Conv2dNormActivation, inverted residuals with their `Add`, the
  squeeze-and-excitation of V3 as `AdaptiveAvgPool2d`, two 1x1 `Conv2d` and
  `Mul`, HardSwish and HardSigmoid, the classifier with its `Dropout`) and fills
  them with the tensors of the file. Every tensor must be used with the shape
  the block expects (`num_batches_tracked` is the only one that is not), so a
  file of another architecture, or a mistake in a block, stops with
  `GraphError`. `trainable` says which parameters the device may train:
  `none`, `classifier` (the last `Linear`) or `all`; `classes` replaces the last
  `Linear` by one with that many outputs and zero weights, for classes that are
  learnt on the device.

`examples/camera/make_models.py` uses both for the camera models of the
Raspberry Pi Zero W ([`../examples/camera/README.md`](../examples/camera/README.md)):
the graph, a `Softmax` at the end, the ImageNet normalisation in pixel units
folded into the first convolution (`fold_input_normalization`, border mismatch
accepted: the first layer pads with black instead of the mean colour), then
`export_graph` with `fold_batchnorm`, `fuse_activations` and
`frozen_placement="model"` (only the classifier in the trainable image), and
`float16` or the int8 quantisation with `inference_u8` if asked for. On
torchvision's weight files (`mobilenet_v2-b0353104.pth`,
`mobilenet_v3_small-047dcff4.pth`) the numpy reference executor and the C++
runtime give the classes one expects for photos of a cat, an espresso, a
hummingbird and an electric guitar; `nmcm/tests/test_torchvision.py` checks
the reader on files written as PyTorch writes them and the graphs against the
names and shapes of the tensors of those two files
(`nmcm/tests/torchvision_mobilenet_keys.json`).

## 4. Passes

Every pass is an explicit option. A pass returns a new graph and a log of what
it did, and is verified with the reference executor in float64 on the
calibration inputs (or on four random inputs if there are none). `--no-verify`
switches the verification off; the reference executor is plain numpy and meant
for small models and calibration sets, so for a large model the verification
takes correspondingly longer.

| Option | Default | What it does | Verified with |
| --- | --- | --- | --- |
| `--split_recurrent` | **on** | stacked `LSTM`/`GRU` become consecutive single layers, all but the last returning the sequence; inter-layer dropout becomes `Dropout` layers | outputs identical |
| `--fold_batchnorm` | off | a BatchNorm directly behind a `Conv2d`/`Linear` is folded into it, only where that is exact: the BatchNorm is the only consumer of the layer | `|d| <= 1e-6 + 1e-5 * max|output|` |
| `--fuse_activations` | off | an activation directly behind a `Conv2d`/`Linear`/`Add` moves into its `activation` field, only when it is the only consumer; needs layout 3 | outputs identical |
| `--fuse_hardswish frozen\|never` | `frozen` | `frozen`: `HardSwish` is fused only into a layer that is not trainable and has no trainable layer in front of it; `never`: not at all | |
| `--freeze_all` | off | marks every parameter as frozen: the model is not trained on the device | |
| `--quantize` | off | int8 quantisation from `--calibration_data`, see section 5; needs layout 3 | int8 simulation, see below |
| `--inference_u8` | off | 8-bit pixel input, see section 5; needs `--quantize` | |

Notes:

- **Folded BatchNorm parameters can no longer be trained on the device.**
  gamma, beta and the running statistics are merged into the weight and bias of
  the layer in front; only those remain. The folded weight keeps the trainable
  flag of the layer weight, the folded bias that of the layer bias (or, if the
  layer had none, of the BatchNorm bias).
- A fused activation behaves exactly like the standalone layer. The derivative
  of `HardSwish` needs the layer input, which a fused layer does not keep, so no
  gradient can pass a layer with a fused `HardSwish`. The exporter therefore
  fuses it only where `requires_grad` says that no gradient reaches the layer;
  `--freeze_all` declares that for the whole model. The runtime applies the
  same rule: `ModelRuntime::init` refuses a training mode only when its planned
  backward pass runs through a layer with a fused `HardSwish`
  (`doc/activations.md`, section 4), so the head of a frozen backbone with fused
  `HardSwish` layers (MobileNetV3-Small) can be retrained. A model whose layers
  in front of a `HardSwish` are to be trained on the device has to be exported
  with `--fuse_hardswish never`.
- Order: freeze, split, fold, fuse, input normalisation, calibration.
- With `--no-split_recurrent` a stacked recurrent layer cannot be written; the
  writer says so.

## 5. Quantisation

`--quantize` implements the semantics of section 4 of
`doc/next_version_plan.md`:

- **Activations**: every tensor (model input and every layer output) is int8
  with one scale and one zero point, `real = (q - zeroPoint) * scale`, from the
  minimum and maximum seen on the calibration inputs (the range always includes
  0, so 0 is exact). `Flatten`, `Dropout` and `MaxPool2d` reuse the scale and
  zero point of their input: they only move or select values and stay exact.
- **Weights**: symmetric int8, `real = q * weightScale[c]`,
  `weightScale = max|w| / 127`. `Conv2d`: one scale per output channel
  (`--conv_weight_scales per-channel`, default) or one per layer (`per-layer`).
  `Linear`: one per layer.
- **Bias**: unchanged float32 (`biasEncoding = Float32`).
- A quantised `Conv2d`/`Linear` accumulates `sum((x_q - zp_x) * w_q)` in
  integers and rescales in float32: `acc * scale_x * weightScale[c] + bias`,
  then the fused activation, then rounding (half away from zero) to the output
  tensor. Other layers read real values, compute in float32 and quantise.
- BatchNorm must have been folded; recurrent layers cannot be quantised in this
  round.

**Rounding.** The runtime rounds to the nearest value and resolves exact
halves *away from zero*: `std::round` in `quantize_int8`, and
`float32_to_float16_bits` for float16. numpy's `rint`/`round` and its float16
conversion resolve halves to the even neighbour. The exporter therefore never
uses those for values the runtime sees: `nmcm_common.numeric` holds
`round_half_away` (exact in the type of its argument: the truncated value,
one step away from zero when the fraction is at least one half) and a float16
conversion that reproduces `float32_to_float16_bits` bit for bit. They are
used for the int8 weights, the zero points, the simulated int8 tensors
(`executor.quantize`, which like `quantize_int8` divides in float32, maps a
non-finite value to real 0 and saturates a finite value whose quotient is
beyond the float32 range), the
float16 parameters the writer stores, and the float16 inference simulation
(`executor.run_float16`: parameters, input and every layer output stored as
float16, arithmetic in float32). Scales, folded weights and other values the
exporter computes in float64 are converted to float32 with the usual IEEE
rounding; the runtime never repeats those conversions.

Verification: the int8 arithmetic is simulated in numpy
(`nmcm_common.executor.run_quantized`) and compared with the float model on the
calibration inputs. The export fails if the largest output difference exceeds
`--quantization_tolerance` (default 0.1) times the range of the float outputs.
On the small test models the difference is 1 to 2 % of the range. The written
files are decoded again and must reproduce the simulated int8 result exactly.
(Every export ends with this read-back; for float models the decoded images
must compute exactly what the graph computes with the parameters as stored.)

### `inference_u8`

`ModelRuntime::inference_u8`, and `ModelRuntime::train_sample_u8` for training,
compute the quantised input as
`clamp(pixel + inputZeroPoint, -128, 127)`. With `--inference_u8` the exporter
writes `inputZeroPoint = -128` and `inputScale = --u8_scale` (default 1/255),
so the exported model takes `pixel * scale` and `inference_u8(pixel)` equals
`inference(pixel * scale)` exactly. A normalisation
`(pixel * scale - mean[c]) / std[c]` (`--u8_mean`, `--u8_std`) is folded into
the first layer, which must be a `Conv2d` or `Linear`. With `--u8_scale 1`
the mean and std are given in pixel values. `--calibration_data` then holds
pixel values (0..255).

Limit: in this convention real 0 is always the black pixel. A zero-padded first
convolution of the original model pads the *normalised* image with 0, i.e.
with the colour `mean`. Folding a mean that is not 0 into a padded first
convolution is therefore not exact at the image border; the exporter refuses
it. `--u8_allow_border_mismatch` accepts it: the first-layer outputs away from
the border are still verified exactly, the deviation of the model output is
reported, and the quantised model is verified against the folded float model.
Folding `std` alone, any mean into an unpadded first layer, or any
normalisation into a `Linear` is exact.

## 6. Binary writer

The binding description of the model format is [`file_format.md`](file_format.md).
`--layout 3` (default) writes the layout it describes, `--layout 2` the
layout of the models written before layout 3 existed (section 10 there). The
field lists of both layouts are also in `nmcm/parser/config.md` (layout 3) and
`nmcm/parser/config_layout2.md` (layout 2); both files are generated from the
tables in `nmcm_common/nmcf/layout.py`. Tests compare these tables with the
tables of `file_format.md`, with `tools/validate_model.py` and with the C++
reader (section 8).

| | Layout 2 | Layout 3 |
| --- | --- | --- |
| `version` (default) | `02.00.00` | `03.00.00` |
| model header | 36 bytes | 44 bytes (+ `inputScale`, `inputZeroPoint`, `reserved`) |
| layer prefix | `id: u8`, `layerNr: u8`, `predecessorNr: u8` | `id: u8`, `layerNr: u16`, `predecessorNr: u8` |
| quantisation trailer | none | 12 bytes at the end of every layer header |
| layers | ids 1 to 16 | ids 1 to 20 |
| most layers | 256 | 4096 |
| not possible | `Add`, `Mul`, `LSTM`, `GRU`, fused activations, more than 255 groups, quantisation scales | |

Structure of the files:

```
model image      model header | layer offset table (u32 per layer) | layer blob 0 | layer blob 1 | ...
layer blob       layer header | predecessor table (u16 each) | frozen blocks | weight scales | padding
trainable image  parameter blocks only, in layer order: weights block, bias block
```

- `weightsTrainableOffset`/`biasTrainableOffset`: byte offsets into the
  trainable image. `weightsFrozenOffset`/`biasFrozenOffset`/`weightScalesOffset`:
  byte offsets from the first byte of the layer header; these blocks lie in
  the layer, behind the header and the predecessor table, in the order frozen
  weights, frozen bias, weight scales. Weight scales are always stored in the
  layer, also when the parameter blocks are in the trainable image. Offsets of
  absent blocks and the three mask offsets are 0 (the exporter writes no masks).
- Every block starts on a 4-byte boundary; every layer blob is padded to a
  multiple of 4 bytes, so blocks are aligned in the file as well.
- Blocks: `Linear`/`Conv2d`: weight (PyTorch order) and bias. BatchNorm:
  weights block = gamma then running mean, bias block = beta then running
  variance. `LSTM`/`GRU`: weights block = `W_ih` then `W_hh`, bias block =
  `b_ih` then `b_hh`, the PyTorch tensors unchanged.
- The runtime always uses `eps = 1e-5` for BatchNorm and the format has no
  field for it. For another `eps` the stored running variance is shifted by
  `eps - 1e-5`, which gives the same result; the export log says so.
- Predecessor table: always written, one entry per input, the `layerNr` of
  the producing layer (always smaller than the layer's own number). Layer 0
  reads the model input; its table is the single entry 0.
- `Add`: `dimensionInputX` and `dimensionInput2X` are the element counts,
  `channels` is the first dimension of the tensor (1 for a vector).

### What the format cannot express

The exporter checks these rules of `file_format.md` before it writes anything
and stops with an error that names the layer:

- **Only layer 0 reads the model input.** A predecessor entry is the number of
  an earlier layer; there is no value for the model input. A model in which a
  later layer reads the input as well, for example a skip connection that
  starts at the model input (`x + f(x)` with `x` the input), is rejected:
  `layer 1 (Add) reads the model input, but in the model format only layer 0
  can`. Such a model needs one first layer that every branch starts from; the
  exporter does not insert one, because that changes the layers of the model.
  (`nn.Dropout(0.0)` as the first module of the PyTorch model does it: a
  `Dropout` layer with rate 0 is the identity in inference and in training.)
- **The first layer has one input.** An `Add` cannot be layer 0.
- **Scales and zero points.** A scale (model input, layer output) is 0.0 (not
  specified) or a positive finite float32 value; a zero point is an int8 value
  and 0 without a scale. Weight scales exist only on `Conv2d` and `Linear`
  layers with int8 weights, either one for the layer or one per output channel
  (`Conv2d`: `channelsOut`, `Linear`: `dimensionOutputX`), and each is a
  positive finite float32 value. Reserved fields and unused flag bits are 0.
- Layout 2 only: `Add`, `LSTM`, `GRU`, fused activations, scales, more than
  255 groups and more than 256 layers need layout 3.

The format allows a few things the exporter's graph does not hold: `Mul`
layers (id 18, reserved), a single weight scale on `BatchNorm`, `LSTM` and
`GRU` layers or on float weights, and int8 parameter blocks without weight
scales (the runtime then uses the scales of its own configuration). The
exporter's reader (`nmcm_common.nmcf.read_model`) validates such images like
the C++ reader. Rebuilding a graph from them (`to_graph`) raises
`UnrepresentableError`; the checker then reports a valid model and says why
the graph check was skipped.

| Option | Default | Meaning |
| --- | --- | --- |
| `--layout 2\|3` | 3 | layout of the model image |
| `--format_version MM.mm.pp` | per layout | content of the `version` field; its major number must select the layout |
| `--config file.md` | none | a layout description in the syntax of `config.md`: its version selects the layout, and its field tables are checked against the built-in ones (the layout is fixed by the C++ runtime; a deviating file is an error) |
| `--param_encoding float32\|float16` | `float32` | encoding of float parameters (float16 rounded like the runtime, halves away from zero); int8 weights of quantised layers are always int8 with a float32 bias |
| `--frozen_placement trainable\|model` | `trainable` | where parameters with `requires_grad=False` are stored, see below |

**Frozen parameters.** The format can keep frozen parameters in the model
image (flash), and the runtime executes them from there: a weight block or
bias block that is stored frozen is read in place, gets no gradient and no
optimizer state, and only the trainable blocks make up the trainable image
(`doc/quantisation.md`, section 5; this includes `LSTM` and `GRU` layers).
`--frozen_placement model` writes the parameters with `requires_grad=False`
that way. It is what a model needs whose feature extractor stays in flash
while its head is trained: the trainable image, the SRAM working copy and a
checkpoint then hold the head alone, and `LastLayerTraining` or
`FrozenLayerTraining` plan the training memory for the head alone
(`doc/on_device_training.md`, "Memory of partial training").

The default is `trainable`: every parameter goes into the trainable image,
the log says so, and which layers are trained on the device is chosen with
`TrainingConfig` alone. The default dates from the time when the runtime
executed trainable blocks only; it was kept because it changes no exported
model and leaves every training mode open on the device. A block must be
frozen or trainable as a whole (the exporter never splits one).

## 7. Outputs

| File | Content | Change against the previous exporter |
| --- | --- | --- |
| `model.hex` | model image (raw binary, despite the name) | written by the new writer; layout 3 by default |
| `model_trainable.hex` | trainable image (raw binary) | now holds weights *and* bias blocks |
| `model.json` | the header and every layer with all header fields in file order, the predecessor table and the parameter blocks (`--no-json_data` leaves the values out) | produced by reading the written files back; keys are the field names of the format |
| `model_types.h`, `model_structs.h`, `model_enums.h` | C++ description of the layout that was written (`--no-headers` skips them) | generated from the built-in tables instead of `config.md`; `DataEncodingId` gains `Int8`, layout 3 gains `ActivationKind`. The v2 runtime does not include them (it has `model_format.hpp`) |

`nmcm_checker` reads `model.hex` (and `model_trainable.hex`) in either layout,
applies the rules of `file_format.md` like the C++ reader does, rebuilds the
model graph and can write the same JSON (`--json`).

## 8. Tests

```bash
python3 -m unittest discover -s nmcm/tests -p "test_*.py"     # numpy only, about 8 s
ctest --preset host-debug -R "nmcm|exporter"
```

`nmcm/tests` covers the graph, the executor (against plain-loop
implementations), every pass, the writer (every header decoded with struct
formats written out by hand, both layouts), the reader, MobileNetV1-like,
MobileNetV2-like, LSTM and GRU models, the front-end logic (with stand-in
modules and hand-written traces), the PyTorch adapters against a stand-in for
the PyTorch API, and the command line tools. `test_frontend_torch.py` needs
PyTorch and skips itself without it.

The exporter's description of the format is compared with the three other
descriptions that exist:

**`doc/file_format.md`.** `test_file_format_doc.py` reads the Markdown tables
of the document (model header, layer prefix, trailer, `ParamOffsets`, the
eleven layer header types, the enumerations, the layer ids and the header
sizes of both layouts) and compares them entry by entry (offset, size, type,
name) with `nmcm_common/nmcf/layout.py`.

**`tools/validate_model.py`.** `test_validate_model_tool.py` exports models
that together use every header type and every layer id (a MobileNetV3-like model
brings `Mul`), in both layouts, with float32, float16 and int8
parameters, frozen blocks, fused activations, skip connections, 300 groups and
300 layers, and runs `tools/validate_model.py --dump` on them. Every line of
the dump has to equal what was written. "What was written" comes from
`nmcm/tests/written.py`, which derives it from the graph and the document, not
from the exporter's writer or reader.

**The rules beyond the tables.** `nmcm/tests/format_cases.py` builds 81 small
images, each valid or breaking exactly one rule of `file_format.md`
(predecessor tables, binary layers, scales and zero points, weight scales,
block positions, model header against the layers, versions, what layout 2 is
lenient about). The exporter's reader (`test_format_rules.py`),
`tools/validate_model.py` (`test_validate_model_tool.py`) and the C++ reader
(the cross-check below) have to give the same verdict on every image.

**Cross-check with the C++ reader and runtime.**
`nmcm/tests/make_crosscheck_cases.py` exports small models in layout 3 and
stores what was written (the records of `written.py`) and what the numpy
executor computes for every layer. `tests/test_exporter_crosscheck.cpp` then,
for every model,

1. validates the images with the C++ reader;
2. compares the parsed `ModelInfo` and every field of every `LayerInfo` with
   the record (id, layer number, header size, predecessors, input and output
   shape, second input, encodings, block amounts, kernel, padding, stride,
   dilation, groups, dropout rate, activation, output scale and zero point,
   weight scale count, the recurrent fields), reads the weight scales through
   `ModelView::weight_scale` and the parameter blocks through the parsed
   offsets, and compares them with the values of the graph;
3. if the runtime can execute the model: runs the inference and compares every
   layer output and the model output with the numpy values.

Which models are executed is decided per feature in `tests/CMakeLists.txt`,
one line each (`run`, `validate` or `off`):

| Line in `tests/CMakeLists.txt` | Models | Now |
| --- | --- | --- |
| (always) | `mlp`, `cnn`, `mobilenet_v1_batchnorm`, `mobilenet_v1_folded`, `batchnorm1d`, `nonsquare`, `max_pool_padding_dilation`, `adaptive_avg_pool1d`, `cnn_float16` | executed |
| (always) | `mlp_frozen_blocks` (every block frozen in the model image, an empty trainable image) | executed |
| `EDGEIST_EXPORTER_CROSSCHECK_ACTIVATIONS` | `standalone_activations` (ids 12 to 16) | `run` |
| `EDGEIST_EXPORTER_CROSSCHECK_FUSED` | `mobilenet_v1_fused`, `linear_fused`, `hardswish_fused` (every fused activation kind) | `run` |
| `EDGEIST_EXPORTER_CROSSCHECK_GROUPS16` | `depthwise_300_groups` | `run` |
| `EDGEIST_EXPORTER_CROSSCHECK_ADD` | `mobilenet_v2`, `mobilenet_v2_fused`, `add_fused_activation` | `run` |
| `EDGEIST_EXPORTER_CROSSCHECK_RECURRENT` | `lstm_classifier`, `lstm_stacked`, `gru_classifier`, `gru_stacked` | `run` |
| `EDGEIST_EXPORTER_CROSSCHECK_INT8` | `mobilenet_v1_int8_per_channel`, `mobilenet_v1_int8_per_layer` | `run` |
| `EDGEIST_EXPORTER_CROSSCHECK_INFERENCE_U8` | `cnn_inference_u8` | `run` |

Every feature is executed today. `validate` is for a feature that the runtime
rejects: steps 1 and 2 only, and the test prints what the runtime answers to
each of these models. Changing a line from `validate` to `run` adds step 3;
inputs and expected values are always generated. For `inference_u8` the line
also compiles the call of `ModelRuntime::inference_u8(ConstSpan<std::uint8_t>,
Span<float>)` into the test; the model output is then compared, there is no
trace for this call. `EDGEIST_EXPORTER_CROSSCHECK_LAYOUT` (3) can be set to 2: the base
models and the standalone activations are then written and checked in layout
2 and the other features are left out.

The same test compares the sizes of the exporter's headers of both layouts
with `sizeof()` of the C++ structures, and the exporter's float16 conversion
and int8 quantisation with `float32_to_float16_bits` and `quantize_int8` on
some 38 000 probe values, thousands of them exact halves. With float16
inference the runtime reproduces the exporter's float16 simulation exactly on
the test model.

CMake registers these tests only if numpy is available for the Python it
found.

## 9. What was not executed

The exporter was written without PyTorch. (The pretrained MobileNets of torchvision are read
without it, section 3.1: their graphs are written out by hand and checked against every tensor of
the files and against photos, not against PyTorch itself.) On 2026-11-24 its tests ran with
PyTorch 2.15.0 (Python 3.13, numpy 2.5) for the first time, all passing:

- `nmcm/tests/test_frontend_torch.py` (nine tests) converts real PyTorch models
  (sequential, residual, LSTM and GRU, the `SimpleNN` of this repository) through
  `nmcm_common/frontends/torch_fx.py`, `torch_hooks.py` and `torch_verify.py` and
  compares with their outputs.
- The whole suite of `nmcm/tests` with PyTorch installed: 305 tests. Without PyTorch the
  adapters still run in `nmcm/tests/test_frontend_adapters.py` against a stand-in that
  imitates the PyTorch calls they make (`nmcm/tests/fake_torch.py`): that finds mistakes
  in the adapters, not wrong assumptions about PyTorch.

Still not executed: `nmcm_generator` and `nmcm_packer` (unchanged, they need torch and
torchvision), and PyTorch versions other than 2.15.

Against the C++ runtime, in layout 3:

- **Read and executed, every model of the cross-check:** chains and graphs of
  the layers with the ids 1 to 17, 19 and 20, with fused activations (all six
  kinds), folded BatchNorm, grouped and depthwise convolutions (up to 300
  groups), float32 and float16 parameters, and frozen blocks in the model
  image. The runtime computes what the numpy executor computes, layer by
  layer. The steps in which this became true:
  - the `LSTM` and `GRU` classifiers, single and stacked, when the runtime got
    recurrent layers: the numpy executor and the runtime agreed without a
    change on either side;
  - models with `Add` layers and skip connections (`mobilenet_v2`,
    `mobilenet_v2_fused`, `add_fused_activation`) when the runtime got graph
    execution;
  - the int8 models with scales from the model (per channel and per layer) and
    the `inference_u8` model when the runtime got quantisation from the model
    (`doc/quantisation.md`): the int8 arithmetic of section 5 and the
    `inference_u8` convention are now verified against the runtime, value by
    value, and no longer against the numpy executor alone;
  - `mlp_frozen_blocks` when the runtime got frozen parameter blocks.
- **Two deviations of the int8 simulation from the runtime** were found by
  that comparison and corrected in the exporter; neither changed an exported
  model of the tests.
  `round_half_away()` computed `floor(abs(x) + 0.5)` in the type of `x`, which
  rounds the largest float32 below one half (0.49999997) up to 1 and moves an
  odd 24-bit integer to its even neighbour; `std::round` does neither. It now
  truncates and steps away from zero when the fraction is at least one half,
  which is exact. `quantize()` gave the zero point for a finite value whose
  quotient `value / scale` is beyond the float32 range; the runtime saturates
  such a value to -128 or 127 and gives the zero point only for a value (or a
  scale) that is itself not usable. `nmcm/tests/test_numeric.py` and
  `nmcm/tests/test_quantize.py` compare both functions with exact rational
  rounding and with `quantize_int8` written out statement by statement.
- **Not read by the exporter's cross-check:** training. The exporter writes
  which blocks are trainable; what the runtime does with them
  (`doc/on_device_training.md`) is tested in `tests/`.

## 10. Differences to the previous exporter

Found while replacing the encoders. Items 1, 2, 3 and 6 were reproduced by
running the previous encoder classes with a stand-in for `torch`, item 2 also
by feeding the previous field assignment to the C++ cross-check (the runtime
then computes different values). Items 4 and 5 follow from reading the
previous code and the runtime and were not executed (no PyTorch).

1. Trainable biases were written into the model image and their
   `biasTrainableOffset` was set to the offset of the weights (the block name
   `biasTrainable` did not match the `_trainable` test that selected the
   file). The trainable image held weights only and the runtime read the first
   weights of a layer as its bias. Both blocks are now in the trainable image
   with their own offsets.
2. `Conv2d`, `MaxPool2d` and `AdaptiveAvgPool2d` headers got the height in
   `dimension*X` and the width in `dimension*Y`; the runtime reads X as width
   and Y as height. Only non-square tensors were affected.
3. `nn.MaxPool2d` with a tuple as kernel size or stride produced a header two
   bytes longer than `MaxPool2dHeader`, because the tuple was written into the
   single-byte fields. The graph normalises these attributes and the writer
   rejects a kernel that is not square.
4. The hook run did not switch the model to evaluation mode. For a model saved
   in training mode the forward pass on random data updates the BatchNorm
   running statistics before they are read. BatchNorm with `eps != 1e-5` was
   exported with the unshifted variance.
5. Frozen parameters went into the model image, where the v2 runtime could not
   execute them at the time. The runtime now reads frozen blocks in place; see
   `--frozen_placement`.
6. `nn.Linear`/`nn.Conv2d` without bias stopped the export (`KeyError`), and
   int8 had no encoding number.

The per-layer encoder classes (`nmcm_common.layers`), `Header`,
`HexConverter`, `Masks` and the copied `torchsummary` were replaced by the
graph, the layout tables and the writer. `config.md` no longer drives the
writer; it documents the layout and is checked against it.
