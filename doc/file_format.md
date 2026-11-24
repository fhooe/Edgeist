# NMCF model format

This is the specification of the binary model format that the Edgeist runtime reads
(`runtime/include/edgeist/runtime/model_format.hpp`, `runtime/src/model_format.cpp`).
It describes **layout 3** completely and lists how **layout 2**, the format of all models
written before layout 3, differs from it. `tools/validate_model.py` is a second,
independent reader of both layouts; its field tables are the ones printed here.

Section 3.3 describes *partition images*: the images of one node of a cluster, which hold
the parameters of the node's own layers only.

The last section, "Historical design notes", is the original sketch of the format. It is
kept for reference and is not a specification.

Related pages: [`exporter.md`](exporter.md) (the writer of this format),
[`graph_execution.md`](graph_execution.md) (what predecessor tables mean at run time),
[`quantisation.md`](quantisation.md) (scales, zero points, frozen blocks),
[`activations.md`](activations.md) (the `activation` field),
[`recurrent_layers.md`](recurrent_layers.md); index: [`README.md`](README.md).

## 1. Files and conventions

A model consists of two images:

- the **model image**: model header, offset table and one block per layer. It is
  read-only and can stay in flash.
- the **trainable image**: the parameter blocks that training changes, without any
  header. Layer headers refer to it by byte offset.

All values are little endian. All structures are packed: there is no padding, and
fields are not aligned. Types used below: `u8`, `u16`, `u32` unsigned integers, `i16`
signed integer, `f32` IEEE 754 binary32.

Tensors are stored channel major. A tensor with `C` channels, height `H` and width `W`
has `C * H * W` elements, and element `(c, y, x)` has the index `(c * H + y) * W + x`.

## 2. Version and layout

The 8-byte `version` field of the model header holds ASCII `MM.mm.pp`. The reader takes
the layout from the major number, the first two bytes:

| `version` major | Layout | Meaning |
| --- | --- | --- |
| not two ASCII digits, or `00` to `02` | 2 | read exactly as before layout 3 existed (existing models, the placeholder `00.00.00`, `02.00.00`) |
| `03` | 3 | the layout described here |
| `04` and above | – | rejected: the model is newer than the reader |

Only the two major bytes are looked at. Writers write `03.00.00`.

## 3. Structure of the model image

```
offset 0               model header                   44 bytes
offset 44              offset table                   layerNrs * u32
(partition image)      partition descriptor           32 bytes (section 3.3)
offset >= headerSize   layer 0
...                    layer 1 ... layer layerNrs - 1
```

- **Offset table**: one `u32` per layer, the byte offset of the layer in the model
  image. Every offset is at least `headerSize` and smaller than the size of the image,
  and the offsets are strictly increasing.
- The **bytes of a layer** reach from its offset to the offset of the next layer; the
  last layer reaches to the end of the image.
- A **layer** is, in this order:
  1. the layer header of its type (section 6); it begins with the layer prefix and ends
     with the quantisation trailer (section 5);
  2. the predecessor table: `predecessorNr` entries of `u16` (section 8);
  3. data blocks, anywhere behind the table and addressed by offsets in the header:
     weight scales (section 5.2), frozen weights and frozen bias (sections 5.3 and 9).

### 3.1 Model header (44 bytes)

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 2 | u16 | `headerSize` | bytes of this header plus the offset table; at least 44 + 4 * `layerNrs`, at most the size of the image |
| 2 | 4 | u32 | `magicNumber` | `0x46434D4E`: the bytes `4E 4D 43 46`, "NMCF" |
| 6 | 8 | u8[8] | `version` | ASCII `MM.mm.pp`, selects the layout; `03.00.00` for this layout |
| 14 | 2 | u16 | `layerNrs` | number of layers, 1 to 4096 |
| 16 | 2 | u16 | `channelsIn` | model input: channels |
| 18 | 4 | u32 | `dimensionInputX` | model input: width |
| 22 | 4 | u32 | `dimensionInputY` | model input: height |
| 26 | 2 | u16 | `channelsOut` | model output: channels |
| 28 | 4 | u32 | `dimensionOutputX` | model output: width |
| 32 | 4 | u32 | `dimensionOutputY` | model output: height |
| 36 | 4 | f32 | `inputScale` | int8 scale of the model input; 0.0 = not specified |
| 40 | 2 | i16 | `inputZeroPoint` | int8 zero point of the model input, -128 to 127; 0 when `inputScale` is 0 |
| 42 | 2 | u16 | `flags` | bit 0: partition image (section 3.3); every other bit is 0 |

- The input tensor is `{channelsIn, dimensionInputY, dimensionInputX}`, the output
  tensor `{channelsOut, dimensionOutputY, dimensionOutputX}`. No dimension may be 0.
- The element count of the model input must equal the element count of the input of
  layer 0, and the element count of the model output must equal the element count of
  the output of the last layer. Only element counts are compared, not shapes.
- The first 36 bytes (up to and including `dimensionOutputY`) are the model header of
  layout 2.
- `flags` 0 marks a complete image. Readers written before partition images existed
  required the field (then called `reserved`) to be 0, so they turn a partition image
  down instead of misreading it.

### 3.2 Partition descriptor (32 bytes)

Only in a partition image (`flags` bit 0), directly behind the offset table, at offset
`44 + 4 * layerNrs`; `headerSize` is at least `44 + 4 * layerNrs + 32`.

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 2 | u16 | `descriptorBytes` | 32, the size of this descriptor |
| 2 | 2 | u16 | `firstLayer` | first layer whose parameters the image holds |
| 4 | 2 | u16 | `lastLayer` | one behind the last such layer; `firstLayer < lastLayer <= layerNrs` |
| 6 | 2 | u16 | `reserved` | 0 |
| 8 | 4 | u32 | `completeModelBytes` | bytes of the complete model image the partition image was cut from |
| 12 | 4 | u32 | `completeModelCrc` | CRC-32 of that complete model image: the identity of the model |
| 16 | 4 | u32 | `completeTrainableBytes` | bytes of the complete trainable image |
| 20 | 4 | u32 | `completeTrainableCrc` | CRC-32 of the complete trainable image (the weights training starts from) |
| 24 | 4 | u32 | `trainableOffset` | where the trainable image of the partition begins in the complete one |
| 28 | 4 | u32 | `trainableBytes` | bytes of the trainable image of the partition; `trainableOffset + trainableBytes <= completeTrainableBytes` |

The CRC-32 is the reflected one (polynomial `0xEDB88320`, initial value and final XOR
`0xFFFFFFFF`), `edgeist::crc32` and Python's `zlib.crc32`.

### 3.3 Partition images

A cluster divides the layers of a model among its nodes (`doc/distributed_protocol.md`).
A *partition image* is the model image and the trainable image of one node: it holds the
parameter blocks of the node's layers `[firstLayer, lastLayer)` (its *partition*) and the
headers and predecessor tables of every layer. So every node knows the shapes, the graph
and the cuts of the whole model, but stores only the parameters it computes with, and a
distributed model can be larger than any one node. Section 11 says what the runtime
executes of it.

**Model image.** The model header and the offset table are those of a complete image, with
`flags` bit 0 set and a `headerSize` that includes the descriptor. Then the layers:

- A layer of the partition is stored as in the complete image: header, predecessor table,
  frozen blocks, weight scales; offsets from the start of the layer keep their values.
- Every other layer is stored as its header and its predecessor table only. All header
  fields keep their values (shapes, parameter amounts and encodings, `weightScaleCount`,
  the quantisation, the trainable offsets), except the offsets that point into the bytes
  of the layer itself, which are 0: `weightsFrozenOffset`, `biasFrozenOffset`,
  `weightScalesOffset` and the three mask offsets. Its frozen blocks and weight scales are
  stored by the node that holds the layer.

**Trainable image.** The trainable offsets in the layer headers are offsets in the
*complete* trainable image, in every image. The trainable image of a partition is its
*window* of the complete one, the bytes `[trainableOffset, trainableOffset +
trainableBytes)`, so an offset `o` of the header is byte `o - trainableOffset` of the
partition's trainable image. The window of the layers `[a, b)` is `[begin(a), begin(b))`,
where `begin(0) = 0`, `begin(layerNrs) = completeTrainableBytes`, and `begin(l)` is
otherwise the smallest offset of a trainable block of a layer from `l` on
(`completeTrainableBytes` when there is none). The windows of the partitions of a table
therefore lie one behind the other: the trainable images of all nodes, in the order of the
nodes, are the complete trainable image. A partition that trains nothing has an empty
trainable image.

**Rules** (in addition to those of a complete image; a reader checks them):

1. `flags` has no bit other than bit 0; the descriptor fits into `headerSize`, has
   `descriptorBytes = 32` and `reserved = 0`, names a non-empty layer range of the model
   and a window inside the complete trainable image.
2. The trainable image that comes with the model image has exactly `trainableBytes` bytes.
3. Every trainable block of a layer of the partition lies in the window; every trainable
   block of another layer lies inside the complete trainable image and outside the window.
4. A layer outside the partition has 0 in the offsets into its own bytes (above).
5. The window is the window of the partition: `trainableOffset = begin(firstLayer)` and
   `trainableOffset + trainableBytes = begin(lastLayer)`, computed from the layer headers.

Rules 3 and 5 can only hold for a complete trainable image whose blocks are stored in the
order of the layers, as the exporter writes them; such an image cannot be divided into
partition images.

**Cutting.** Writers cut a partition image out of the complete images in one way, so that
every tool gives the same bytes (`write_partition_image` in
`runtime/include/edgeist/runtime/partition_image.hpp`, `write_partition` in
`nmcm_common.nmcf.writer`): the model header as above with `headerSize = 44 + 4 *
layerNrs + 32`; the offset table; the descriptor; every layer of the partition as it is in
the complete image (from its offset to the offset of the next layer), every other layer as
header and predecessor table with the offsets into its own bytes set to 0, each of them
padded with zero bytes to a multiple of 4. A partition begins and ends at a valid cut
(section 8, `doc/graph_execution.md` section 6). `nmcm_common.nmcf.writer.join_partitions`
puts the images of a table together again and checks the result against the sizes and
CRC-32 of the descriptor: for images that the exporter wrote, cutting and joining is
lossless.

**Identity.** `completeModelCrc` is `model_fingerprint()` of the complete model image. The
nodes of a cluster compare it when a session starts, so complete images and partition
images of the same model can be mixed in one cluster. A checkpoint stays bound to the
image of its own node (`doc/checkpointing.md`).

## 4. Enumerations

`DataEncodingId` (`dataEncoding`, `biasEncoding`):

| Value | Encoding | Bytes per value | Accepted |
| ---: | --- | ---: | --- |
| 0 | float32 | 4 | yes |
| 1 | float16 (IEEE 754 binary16) | 2 | yes |
| 2 | float64 | 8 | no |
| 3 | int32 | 4 | no |
| 4 | int64 | 8 | no |
| 5 | int8 | 1 | yes |

A parameter block in an encoding that is not accepted, or with an unknown value, makes
the model invalid.

`ActivationKind` (`activation`): 0 `None`, 1 `ReLU`, 2 `ReLU6`, 3 `Sigmoid`, 4 `Tanh`,
5 `HardSigmoid` (`ReLU6(x + 3) / 6`), 6 `HardSwish` (`x * ReLU6(x + 3) / 6`). Other
values make the model invalid.

Layer ids:

| Id | Layer | Header type | Header bytes | Layouts |
| ---: | --- | --- | ---: | --- |
| 1 | `Linear` | Linear | 69 | 2, 3 |
| 2 | `Flatten` | Unary | 24 | 2, 3 |
| 3 | `Conv2d` | Conv2d | 91 | 2, 3 |
| 4 | `Dropout` | Dropout | 28 | 2, 3 |
| 5 | `MaxPool2d` | MaxPool2d | 40 | 2, 3 |
| 6 | `ReLU` | Unary | 24 | 2, 3 |
| 7 | `Softmax` | Unary | 24 | 2, 3 |
| 8 | `AdaptiveAvgPool1d` | AdaptiveAvgPool1d | 28 | 2, 3 |
| 9 | `AdaptiveAvgPool2d` | AdaptiveAvgPool2d | 36 | 2, 3 |
| 10 | `BatchNorm1d` | BatchNorm1d | 67 | 2, 3 |
| 11 | `BatchNorm2d` | BatchNorm2d | 71 | 2, 3 |
| 12 | `ReLU6` | Unary | 24 | 2, 3 |
| 13 | `Sigmoid` | Unary | 24 | 2, 3 |
| 14 | `Tanh` | Unary | 24 | 2, 3 |
| 15 | `HardSigmoid` | Unary | 24 | 2, 3 |
| 16 | `HardSwish` | Unary | 24 | 2, 3 |
| 17 | `Add` | Binary | 28 | 3 |
| 18 | `Mul` | Binary | 28 | 3 |
| 19 | `LSTM` | Recurrent | 72 | 3 |
| 20 | `GRU` | Recurrent | 72 | 3 |

Any other id makes the model invalid. Depthwise and pointwise convolutions are `Conv2d`
layers with the corresponding `groups` and kernel size; they have no ids of their own.

## 5. Parts shared by the layer headers

### 5.1 Layer prefix (4 bytes)

Every layer header starts with:

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 1 | u8 | `id` | layer id, see the table of layer ids |
| 1 | 2 | u16 | `layerNr` | position of the layer in the offset table, starting at 0 |
| 3 | 1 | u8 | `predecessorNr` | number of entries of the predecessor table behind the header |

`layerNr` must equal the index of the layer in the offset table.

### 5.2 Quantisation trailer `TensorQuant` (12 bytes)

Every layer header ends with:

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 4 | f32 | `outputScale` | scale of the layer output; 0.0 = not specified |
| 4 | 2 | i16 | `outputZeroPoint` | int8 zero point of the layer output |
| 6 | 2 | u16 | `weightScaleCount` | 0 = not specified, 1 = one scale for the layer, number of output channels = one scale per channel |
| 8 | 4 | u32 | `weightScalesOffset` | byte offset of `float32[weightScaleCount]` from the start of the layer |

- `outputScale` is 0.0 or a positive finite number. `outputZeroPoint` is between -128
  and 127 and must be 0 when `outputScale` is 0.0.
- `weightScaleCount` may be
  - 0 for every layer;
  - 1 for a layer with weights: `Linear`, `Conv2d`, `BatchNorm1d`, `BatchNorm2d`,
    `LSTM`, `GRU`;
  - the number of output channels for `Linear` (`dimensionOutputX`, one scale per
    output row) and `Conv2d` (`channelsOut`).
- With a count above 0, `float32[weightScaleCount]` is stored at byte offset
  `weightScalesOffset` from the start of the layer. The block lies behind the header and
  the predecessor table (`weightScalesOffset >= header bytes + 2 * predecessorNr`) and
  ends inside the bytes of the layer. Every scale is a positive finite number. With a
  count of 0, `weightScalesOffset` is not looked at; write 0.
- Meaning: an int8 activation `q` stands for `(q - zeroPoint) * scale`; an int8 weight
  `q` of output channel `c` stands for `q * weightScale[c]` (or `q * weightScale[0]` with
  one scale). "Not specified" means that the runtime uses the scales of its
  `QuantizationConfig`. A layer with weight scales is meant to store its bias as float32
  (`biasEncoding` = 0); the reader does not enforce this, the runtime does (section 11).
  `doc/quantisation.md` describes how the runtime computes with these parameters.

### 5.3 Parameter offsets `ParamOffsets` (28 bytes)

Headers of layers with parameters contain:

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 4 | u32 | `pruningMaskOffset` | 0, or an offset smaller than the size of the layer (reserved for pruning masks, not used by the runtime) |
| 4 | 4 | u32 | `weightsMaskOffset` | as `pruningMaskOffset` |
| 8 | 4 | u32 | `weightsTrainableOffset` | byte offset of the trainable weight block in the **trainable image** |
| 12 | 4 | u32 | `weightsFrozenOffset` | byte offset of the frozen weight block from the **start of the layer** in the model image |
| 16 | 4 | u32 | `biasMaskOffset` | as `pruningMaskOffset` |
| 20 | 4 | u32 | `biasTrainableOffset` | byte offset of the trainable bias block in the **trainable image** |
| 24 | 4 | u32 | `biasFrozenOffset` | byte offset of the frozen bias block from the **start of the layer** in the model image |

- A weight block holds `weightsAmount...` values in `dataEncoding`, a bias block
  `biasAmount...` values in `biasEncoding` (headers without a `biasEncoding` field store
  the bias in `dataEncoding`).
- A trainable block must lie inside the trainable image. A frozen block must lie inside
  the bytes of its layer, behind the header and the predecessor table.
- The offset of a block with an amount of 0 is not looked at; write 0.
- Layout of the values inside the blocks: section 9.

## 6. Layer header types

Each table is the complete header: prefix, type-specific fields, `ParamOffsets` where
the layer has parameters, trailer. "Shape" is the tensor the reader derives; sizes of
connected layers are compared by element count (section 8).

### 6.1 Linear (69 bytes) — id 1

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 1 | u8 | `id` | layer id, see the table of layer ids |
| 1 | 2 | u16 | `layerNr` | position of the layer in the offset table, starting at 0 |
| 3 | 1 | u8 | `predecessorNr` | number of entries of the predecessor table behind the header |
| 4 | 4 | u32 | `dimensionInputX` | input features I |
| 8 | 4 | u32 | `dimensionOutputX` | output features O |
| 12 | 1 | u8 | `dataEncoding` | `DataEncodingId` of the weight blocks |
| 13 | 1 | u8 | `biasEncoding` | `DataEncodingId` of the bias blocks |
| 14 | 1 | u8 | `activation` | fused `ActivationKind` |
| 15 | 4 | u32 | `weightsAmountFrozen` | weight values in the model image |
| 19 | 4 | u32 | `weightsAmountTrainable` | weight values in the trainable image |
| 23 | 2 | u16 | `biasAmountFrozen` | bias values in the model image |
| 25 | 4 | u32 | `biasAmountTrainable` | bias values in the trainable image |
| 29 | 4 | u32 | `pruningMaskOffset` | `ParamOffsets`: 0, or an offset inside the layer (not used by the runtime) |
| 33 | 4 | u32 | `weightsMaskOffset` | `ParamOffsets`: 0, or an offset inside the layer (not used by the runtime) |
| 37 | 4 | u32 | `weightsTrainableOffset` | `ParamOffsets`: byte offset of the trainable weights in the trainable image |
| 41 | 4 | u32 | `weightsFrozenOffset` | `ParamOffsets`: byte offset of the frozen weights from the start of the layer |
| 45 | 4 | u32 | `biasMaskOffset` | `ParamOffsets`: 0, or an offset inside the layer (not used by the runtime) |
| 49 | 4 | u32 | `biasTrainableOffset` | `ParamOffsets`: byte offset of the trainable bias in the trainable image |
| 53 | 4 | u32 | `biasFrozenOffset` | `ParamOffsets`: byte offset of the frozen bias from the start of the layer |
| 57 | 4 | f32 | `outputScale` | trailer: scale of the layer output; 0.0 = not specified |
| 61 | 2 | i16 | `outputZeroPoint` | trailer: int8 zero point of the layer output |
| 63 | 2 | u16 | `weightScaleCount` | trailer: number of weight scales |
| 65 | 4 | u32 | `weightScalesOffset` | trailer: where the weight scales are, from the start of the layer |

- Shapes: input `{1, 1, I}`, output `{1, 1, O}`; I and O are not 0.
- `weightsAmountFrozen + weightsAmountTrainable = I * O`,
  `biasAmountFrozen + biasAmountTrainable = O`.
- The fused activation is applied to the float result of the layer before the result is
  stored in the tensor's type.

### 6.2 Conv2d (91 bytes) — id 3

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 1 | u8 | `id` | layer id, see the table of layer ids |
| 1 | 2 | u16 | `layerNr` | position of the layer in the offset table, starting at 0 |
| 3 | 1 | u8 | `predecessorNr` | number of entries of the predecessor table behind the header |
| 4 | 4 | u32 | `dimensionInputX` | input width |
| 8 | 4 | u32 | `dimensionInputY` | input height |
| 12 | 4 | u32 | `dimensionOutputX` | output width |
| 16 | 4 | u32 | `dimensionOutputY` | output height |
| 20 | 2 | u16 | `channelsIn` | input channels |
| 22 | 2 | u16 | `channelsOut` | output channels |
| 24 | 1 | u8 | `kernelSize[0]` | kernel height |
| 25 | 1 | u8 | `kernelSize[1]` | kernel width |
| 26 | 1 | u8 | `padding[0]` | padding above and below |
| 27 | 1 | u8 | `padding[1]` | padding left and right |
| 28 | 1 | u8 | `stride[0]` | vertical stride |
| 29 | 1 | u8 | `stride[1]` | horizontal stride |
| 30 | 1 | u8 | `dilation[0]` | vertical dilation |
| 31 | 1 | u8 | `dilation[1]` | horizontal dilation |
| 32 | 2 | u16 | `groups` | groups; 0 is read as 1 |
| 34 | 1 | u8 | `dataEncoding` | `DataEncodingId` of the weight blocks |
| 35 | 1 | u8 | `biasEncoding` | `DataEncodingId` of the bias blocks |
| 36 | 1 | u8 | `activation` | fused `ActivationKind` |
| 37 | 4 | u32 | `weightsAmountFrozen` | weight values in the model image |
| 41 | 4 | u32 | `weightsAmountTrainable` | weight values in the trainable image |
| 45 | 2 | u16 | `biasAmountFrozen` | bias values in the model image |
| 47 | 4 | u32 | `biasAmountTrainable` | bias values in the trainable image |
| 51 | 4 | u32 | `pruningMaskOffset` | `ParamOffsets`: 0, or an offset inside the layer (not used by the runtime) |
| 55 | 4 | u32 | `weightsMaskOffset` | `ParamOffsets`: 0, or an offset inside the layer (not used by the runtime) |
| 59 | 4 | u32 | `weightsTrainableOffset` | `ParamOffsets`: byte offset of the trainable weights in the trainable image |
| 63 | 4 | u32 | `weightsFrozenOffset` | `ParamOffsets`: byte offset of the frozen weights from the start of the layer |
| 67 | 4 | u32 | `biasMaskOffset` | `ParamOffsets`: 0, or an offset inside the layer (not used by the runtime) |
| 71 | 4 | u32 | `biasTrainableOffset` | `ParamOffsets`: byte offset of the trainable bias in the trainable image |
| 75 | 4 | u32 | `biasFrozenOffset` | `ParamOffsets`: byte offset of the frozen bias from the start of the layer |
| 79 | 4 | f32 | `outputScale` | trailer: scale of the layer output; 0.0 = not specified |
| 83 | 2 | i16 | `outputZeroPoint` | trailer: int8 zero point of the layer output |
| 85 | 2 | u16 | `weightScaleCount` | trailer: number of weight scales |
| 87 | 4 | u32 | `weightScalesOffset` | trailer: where the weight scales are, from the start of the layer |

- Shapes: input `{channelsIn, dimensionInputY, dimensionInputX}`, output
  `{channelsOut, dimensionOutputY, dimensionOutputX}`.
- `groups` divides `channelsIn` and `channelsOut`.
- Kernel sizes, strides and dilations are at least 1, and the output size is the usual
  `floor((in + 2 * padding - dilation * (kernel - 1) - 1) / stride) + 1` per direction.
  The reader checks neither; the layer refuses to run with a 0 and computes exactly the
  output positions the header announces.
- `weightsAmountFrozen + weightsAmountTrainable = channelsOut * (channelsIn / groups) * kernelSize[0] * kernelSize[1]`,
  `biasAmountFrozen + biasAmountTrainable = channelsOut`.
- The fused activation is applied as for Linear.

### 6.3 MaxPool2d (40 bytes) — id 5

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 1 | u8 | `id` | layer id, see the table of layer ids |
| 1 | 2 | u16 | `layerNr` | position of the layer in the offset table, starting at 0 |
| 3 | 1 | u8 | `predecessorNr` | number of entries of the predecessor table behind the header |
| 4 | 4 | u32 | `dimensionInputX` | input width |
| 8 | 4 | u32 | `dimensionInputY` | input height |
| 12 | 4 | u32 | `dimensionOutputX` | output width |
| 16 | 4 | u32 | `dimensionOutputY` | output height |
| 20 | 2 | u16 | `channelsIn` | input channels |
| 22 | 2 | u16 | `channelsOut` | output channels, equal to `channelsIn` |
| 24 | 1 | u8 | `kernelSize` | kernel height and width |
| 25 | 1 | u8 | `padding` | padding on every side |
| 26 | 1 | u8 | `stride` | stride in both directions; 0 is read as 1 |
| 27 | 1 | u8 | `dilation` | dilation in both directions; 0 is read as 1 |
| 28 | 4 | f32 | `outputScale` | trailer: scale of the layer output; 0.0 = not specified |
| 32 | 2 | i16 | `outputZeroPoint` | trailer: int8 zero point of the layer output |
| 34 | 2 | u16 | `weightScaleCount` | trailer: number of weight scales |
| 36 | 4 | u32 | `weightScalesOffset` | trailer: where the weight scales are, from the start of the layer |

- Shapes: input `{channelsIn, dimensionInputY, dimensionInputX}`, output
  `{channelsOut, dimensionOutputY, dimensionOutputX}`.

### 6.4 Unary (24 bytes) — ids 2, 6, 7, 12 to 16

`Flatten`, `ReLU`, `Softmax`, `ReLU6`, `Sigmoid`, `Tanh`, `HardSigmoid`, `HardSwish`.

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 1 | u8 | `id` | layer id, see the table of layer ids |
| 1 | 2 | u16 | `layerNr` | position of the layer in the offset table, starting at 0 |
| 3 | 1 | u8 | `predecessorNr` | number of entries of the predecessor table behind the header |
| 4 | 4 | u32 | `dimensionInputX` | elements of the input |
| 8 | 4 | u32 | `dimensionOutputX` | elements of the output, equal to `dimensionInputX` |
| 12 | 4 | f32 | `outputScale` | trailer: scale of the layer output; 0.0 = not specified |
| 16 | 2 | i16 | `outputZeroPoint` | trailer: int8 zero point of the layer output |
| 18 | 2 | u16 | `weightScaleCount` | trailer: number of weight scales |
| 20 | 4 | u32 | `weightScalesOffset` | trailer: where the weight scales are, from the start of the layer |

- Shapes: input and output `{1, 1, dimensionInputX}`; not 0.

### 6.5 BatchNorm1d (67 bytes) — id 10

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 1 | u8 | `id` | layer id, see the table of layer ids |
| 1 | 2 | u16 | `layerNr` | position of the layer in the offset table, starting at 0 |
| 3 | 1 | u8 | `predecessorNr` | number of entries of the predecessor table behind the header |
| 4 | 4 | u32 | `dimensionInputX` | features C |
| 8 | 4 | u32 | `dimensionOutputX` | equal to `dimensionInputX` |
| 12 | 1 | u8 | `dataEncoding` | `DataEncodingId` of the weight blocks |
| 13 | 4 | u32 | `weightsAmountFrozen` | weight values in the model image |
| 17 | 4 | u32 | `weightsAmountTrainable` | weight values in the trainable image |
| 21 | 2 | u16 | `biasAmountFrozen` | bias values in the model image |
| 23 | 4 | u32 | `biasAmountTrainable` | bias values in the trainable image |
| 27 | 4 | u32 | `pruningMaskOffset` | `ParamOffsets`: 0, or an offset inside the layer (not used by the runtime) |
| 31 | 4 | u32 | `weightsMaskOffset` | `ParamOffsets`: 0, or an offset inside the layer (not used by the runtime) |
| 35 | 4 | u32 | `weightsTrainableOffset` | `ParamOffsets`: byte offset of the trainable weights in the trainable image |
| 39 | 4 | u32 | `weightsFrozenOffset` | `ParamOffsets`: byte offset of the frozen weights from the start of the layer |
| 43 | 4 | u32 | `biasMaskOffset` | `ParamOffsets`: 0, or an offset inside the layer (not used by the runtime) |
| 47 | 4 | u32 | `biasTrainableOffset` | `ParamOffsets`: byte offset of the trainable bias in the trainable image |
| 51 | 4 | u32 | `biasFrozenOffset` | `ParamOffsets`: byte offset of the frozen bias from the start of the layer |
| 55 | 4 | f32 | `outputScale` | trailer: scale of the layer output; 0.0 = not specified |
| 59 | 2 | i16 | `outputZeroPoint` | trailer: int8 zero point of the layer output |
| 61 | 2 | u16 | `weightScaleCount` | trailer: number of weight scales |
| 63 | 4 | u32 | `weightScalesOffset` | trailer: where the weight scales are, from the start of the layer |

- Shapes: input and output `{1, 1, C}`.
- Weight amounts sum to `2 * C`, bias amounts sum to `2 * C` (section 9).

### 6.6 BatchNorm2d (71 bytes) — id 11

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 1 | u8 | `id` | layer id, see the table of layer ids |
| 1 | 2 | u16 | `layerNr` | position of the layer in the offset table, starting at 0 |
| 3 | 1 | u8 | `predecessorNr` | number of entries of the predecessor table behind the header |
| 4 | 4 | u32 | `dimensionInputX` | elements of the input: channels times the elements per channel |
| 8 | 4 | u32 | `dimensionOutputX` | equal to `dimensionInputX` |
| 12 | 2 | u16 | `channelsIn` | channels C; divides `dimensionInputX` |
| 14 | 2 | u16 | `channelsOut` | equal to `channelsIn` |
| 16 | 1 | u8 | `dataEncoding` | `DataEncodingId` of the weight blocks |
| 17 | 4 | u32 | `weightsAmountFrozen` | weight values in the model image |
| 21 | 4 | u32 | `weightsAmountTrainable` | weight values in the trainable image |
| 25 | 2 | u16 | `biasAmountFrozen` | bias values in the model image |
| 27 | 4 | u32 | `biasAmountTrainable` | bias values in the trainable image |
| 31 | 4 | u32 | `pruningMaskOffset` | `ParamOffsets`: 0, or an offset inside the layer (not used by the runtime) |
| 35 | 4 | u32 | `weightsMaskOffset` | `ParamOffsets`: 0, or an offset inside the layer (not used by the runtime) |
| 39 | 4 | u32 | `weightsTrainableOffset` | `ParamOffsets`: byte offset of the trainable weights in the trainable image |
| 43 | 4 | u32 | `weightsFrozenOffset` | `ParamOffsets`: byte offset of the frozen weights from the start of the layer |
| 47 | 4 | u32 | `biasMaskOffset` | `ParamOffsets`: 0, or an offset inside the layer (not used by the runtime) |
| 51 | 4 | u32 | `biasTrainableOffset` | `ParamOffsets`: byte offset of the trainable bias in the trainable image |
| 55 | 4 | u32 | `biasFrozenOffset` | `ParamOffsets`: byte offset of the frozen bias from the start of the layer |
| 59 | 4 | f32 | `outputScale` | trailer: scale of the layer output; 0.0 = not specified |
| 63 | 2 | i16 | `outputZeroPoint` | trailer: int8 zero point of the layer output |
| 65 | 2 | u16 | `weightScaleCount` | trailer: number of weight scales |
| 67 | 4 | u32 | `weightScalesOffset` | trailer: where the weight scales are, from the start of the layer |

- Shapes: input and output `{C, 1, dimensionInputX / C}`.
- Weight amounts sum to `2 * C`, bias amounts sum to `2 * C` (section 9).

### 6.7 AdaptiveAvgPool1d (28 bytes) — id 8

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 1 | u8 | `id` | layer id, see the table of layer ids |
| 1 | 2 | u16 | `layerNr` | position of the layer in the offset table, starting at 0 |
| 3 | 1 | u8 | `predecessorNr` | number of entries of the predecessor table behind the header |
| 4 | 4 | u32 | `dimensionInputX` | input length per channel |
| 8 | 4 | u32 | `dimensionOutputX` | output length per channel |
| 12 | 2 | u16 | `channelsIn` | channels |
| 14 | 2 | u16 | `channelsOut` | equal to `channelsIn` |
| 16 | 4 | f32 | `outputScale` | trailer: scale of the layer output; 0.0 = not specified |
| 20 | 2 | i16 | `outputZeroPoint` | trailer: int8 zero point of the layer output |
| 22 | 2 | u16 | `weightScaleCount` | trailer: number of weight scales |
| 24 | 4 | u32 | `weightScalesOffset` | trailer: where the weight scales are, from the start of the layer |

- Shapes: input `{channelsIn, 1, dimensionInputX}`, output `{channelsOut, 1, dimensionOutputX}`.

### 6.8 AdaptiveAvgPool2d (36 bytes) — id 9

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 1 | u8 | `id` | layer id, see the table of layer ids |
| 1 | 2 | u16 | `layerNr` | position of the layer in the offset table, starting at 0 |
| 3 | 1 | u8 | `predecessorNr` | number of entries of the predecessor table behind the header |
| 4 | 4 | u32 | `dimensionInputX` | input width |
| 8 | 4 | u32 | `dimensionInputY` | input height |
| 12 | 4 | u32 | `dimensionOutputX` | output width |
| 16 | 4 | u32 | `dimensionOutputY` | output height |
| 20 | 2 | u16 | `channelsIn` | channels |
| 22 | 2 | u16 | `channelsOut` | equal to `channelsIn` |
| 24 | 4 | f32 | `outputScale` | trailer: scale of the layer output; 0.0 = not specified |
| 28 | 2 | i16 | `outputZeroPoint` | trailer: int8 zero point of the layer output |
| 30 | 2 | u16 | `weightScaleCount` | trailer: number of weight scales |
| 32 | 4 | u32 | `weightScalesOffset` | trailer: where the weight scales are, from the start of the layer |

- Shapes: input `{channelsIn, dimensionInputY, dimensionInputX}`, output
  `{channelsOut, dimensionOutputY, dimensionOutputX}`.

### 6.9 Dropout (28 bytes) — id 4

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 1 | u8 | `id` | layer id, see the table of layer ids |
| 1 | 2 | u16 | `layerNr` | position of the layer in the offset table, starting at 0 |
| 3 | 1 | u8 | `predecessorNr` | number of entries of the predecessor table behind the header |
| 4 | 4 | u32 | `dimensionInputX` | elements of the input |
| 8 | 4 | u32 | `dimensionOutputX` | equal to `dimensionInputX` |
| 12 | 4 | f32 | `dropoutRate` | probability of dropping an element during training, 0.0 <= rate < 1.0 |
| 16 | 4 | f32 | `outputScale` | trailer: scale of the layer output; 0.0 = not specified |
| 20 | 2 | i16 | `outputZeroPoint` | trailer: int8 zero point of the layer output |
| 22 | 2 | u16 | `weightScaleCount` | trailer: number of weight scales |
| 24 | 4 | u32 | `weightScalesOffset` | trailer: where the weight scales are, from the start of the layer |

- Shapes: input and output `{1, 1, dimensionInputX}`; not 0.

### 6.10 Binary (28 bytes) — ids 17 `Add`, 18 `Mul`

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 1 | u8 | `id` | layer id, see the table of layer ids |
| 1 | 2 | u16 | `layerNr` | position of the layer in the offset table, starting at 0 |
| 3 | 1 | u8 | `predecessorNr` | 2 |
| 4 | 4 | u32 | `dimensionInputX` | elements of the first input and of the output |
| 8 | 4 | u32 | `dimensionInput2X` | elements of the second input |
| 12 | 2 | u16 | `channels` | channels of the first input and of the output; divides `dimensionInputX` |
| 14 | 1 | u8 | `activation` | fused `ActivationKind` |
| 15 | 1 | u8 | `reserved` | 0 |
| 16 | 4 | f32 | `outputScale` | trailer: scale of the layer output; 0.0 = not specified |
| 20 | 2 | i16 | `outputZeroPoint` | trailer: int8 zero point of the layer output |
| 22 | 2 | u16 | `weightScaleCount` | trailer: number of weight scales |
| 24 | 4 | u32 | `weightScalesOffset` | trailer: where the weight scales are, from the start of the layer |

- Shapes: first input and output `{channels, 1, dimensionInputX / channels}`.
- The predecessor table has exactly two entries: the first and the second input.
- `Add`: `dimensionInput2X = dimensionInputX`; the output is the element-wise sum, with
  the fused activation applied to it.
- `Mul`: `dimensionInput2X` equals `dimensionInputX` (element-wise product) or `channels`
  (one value per channel, which scales the `dimensionInputX / channels` elements of its
  channel: the squeeze-and-excitation of MobileNetV3); the fused activation is applied to
  the product.

### 6.11 Recurrent (72 bytes) — ids 19 `LSTM`, 20 `GRU`

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | --- | --- | --- |
| 0 | 1 | u8 | `id` | layer id, see the table of layer ids |
| 1 | 2 | u16 | `layerNr` | position of the layer in the offset table, starting at 0 |
| 3 | 1 | u8 | `predecessorNr` | number of entries of the predecessor table behind the header |
| 4 | 2 | u16 | `inputSize` | features per time step, I |
| 6 | 2 | u16 | `hiddenSize` | hidden units, H |
| 8 | 4 | u32 | `timeSteps` | time steps, T |
| 12 | 1 | u8 | `flags` | bit 0: the output is the whole sequence; bits 1 to 7 are 0 |
| 13 | 1 | u8 | `dataEncoding` | `DataEncodingId` of the weight blocks |
| 14 | 1 | u8 | `biasEncoding` | `DataEncodingId` of the bias blocks |
| 15 | 1 | u8 | `reserved` | 0 |
| 16 | 4 | u32 | `weightsAmountFrozen` | weight values in the model image |
| 20 | 4 | u32 | `weightsAmountTrainable` | weight values in the trainable image |
| 24 | 4 | u32 | `biasAmountFrozen` | bias values in the model image |
| 28 | 4 | u32 | `biasAmountTrainable` | bias values in the trainable image |
| 32 | 4 | u32 | `pruningMaskOffset` | `ParamOffsets`: 0, or an offset inside the layer (not used by the runtime) |
| 36 | 4 | u32 | `weightsMaskOffset` | `ParamOffsets`: 0, or an offset inside the layer (not used by the runtime) |
| 40 | 4 | u32 | `weightsTrainableOffset` | `ParamOffsets`: byte offset of the trainable weights in the trainable image |
| 44 | 4 | u32 | `weightsFrozenOffset` | `ParamOffsets`: byte offset of the frozen weights from the start of the layer |
| 48 | 4 | u32 | `biasMaskOffset` | `ParamOffsets`: 0, or an offset inside the layer (not used by the runtime) |
| 52 | 4 | u32 | `biasTrainableOffset` | `ParamOffsets`: byte offset of the trainable bias in the trainable image |
| 56 | 4 | u32 | `biasFrozenOffset` | `ParamOffsets`: byte offset of the frozen bias from the start of the layer |
| 60 | 4 | f32 | `outputScale` | trailer: scale of the layer output; 0.0 = not specified |
| 64 | 2 | i16 | `outputZeroPoint` | trailer: int8 zero point of the layer output |
| 66 | 2 | u16 | `weightScaleCount` | trailer: number of weight scales |
| 68 | 4 | u32 | `weightScalesOffset` | trailer: where the weight scales are, from the start of the layer |

- I, H and T are not 0.
- A sequence is stored time major, one row of features per step. Shapes: input
  `{T, 1, I}`; output `{T, 1, H}` with flag bit 0 (the whole sequence) and `{1, 1, H}`
  without (the last step). Element `(t, i)` has the index `t * I + i`.
- A model whose first layer is recurrent has `channelsIn = T`, `dimensionInputY = 1`,
  `dimensionInputX = I` in the model header.
- With G = 4 for `LSTM` and G = 3 for `GRU`:
  `weightsAmountFrozen + weightsAmountTrainable = G * H * (I + H)`,
  `biasAmountFrozen + biasAmountTrainable = 2 * G * H` (block layout in section 9).
- Note that `biasAmountFrozen` is a `u32` here; in the other headers it is a `u16`.
- Stacked recurrent networks are consecutive layers; all but the last set flag bit 0.

## 7. Sizes at a glance

| Header | Layout 3 | Layout 2 |
| --- | ---: | ---: |
| Model header | 44 | 36 |
| Partition descriptor | 32 | – |
| Layer prefix | 4 | 3 |
| `TensorQuant` | 12 | – |
| `ParamOffsets` | 28 | 28 |
| Linear | 69 | 54 |
| Conv2d | 91 | 75 |
| MaxPool2d | 40 | 27 |
| Unary | 24 | 11 |
| BatchNorm1d | 67 | 54 |
| BatchNorm2d | 71 | 58 |
| AdaptiveAvgPool1d | 28 | 15 |
| AdaptiveAvgPool2d | 36 | 23 |
| Dropout | 28 | 15 |
| Binary | 28 | – |
| Recurrent | 72 | – |

`model_format.hpp` asserts these sizes at compile time, `tools/validate_model.py` when
it starts.

## 8. Predecessor table

Directly behind every layer header come `predecessorNr` entries of `u16`. They say
where the inputs of the layer come from.

- An entry is the `layerNr` of the layer whose output is the input. It must be
  **smaller than the layer's own number**: a layer reads earlier layers only.
- **The model input** is read by layer 0, and only by layer 0. Layer 0 has no earlier
  layer; its table holds the single entry `0`, which here denotes the model input (this
  is what the exporter has always written). No other layer can name the model input.
- A layer with one input (every type except Binary) has **one entry, or none**. An
  omitted table (`predecessorNr = 0`) means "the previous layer": layer `i - 1` for layer
  `i`, the model input for layer 0.
- A **Binary** layer has **exactly two entries**: first input, second input. It cannot be
  layer 0. Both entries may name the same layer.
- **The model output** is the output of the last layer.
- **Sizes**: every input of a layer must have the element count of the output it reads:
  `dimensionInputX` (or the product of the input shape) against the output of the first
  predecessor, `dimensionInput2X` against the output of the second.

Writers should always write the table: `{i - 1}` for layer `i` of a plain chain, `{0}`
for layer 0, the two source layers for a Binary layer.

A model is a **plain chain** when every layer has one input and reads the layer directly
before it (written or omitted tables). Other tables describe graphs with skip
connections.

## 9. Parameter blocks

Values inside a block are stored consecutively in the block's encoding.

| Layer | Weight block | Bias block |
| --- | --- | --- |
| `Linear` | `O` rows of `I` values; `w[o * I + i]` multiplies input `i` for output `o` | `O` values |
| `Conv2d` | index `((oc * (channelsIn / groups) + ic) * kernelSize[0] + ky) * kernelSize[1] + kx`, with `ic` counted inside the group of `oc` (PyTorch's `weight` tensor, flattened) | `channelsOut` values |
| `BatchNorm1d`, `BatchNorm2d` | `C` values gamma (weight), then `C` values running mean | `C` values beta (bias), then `C` values running variance |
| `LSTM`, `GRU` | `W_ih`: `G * H` rows of `I` values, then `W_hh`: `G * H` rows of `H` values | `b_ih`: `G * H` values, then `b_hh`: `G * H` values |

For the recurrent layers the rows are in PyTorch's gate order: i, f, g, o for `LSTM` and
r, z, n for `GRU`, so `weight_ih_l0`, `weight_hh_l0`, `bias_ih_l0` and `bias_hh_l0` are
copied unchanged. The equations are PyTorch's; for `GRU`
`n = tanh(W_in x + b_in + r * (W_hn h + b_hn))` and `h' = (1 - z) * n + z * h`.

A layer may split a block into a frozen part (in the model image) and a trainable part
(in the trainable image); the amounts in the header say how many values each part has.
The format does not say which values of the block are the frozen ones: that is what the
mask offsets were reserved for, and no reader uses them. In practice a block is either
entirely trainable or entirely frozen.

## 10. Layout 2

Layout 2 is read exactly as before layout 3 existed. Relative to the description above:

- The model header is the first 36 bytes: there is no `inputScale`, `inputZeroPoint` or
  `reserved`. The offset table starts at offset 36, and `headerSize` is at least
  `36 + 4 * layerNrs`.
- The layer prefix is 3 bytes: `id: u8`, `layerNr: u8`, `predecessorNr: u8`. A model has
  at most 256 layers.
- No header has a trailer.
- `Linear` and `Conv2d` have no `biasEncoding` and no `activation` field: the bias is
  stored in `dataEncoding` and there is no fused activation.
- `Conv2d` `groups` is a `u8`.
- All other fields are the same, in the same order. The header sizes are in section 7.
- Ids 17 to 20 do not exist.
- There are no partition images (the model header has no `flags` field).
- The reader keeps the leniencies it always had: the entries of the predecessor table of
  layer 0 are not looked at; a layer may have more predecessor entries than inputs (the
  first one counts); the model header's input and output sizes are not compared with the
  layers; and a frozen block only has to end inside its layer.
- Everything else of sections 8 and 9 applies to layout 2 as well, in particular the
  meaning of the predecessor table and the size check along it.

## 11. Valid models and executable models

A model that follows this document is valid: `ModelView::validate` and
`tools/validate_model.py` accept it. The runtime does not execute everything that is
valid. A partition image is executed for its own partition only: `ModelRuntime::init`,
`MemoryPlanner::estimate` and `resolve_partition` reject every other layer range, the
whole model included, with `InvalidArgument` ("the model image is a partition image of
another layer range"); `describe_partition` resolves the other ranges of a partition
table, which a node does not execute. `ModelInfo::partition_image` and
`ModelInfo::holds_parameters()` say what an image holds. The same three functions
reject, with `UnsupportedLayer` and a message that names the reason:

- a model in which the output of a layer other than the last one is read by no later
  layer (`require_supported_graph` in `graph_plan.hpp`);
- a layer range that would have to hold more than 16 tensors at once (`plan_graph` in
  `graph_plan.hpp`; see `doc/graph_execution.md`, section 4).

`Add` layers and predecessor tables that are not a plain chain are executed
(`doc/graph_execution.md`). Quantisation stored in the model (scales, zero points, weight
scales, a float32 bias) and frozen parameter blocks are executed; `doc/quantisation.md`
describes how. The same three functions reject, with `UnsupportedLayer` or
`UnsupportedDataEncoding` (`runtime/include/edgeist/runtime/model_requirements.hpp`), what
the runtime gives no meaning to:

- a weight block or bias block that is partly frozen and partly trainable (each block
  must be entirely one or the other; weights and bias of a layer are independent);
- weight scales on a layer other than `Linear` and `Conv2d`, on weights that are not
  stored as int8, or together with a bias that is not stored as float32;
- a `biasEncoding` that differs from `dataEncoding` and is not float32, and any such
  difference on a layer other than `Linear` and `Conv2d`;
- scales of any kind in a model with `LSTM` or `GRU` layers.

`ModelRuntime::init` further requires the weights of every layer, frozen or trainable, to
be stored in the execution type, and rejects a training mode

- that would train the weights of a `Conv2d` layer with weight scales (`UnsupportedLayer`;
  a `Linear` layer with weight scales is trained), and
- for a runtime that owns a layer with a fused `HardSwish` (the derivative of `HardSwish`
  needs the value before the activation, which a fused layer does not keep; a standalone
  `HardSwish` layer is trainable).

`LSTM` and `GRU` layers are executed (`doc/recurrent_layers.md`). A training mode that
trains a recurrent layer, or a layer in front of one, needs
`TrainingConfig::bptt_window > 0`; otherwise `init` returns `InvalidArgument`.

## 12. Historical design notes

What follows is the first sketch of the format, kept unchanged. Field names, sizes and
ids in it do not describe what the runtime reads.

### File format for model translation

#### Idea

In order to use a neural network with a µC in both the forward pass and the backward pass, the model generated (with pytorch) should be saved in a format that enables efficient processing on a µC.

#### Data format

- Endianness
- Alignment

#### Format

The format consists of the following elements:

1. Header
   1. Header size
   2. Magic number
      1. 0x4E4D434D (NMCF) (Neural Micro Controller Framework)
   3. Basic information about the network
      1. version (not all layer types and activation functions are supported in version 1)
      2. Feature map: what was used in this network (data types, supported layers, activation functions, etc.)
      3. File size
      4. Number of layers (layers and activation functions are separate layers)
      5. Input format
         1. Size
      6. Output format
         1. Size
   4. Offset table
      1. Offset for efficient addressing of the respective layers
      2. Layers (for details on layer types, see the section below)
      3. Backup
         1. Checksum

#### Layers

##### Fully Connected

1. Layer No.: int
2. ID: 1
3. predecessorNo.: int
4. predecessors[predecessorNo.]: int
5. Structure
   1. dimensionInputX: int
   2. dimensionOutputX: int
   3. Data encoding: Datatype
   4. pruned: bool
   5. trainableWeights: int
   6. trainableBias: int
6. Data:
   1. Data Header
      1. Offset pruneMask
      2. Offset weightsMask
      3. Offset weightsTrainable
      4. Offset weightsFrozen
      5. Offset biasMask
      6. Offset biasTrainable
      7. Offset biasFrozen
   2. if (pruned) Prune_mask [kernelSize[0] * kernelSize[1] * channelsOut + dimensionOutputX * dimensionOutputY]: bool
   3. if (trainableWeights>0) weightsMask [kernelSize[0] * kernelSize[1] * channelsOut + dimensionOutputX * dimensionOutputY]: bool
   4. weightsTrainable[ trainableWeights ]: Datatype //loaded into SRAM, empty if all are frozen
   5. weightsFrozen[size * size * channelsOut - trainableWeights]: Datatype //remains in flash, is empty if all are trainable
   6. if (trainableWeights>0) biasMask [kernelSize[0] * kernelSize[1] * channelsOut + dimensionOutputX * dimensionOutputY]: bool
   7. biasTrainable[ trainableBias]: Datatype //loaded into SRAM, empty if all are frozen
   8. biasFrozen[channelsOut - trainableBias]: Datatype //remains in flash, empty if all are trainable

###### Explanation

Depending on the bitmask entry of trainableMask and pruneMask, the respective pointers in weightsTrainable or weightsFrozen are increased or not.
+ Test case

##### Conv1D

1. Layer No.: int
2. ID: 2
3. predecessorNo.: int
4. predecessors[predecessorNo.]: int
5. Dimension
   1. dimensionInputX: int
   2. dimensionOutputX: int
   3. channelsIn: int
   4. channelsOut: int
   5. kernelSize: [int,int]
   6. padding: [int,int]
   7. stride: [int,int]
   8. dilation: [int,int]
   9. groups: int
   10. Data encoding: Datatype
   11. pruned: bool
   12. trainableWeights: int
   13. trainableBias: int
6. Data
   1. Data Header
      1. Offset trainableMask
      2. Offset pruneMask
      3. Offset Kernel_trainable
      4. Offset Kernel_frozen
      5. Offset biasTrainable
      6. Offset biasFrozen
   2. if (trainableWeights>0 || trainableBias >0) trainableMask [(kernelSize + dimensionOutputX]: bool
   3. if (pruned) pruneMask [(kernelSize + dimensionOutputX]: bool
   4. weightsTrainable[ trainableWeights ]: Datatype //loaded into SRAM, empty if all are frozen
   5. weightsFrozen[kernelSize * channelsOut - trainableWeights]: Datatype //remains in flash, is empty if all are trainable
   6. biasTrainable[ trainableBias]: Datatype //loaded into SRAM, is empty if all are frozen
   7. biasFrozen[channelsOut - trainableBias]: Datatype //remains in flash, is empty if all are trainable

##### Conv2D

1. Layer No.: int
2. ID: 3
3. predecessorNo.: int
4. predecessors[predecessorNo.]: int
5. Dimension
   1. dimensionInputX: int
   2. dimensionInputY: int
   3. dimensionOutputX: int
   4. dimensionOutputX: int
   5. channelsIn: int
   6. channelsOut: int
   7. kernelSize: [int,int]
   8. padding: [int,int]
   9. stride: [int,int]
   10. dilation: [int,int]
   11. groups: int
   12. Data encoding: Datatype (enum, float32, float 16, .....)
   13. pruned: bool
   14. trainableWeights: int
   15. trainableBias: int
6. Data
   1. Data Header
      1. Offset trainableMask
      2. Offset pruneMask
      3. Offset Kernel_trainable
      4. Offset Kernel_frozen
      5. Offset biasTrainable
      6. Offset biasFrozen
   2. if (pruned) Prune_mask [kernelSize[0] * kernelSize[1] * channelsOut + dimensionOutputX * dimensionOutputY]: bool
   3. if (trainableWeights>0) weightsMask [kernelSize[0] * kernelSize[1] * channelsOut + dimensionOutputX * dimensionOutputY]: bool
   4. weightsTrainable[ trainableWeights ]: Datatype //loaded into SRAM, empty if all are frozen
   5. weightsFrozen[size * size * channelsOut - trainableWeights]: Datatype //remains in flash, is empty if all are trainable
   6. if (trainableWeights>0) biasMask [kernelSize[0] * kernelSize[1] * channelsOut + dimensionOutputX * dimensionOutputY]: bool
   7. biasTrainable[ trainableBias]: Datatype //loaded into SRAM, empty when all are frozen
   8. biasFrozen[channelsOut - trainableBias]: Datatype //remains in flash, empty when all are trainable

##### Depth-wise Convolution

= conv2D with groups = channelsIn

##### MaxPool2d

1. Layer No.: int
2. ID: 5
3. predecessorNo.: int
4. predecessors[predecessorNo.]: int
5. Dimension
   1. dimensionInputX: int
   2. dimensionInputY: int
   3. dimensionOutputX: int
   4. dimensionOutputY: int
   5. channelsIn: int
   6. channelsIn: out
   7. kernelSize: [int,int]
   8. padding: [int,int]
   9. stride: [int,int]
   10. dilation: [int,int]
6. Data
   1. none

##### ReLU

1. Layer No.: int
2. ID: 6
3. predecessorNo.: int
4. predecessors[predecessorNo.]: int
5. Dimension
   1. dimensionInputX: int
   2. dimensionOutputX: int
6. Data
   1. none

##### Other layers will be added during the course of the work.

#### Open issues/questions

- Parameters for optimizer in the layers?
- Packing
- and
- unpacking
- Predecessor in addition to layer number
- If there are multiple predecessors, how are they arranged (if PyTorch doesn't like it, screw it)
  - Weights are simply added element by element
- Trainable weights (bit mask for frozen_weights in pytorch) + layer by layer

#### Next Steps

1. Class diagram
2. Sequence diagram for retraining run
3. Initial implementation
4. Next class diagram

#### V1 known and accepted limitations

- 2DConvolutions
  - Kernel_size, stride, padding, and dilation only supported with x = y. The data format supports parameters with different height-to-weight ratios, but the implementation does not.
