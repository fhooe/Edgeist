# Memory budget on the NUCLEO-H563ZI

How much flash and RAM the reference models need on the NUCLEO-H563ZI, for inference and
for training, in int8 and in fp32, with the parameters frozen in the model image or
placed in the trainable image. Every number in the tables is a byte count that
`MemoryPlanner::estimate` reports or the size of an image; `tests/test_board_budget.cpp`
computes the tables and fails when a row of this document differs from what it computes.

Related: [`on_device_training.md`](on_device_training.md) (what a training mode keeps),
[`quantisation.md`](quantisation.md) (int8, frozen blocks), [`recurrent_layers.md`](recurrent_layers.md)
(state and BPTT cache), [`checkpointing.md`](checkpointing.md) (slots),
[`stm32h563zi.md`](stm32h563zi.md) (the firmware), [`architecture.md`](architecture.md)
(how the memory is planned).

## 1. The board

STM32H563ZI: 2 MiB of flash, 640 KiB of RAM. The linker script of the firmware
(`boards/nucleo-h563zi/startup/STM32H563xx_FLASH.ld`) divides them:

| Region | Size | Holds |
| --- | ---: | --- |
| `FLASH` | 1856 KiB | the firmware, the model image, the factory copy of the trainable image, the samples of the application |
| `CHECKPOINT` | 128 KiB | two checkpoint slots of 8 sectors (65536 bytes) each |
| (not used) | 64 KiB | kept free, see `stm32h563zi.md` |
| `RAM` | 640 KiB | the arena, the SRAM copy of the trainable image, sample buffers, lwIP, heap and stack |

- **A checkpoint slot** holds a trainable image of at most 65456 bytes (a slot minus 80
  bytes of header and commit marker). A larger trainable image needs a larger `CHECKPOINT`
  region: change the lengths in the `MEMORY` block of the linker script.
- **The arena** is a static buffer of `EDGEIST_BOARD_ARENA_BYTES`, by default 262144 bytes.
  `ModelRuntime::init` takes from it what the planner reports as `total_peak_sram_bytes`
  (plus the padding in front of its aligned blocks, at most `alignof(max_align_t) - 1`
  bytes each). In a cluster node the frame and work buffers of the node come from the same
  arena (`Node::arena_bytes`).
- **The SRAM copy of the trainable image** is a second static buffer of the size of the
  image. Training needs it. Inference can read the trainable image where it is stored
  (`StorageKind::Flash`, the factory copy or a checkpoint slot) and then needs no copy.
- **What the firmware needs besides that:** in the release build of the default
  application (`arm-none-eabi-gcc` 14.2, 2026-11-24), RAM use is 395156 bytes: the arena
  (262144), the weights (31400) and 101612 bytes for everything else (lwIP pools and heap,
  16 KiB heap, 16 KiB stack, sample buffers, driver state). That leaves about 553000 bytes
  for arena and SRAM copy together. The same build puts 261360 bytes into `FLASH`, 47194
  of them model, weights and samples. The linker prints both totals at the end of every
  build; take them from your build.

## 2. The reference models

| Model | Layers | Input | Remarks |
| --- | --- | --- | --- |
| MobileNetV1 0.25 | stem, 13 depthwise/pointwise pairs, global average pooling, `Flatten`, `Linear(256, 2)`: 30 layers | 96 x 96 x 3 | as an exporter writes it: BatchNorm folded, ReLU6 fused. int8: one weight scale per output channel, float32 bias, scale and zero point per tensor, 8-bit input. 208112 weights and 2738 bias values |
| LSTM classifier | `LSTM(9, 64)` over 128 steps, `Linear(64, 6)` | 128 x 9 | fp32; recurrent layers are not quantised. 19590 parameters |
| GRU classifier | `GRU(9, 64)` over 128 steps, `Linear(64, 6)` | 128 x 9 | fp32. 14790 parameters |
| MNIST example | `Linear(784, 10)`, `Softmax` | 784 | `examples/mnist_training`, the model of the default firmware application; fp32, layout 2 |

The first three are built by `mobilenet_v1_quarter()` and `recurrent_classifier()` in
`tests/test_support.hpp`. Placement of the parameter blocks:

- **frozen**: every block lies in the model image and is read in place from flash.
- **frozen, head trainable**: the classifier (`Linear`) lies in the trainable image,
  everything else in the model image.
- **trainable**: every block lies in the trainable image.

## 3. Flash

"Flash for the model" is the model image plus the factory copy of the trainable image;
both are stored in the `FLASH` region. The trainable image is also what a checkpoint
holds.

| Model | Encoding | Placement | Layers | Model image | Trainable image | Flash for the model | Trainable image fits a checkpoint slot |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| MobileNetV1 0.25 | int8 | frozen | 30 | 232822 | 0 | 232822 | no checkpoint needed |
| MobileNetV1 0.25 | int8 | frozen, head trainable | 30 | 232302 | 520 | 232822 | yes |
| MobileNetV1 0.25 | int8 | trainable | 30 | 13758 | 219064 | 232822 | no |
| MobileNetV1 0.25 | fp32 | frozen | 30 | 846210 | 0 | 846210 | no checkpoint needed |
| MobileNetV1 0.25 | fp32 | frozen, head trainable | 30 | 844154 | 2056 | 846210 | yes |
| MobileNetV1 0.25 | fp32 | trainable | 30 | 2810 | 843400 | 846210 | no |
| LSTM classifier | fp32 | frozen | 2 | 78557 | 0 | 78557 | no checkpoint needed |
| LSTM classifier | fp32 | frozen, head trainable | 2 | 76997 | 1560 | 78557 | yes |
| LSTM classifier | fp32 | trainable | 2 | 197 | 78360 | 78557 | no |
| GRU classifier | fp32 | frozen | 2 | 59357 | 0 | 59357 | no checkpoint needed |
| GRU classifier | fp32 | frozen, head trainable | 2 | 57797 | 1560 | 59357 | yes |
| GRU classifier | fp32 | trainable | 2 | 197 | 59160 | 59357 | yes |
| MNIST example | fp32 | trainable | 2 | 109 | 31400 | 31509 | yes |

- Placement does not change the sum: a block is stored once, in one image or the other.
  It changes what a checkpoint is and what training has to copy into SRAM.
- int8 stores the MobileNet in 232822 bytes, fp32 in 846210 bytes. Both fit the `FLASH`
  region next to the firmware.
- The trainable images of the MobileNet with every block trainable (219064 and 843400
  bytes) and of the LSTM classifier with every block trainable (78360 bytes) are larger
  than a checkpoint slot of the default linker script. With the head alone trainable a
  checkpoint is 520 bytes (int8 MobileNet), 2056 bytes (fp32 MobileNet) or 1560 bytes
  (recurrent classifiers).

## 4. RAM

Columns, with the field of `MemoryReport` they come from:

| Column | Field | Content |
| --- | --- | --- |
| Activation buffers | `activation_scratch_bytes` | two buffers of the largest tensor |
| Saved tensors, state, masks | `persistent_sram_bytes` | training: copies of the tensors that the backward pass reads, dropout masks; the state of recurrent layers (also for inference) |
| Gradient buffers, temporaries | `temporary_bytes` | training: two float32 gradient buffers, pooling indices; the gate buffer of recurrent layers (also for inference) |
| Parameter gradients | `gradient_bytes` | one float32 value per trained parameter |
| Optimizer state | `optimizer_state_bytes` | Momentum: one, Adam: two float32 values per trained parameter |
| BPTT cache | `bptt_cache_bytes` | per cached time step of a trained recurrent layer |
| Arena | `total_peak_sram_bytes` | the sum of the above (and of the hold slots of a model with skip connections, which these models do not have) |
| SRAM copy of the trainable image | `trainable_sram_bytes` | 0 when the image is read in place |
| RAM for the model | | arena plus SRAM copy |

Inference reads the trainable image in place (`StorageKind::Flash`); inference on the
SRAM copy of a training configuration needs the same arena and the copy in addition.
Head training is `LastLayerTraining`; "training of all layers" and the BPTT rows are
`FullTraining`. The last two columns compare the arena with the default arena (262144
bytes) and the RAM for the model with the whole RAM of the board (640 KiB); what the
firmware needs itself has to be subtracted (section 1), and no row lies between the two
limits.

| Model | Encoding | Placement | Use | Activation buffers | Saved tensors, state, masks | Gradient buffers, temporaries | Parameter gradients | Optimizer state | BPTT cache | Arena | SRAM copy of the trainable image | RAM for the model | Within the default arena | Within 640 KiB |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| MobileNetV1 0.25 | int8 | frozen | inference | 73728 | 0 | 0 | 0 | 0 | 0 | 73728 | 0 | 73728 | yes | yes |
| MobileNetV1 0.25 | int8 | frozen, head trainable | inference | 73728 | 0 | 0 | 0 | 0 | 0 | 73728 | 0 | 73728 | yes | yes |
| MobileNetV1 0.25 | int8 | frozen, head trainable | head training, SGD | 73728 | 256 | 2048 | 2056 | 0 | 0 | 78088 | 520 | 78608 | yes | yes |
| MobileNetV1 0.25 | int8 | frozen, head trainable | head training, Adam | 73728 | 256 | 2048 | 2056 | 4112 | 0 | 82200 | 520 | 82720 | yes | yes |
| MobileNetV1 0.25 | int8 | trainable | inference | 73728 | 0 | 0 | 0 | 0 | 0 | 73728 | 0 | 73728 | yes | yes |
| MobileNetV1 0.25 | int8 | trainable | head training, SGD | 73728 | 256 | 2048 | 2056 | 0 | 0 | 78088 | 219064 | 297152 | yes | yes |
| MobileNetV1 0.25 | int8 | trainable | head training, Adam | 73728 | 256 | 2048 | 2056 | 4112 | 0 | 82200 | 219064 | 301264 | yes | yes |
| MobileNetV1 0.25 | fp32 | frozen | inference | 294912 | 0 | 0 | 0 | 0 | 0 | 294912 | 0 | 294912 | no | yes |
| MobileNetV1 0.25 | fp32 | frozen, head trainable | inference | 294912 | 0 | 0 | 0 | 0 | 0 | 294912 | 0 | 294912 | no | yes |
| MobileNetV1 0.25 | fp32 | frozen, head trainable | head training, SGD | 294912 | 1024 | 2048 | 2056 | 0 | 0 | 300040 | 2056 | 302096 | no | yes |
| MobileNetV1 0.25 | fp32 | frozen, head trainable | head training, Adam | 294912 | 1024 | 2048 | 2056 | 4112 | 0 | 304152 | 2056 | 306208 | no | yes |
| MobileNetV1 0.25 | fp32 | trainable | inference | 294912 | 0 | 0 | 0 | 0 | 0 | 294912 | 0 | 294912 | no | yes |
| MobileNetV1 0.25 | fp32 | trainable | head training, SGD | 294912 | 1024 | 2048 | 2056 | 0 | 0 | 300040 | 843400 | 1143440 | no | no |
| MobileNetV1 0.25 | fp32 | trainable | head training, Adam | 294912 | 1024 | 2048 | 2056 | 4112 | 0 | 304152 | 843400 | 1147552 | no | no |
| MobileNetV1 0.25 | fp32 | trainable | training of all layers, SGD | 294912 | 1038848 | 294912 | 843400 | 0 | 0 | 2472072 | 843400 | 3315472 | no | no |
| MobileNetV1 0.25 | fp32 | trainable | training of all layers, Adam | 294912 | 1038848 | 294912 | 843400 | 1686800 | 0 | 4158872 | 843400 | 5002272 | no | no |
| LSTM classifier | fp32 | frozen | inference | 9216 | 512 | 1024 | 0 | 0 | 0 | 10752 | 0 | 10752 | yes | yes |
| LSTM classifier | fp32 | frozen, head trainable | inference | 9216 | 512 | 1024 | 0 | 0 | 0 | 10752 | 0 | 10752 | yes | yes |
| LSTM classifier | fp32 | frozen, head trainable | head training, SGD | 9216 | 768 | 1536 | 1560 | 0 | 0 | 13080 | 1560 | 14640 | yes | yes |
| LSTM classifier | fp32 | frozen, head trainable | head training, Adam | 9216 | 768 | 1536 | 1560 | 3120 | 0 | 16200 | 1560 | 17760 | yes | yes |
| LSTM classifier | fp32 | trainable | inference | 9216 | 512 | 1024 | 0 | 0 | 0 | 10752 | 0 | 10752 | yes | yes |
| LSTM classifier | fp32 | trainable | head training, SGD | 9216 | 768 | 1536 | 1560 | 0 | 0 | 13080 | 78360 | 91440 | yes | yes |
| LSTM classifier | fp32 | trainable | head training, Adam | 9216 | 768 | 1536 | 1560 | 3120 | 0 | 16200 | 78360 | 94560 | yes | yes |
| LSTM classifier | fp32 | trainable | training, BPTT over 16 steps, SGD | 9216 | 5376 | 10752 | 78360 | 0 | 24576 | 128280 | 78360 | 206640 | yes | yes |
| LSTM classifier | fp32 | trainable | training, BPTT over 128 steps, SGD | 9216 | 5376 | 10752 | 78360 | 0 | 196608 | 300312 | 78360 | 378672 | no | yes |
| LSTM classifier | fp32 | trainable | training, BPTT over 128 steps, Adam | 9216 | 5376 | 10752 | 78360 | 156720 | 196608 | 457032 | 78360 | 535392 | no | yes |
| GRU classifier | fp32 | frozen | inference | 9216 | 256 | 1024 | 0 | 0 | 0 | 10496 | 0 | 10496 | yes | yes |
| GRU classifier | fp32 | frozen, head trainable | inference | 9216 | 256 | 1024 | 0 | 0 | 0 | 10496 | 0 | 10496 | yes | yes |
| GRU classifier | fp32 | frozen, head trainable | head training, SGD | 9216 | 512 | 1536 | 1560 | 0 | 0 | 12824 | 1560 | 14384 | yes | yes |
| GRU classifier | fp32 | frozen, head trainable | head training, Adam | 9216 | 512 | 1536 | 1560 | 3120 | 0 | 15944 | 1560 | 17504 | yes | yes |
| GRU classifier | fp32 | trainable | inference | 9216 | 256 | 1024 | 0 | 0 | 0 | 10496 | 0 | 10496 | yes | yes |
| GRU classifier | fp32 | trainable | head training, SGD | 9216 | 512 | 1536 | 1560 | 0 | 0 | 12824 | 59160 | 71984 | yes | yes |
| GRU classifier | fp32 | trainable | head training, Adam | 9216 | 512 | 1536 | 1560 | 3120 | 0 | 15944 | 59160 | 75104 | yes | yes |
| GRU classifier | fp32 | trainable | training, BPTT over 16 steps, SGD | 9216 | 5120 | 10496 | 59160 | 0 | 20480 | 104472 | 59160 | 163632 | yes | yes |
| GRU classifier | fp32 | trainable | training, BPTT over 128 steps, SGD | 9216 | 5120 | 10496 | 59160 | 0 | 163840 | 247832 | 59160 | 306992 | yes | yes |
| GRU classifier | fp32 | trainable | training, BPTT over 128 steps, Adam | 9216 | 5120 | 10496 | 59160 | 118320 | 163840 | 366152 | 59160 | 425312 | no | yes |
| MNIST example | fp32 | trainable | inference | 6272 | 0 | 0 | 0 | 0 | 0 | 6272 | 0 | 6272 | yes | yes |
| MNIST example | fp32 | trainable | head training, SGD | 6272 | 3176 | 6272 | 31400 | 0 | 0 | 47120 | 31400 | 78520 | yes | yes |
| MNIST example | fp32 | trainable | head training, Adam | 6272 | 3176 | 6272 | 31400 | 62800 | 0 | 109920 | 31400 | 141320 | yes | yes |
| MNIST example | fp32 | trainable | training of all layers, SGD | 6272 | 3176 | 6272 | 31400 | 0 | 0 | 47120 | 31400 | 78520 | yes | yes |
| MNIST example | fp32 | trainable | training of all layers, Adam | 6272 | 3176 | 6272 | 31400 | 62800 | 0 | 109920 | 31400 | 141320 | yes | yes |

Uses that `ModelRuntime::init` turns down. The planner computes an arena for them
because it does not check what a training mode may train; `init` does:

| Model | Encoding | Placement | Use | Status of `ModelRuntime::init` | Arena the planner computes |
| --- | --- | --- | --- | --- | ---: |
| MobileNetV1 0.25 | int8 | trainable | training of all layers, SGD | `UnsupportedLayer` | 1471752 |
| MobileNetV1 0.25 | int8 | trainable | training of all layers, Adam | `UnsupportedLayer` | 3158552 |

(`UnsupportedLayer`: the weights of a `Conv2d` layer with weight scales are not trained,
see `quantisation.md`, section 4. Freeze them or choose a mode that leaves them out.)

What the rows say:

- **int8 against fp32.** The int8 MobileNet runs inference in 73728 bytes, the fp32 one in
  294912 bytes: the activation buffers are four times as large, and they are larger than
  the default arena. Its flash is 3.6 times as large.
- **Frozen against trainable placement.** The arena does not depend on where a block lies.
  Training needs the trainable image in SRAM: 520 bytes when the head alone is trainable,
  219064 bytes (int8) or 843400 bytes (fp32) when every block is. Training the head of the
  int8 MobileNet therefore takes 78608 bytes of RAM with frozen convolutions and 297152
  bytes without, for the same result.
- **Head training against training everything.** `LastLayerTraining` keeps memory for the
  backward pass of the head only: 4360 bytes on top of inference for the int8 MobileNet
  (SGD). `FullTraining` of the fp32 MobileNet needs 2472072 bytes of arena, almost four
  times the RAM of the board.
- **Recurrent classifiers.** With the recurrent layer frozen, inference and head training
  need 10 to 18 KiB. Training
  through time costs the parameter gradients (78360 or 59160 bytes), the optimizer state
  and a cache that grows with the window: `K * 6 * H * 4` bytes for an LSTM, `K * 5 * H * 4`
  for a GRU. With SGD, a window of 16 steps fits the default arena for both; the whole
  sequence of 128 steps fits it for the GRU (247832 bytes) and needs a larger arena for the
  LSTM (300312 bytes). With Adam and the whole sequence both need a larger arena.
- **The MNIST example** trains in 47120 bytes of arena and 31400 bytes of SRAM copy,
  which is what the default firmware application does.

## 5. Numbers for another model

- `MemoryPlanner::estimate(info, config, report)` needs no arena and no weights: it is the
  function behind every number above. `report.to_json()` prints all fields.
- `edgeist-desktop --model <file> --trainable <file> --validate-only` prints the report on
  the host.
- `examples/train_compare/export_case.py --planner <edgeist-train-compare>` records the
  plan of a case in its manifest, and the firmware configuration refuses an arena that is
  too small for it.
- The firmware prints the plan and the arena peak on the console (`stm32h563zi.md`).
- For a cluster node, pass its `PartitionConfig` to `MemoryPlanner::estimate` and add
  `Node::arena_bytes`.

## 6. What these numbers are not

- They are sizes, not times: nothing here was measured on the board.
- The planner's report does not contain the index scratch of `MaxPool2d` in a runtime that
  is initialised for inference only (`graph_execution.md`, section 5), the buffers of the
  application (samples, targets, outputs) and the per-layer tables that `ModelInfo` and
  `ModelRuntime` allocate on the heap at `init`.
- The firmware's own flash and RAM use in section 1 is that of one build (the default
  application, release, 2026-11-24); other applications and settings differ.
