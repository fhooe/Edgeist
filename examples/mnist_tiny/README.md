# A small MNIST model for boards with little RAM

The default application of the boards (`boards/common/app/app_default.cpp`) classifies the MNIST
samples of [`examples/mnist_training`](../mnist_training/README.md): 784 pixels, 10 classes. Its
model there is a single `Linear(784 -> 10)`: 31 400 bytes of parameters, which a training step
needs twice in RAM (the working copy and the gradients). The model of this directory takes the
same samples with 2 000 bytes:

```text
input 1 x 28 x 28 ──► AdaptiveAvgPool2d(7 x 7) ──► Flatten (49) ──► Linear(49 -> 10) ──► Softmax
```

The average over 4 x 4 pixels leaves 49 inputs; the classifier on them has 500 parameters, which
start at zero as in `examples/mnist_training` (first loss ln 10 = 2.3026). A training step needs an
arena of 18 112 bytes (the memory plan the board prints): the two buffers of the 784 input values
are most of it.

| File | Content |
| --- | --- |
| `make_model.py` | writes the two files with the exporter's graph and writer (`nmcm/common`) |
| `model.hex` | the model image (228 bytes, layout 3) |
| `model_trainable.hex` | the factory parameters (2 000 bytes) |

The Heltec WiFi Kit 8 ([`boards/heltec-wifi-kit-8`](../../boards/heltec-wifi-kit-8/README.md)), an
ESP8266 with 80 KiB of data RAM, takes it as its default model (`MODEL` and `TRAINABLE` of
`edgeist_espidf_firmware()`); any other board with `-D EDGEIST_BOARD_MODEL=... -D
EDGEIST_BOARD_TRAINABLE=...`.

```bash
python3 examples/mnist_tiny/make_model.py                     # these two files again
python3 examples/mnist_tiny/make_model.py --hidden 16 --seed 1 --out build/heltec_cluster
```

With `--hidden N` the model gets a hidden layer, `Linear(49 -> N)` and `ReLU`, and random
parameters as PyTorch draws them for a new `nn.Linear` (uniform in ±1/√inputs): six layers, 3 880
bytes with N = 16, to split over a cluster. The Heltec computed layers [3, 5) of it as node 1 of a
cluster with the PC, bit for bit as the PC alone (its README).

With `--conv` it is a small convolutional network instead, to measure `Conv2d` on a board: two
3 x 3 convolutions with stride 2 (1 to 8 and 8 to 16 channels, each with `ReLU`), an average over
the remaining 7 x 7 positions, `Linear(16 -> 10)` and `Softmax`; 1 418 parameters (5 672 bytes), a
forward pass of 70 560 multiply-adds. The D1 Mini ESP32 runs it in 10.8 ms on one core and 6.4 ms
on two ([`boards/d1-mini-esp32/README.md`](../../boards/d1-mini-esp32/README.md)):

```bash
python3 examples/mnist_tiny/make_model.py --conv --seed 1 --out build/d1_cnn
```
