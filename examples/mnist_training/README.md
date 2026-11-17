# Minimal Edgeist MNIST training example

The smallest complete training program built on `edgeist::runtime`: about 100
lines that load a model, feed it packed MNIST records one by one and write the
updated weights. It is part of the normal build (`examples/mnist_training` is
added by the top-level `CMakeLists.txt`); nothing has to be copied.

For real training runs with epochs, batches, test-set accuracy, loss selection
and checkpoints use [`edgeist-desktop`](../desktop) instead (see
[Full MNIST run](#full-mnist-run) below).

## Files in this folder

| File | Content |
| --- | --- |
| `main_example.cpp` | the example |
| `model.hex` | NMCF fixed image: `Linear(784 -> 10)` followed by `Softmax` (109 bytes) |
| `model_trainable.hex` | trainable image: 7850 float32 values, all zero (31 400 bytes) |
| `mnist_train_all_random.bin` | 5-record smoke-test fixture in the packer's record format, **not** the MNIST dataset |

A record is 784 little-endian float32 pixel values followed by one uint8
label, 3137 bytes in total. The fixture therefore has 15 685 bytes.

## Build and run

From the repository root:

```bash
cmake --preset host-debug
cmake --build --preset host-debug --target edgeist-mnist-training
```

The build copies the three input files next to the executable, and the program
opens them from the current directory:

```bash
cd build/host-debug/examples/mnist_training
./edgeist-mnist-training 1     # one update on the first record
./edgeist-mnist-training 5     # one update per record, five records
```

The only argument is the number of records to consume. Expected output:

```text
loss: 2.30259
loss: 2.30659
```

(the last digits can differ slightly between compilers). Each run writes
`model_trainable_after.hex`; it differs from `model_trainable.hex`:

```bash
cmp -s model_trainable.hex model_trainable_after.hex || echo "training updated the parameter file"
```

The same run is registered as a CTest:

```bash
ctest --test-dir build/host-debug -R edgeist_mnist_training_smoke --output-on-failure
```

## What the program does

```text
load model.hex and model_trainable.hex
open mnist_train_all_random.bin
for each requested record:
    read 3137 bytes, build a one-hot target from the label
    begin_micro_batch()
    train_sample(...)
    apply_updates(1)
write model_trainable_after.hex
print the last loss
```

It uses `RuntimeMode::FullTraining`, SGD and the default loss
(cross-entropy on the Softmax output).

## Errors

| Message | Cause |
| --- | --- |
| `model.hex`, `model_trainable.hex` or `mnist_train_all_random.bin` | the file is not in the current directory; run from `build/<preset>/examples/mnist_training` |
| `bad mnist_train_all_random.bin` | more records requested than the file holds (the fixture has five), or the file is truncated |
| `training was disabled at compile time` | built with the `inference-only` preset; use `host-debug` or `host-release` |

## Full MNIST run

`edgeist-desktop` trains and evaluates on complete packed datasets. Create the
two files with the packer (`nmcm/packer`, needs torch/torchvision) or, from raw
IDX files, with the dependency-free helper:

```bash
python3 tools/pack_mnist_idx.py --raw-dir /path/to/MNIST/raw --out-dir /path/to/packed
```

Then:

```bash
cmake --preset host-release
cmake --build --preset host-release --target edgeist-desktop
./build/host-release/examples/desktop/edgeist-desktop \
    --model examples/mnist_training/model.hex \
    --trainable examples/mnist_training/model_trainable.hex \
    --train-images /path/to/packed/mnist_train_all_random.bin \
    --test-images /path/to/packed/mnist_test_all_random.bin \
    --epochs 1 --batch-size 64 --learning-rate 0.001 --optimizer sgd
```

With these settings the bundled model goes from 9.8 % to 78.87 % test accuracy
in one epoch. To run this as a test, point `EDGEIST_MNIST_DIR` at the packed
files when configuring and select the `mnist_full` label:

```bash
EDGEIST_MNIST_DIR=/path/to/packed cmake --preset host-release
ctest --preset host-release -L mnist_full
```
