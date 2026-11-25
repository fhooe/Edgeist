# Documentation

The pages describe version 2.1.0. Start with [`architecture.md`](architecture.md); the
guided tour through a complete workflow (create a model, export it, train it on the PC and
on the device, compare) is [`examples/train_compare/README.md`](../examples/train_compare/README.md).

## Overview

| Page | Content |
| --- | --- |
| [`architecture.md`](architecture.md) | the parts of the repository and how they fit together: libraries, the way from a model file to a result, where memory comes from, conventions of the code |
| [`testing.md`](testing.md) | presets, the golden model, what each test program covers, comparison with version 2.0.0, end-to-end tests, how to add a test, what the tests do not show |
| [`../CHANGELOG.md`](../CHANGELOG.md) | what changed since version 2.0.0, behaviour changes, compatibility |
| [`roadmap.md`](roadmap.md) | open work (2026-11-24): single points, and from a second review the structure of the code, libraries of functions, method, visualisation and showcases; how boards could be added more easily; how this tree, the other branches of the repository and the earlier PSOC Edge work come together |
| [`de/edgeist_masterarbeit.pdf`](de/edgeist_masterarbeit.pdf) | in German: the findings of the second review worked out as the task of a master's thesis: research questions, eleven work packages with criteria and effort, three ways to cut a thesis out of them, measures, a schedule |

## Models

| Page | Content |
| --- | --- |
| [`file_format.md`](file_format.md) | the NMCF model format, byte by byte: layouts 2 and 3, every layer header, predecessor tables, parameter blocks, partition images (the images of one node of a cluster), what is valid and what is executed |
| [`exporter.md`](exporter.md) | `nmcm`: from a PyTorch model to the two images; front ends, passes, quantisation, options, tests, what was not executed |

## Runtime

| Page | Content |
| --- | --- |
| [`activations.md`](activations.md) | the activation functions, their derivatives and conventions, standalone layers and fused activations |
| [`convolution.md`](convolution.md) | grouped, depthwise and pointwise convolution, which loop runs, bit identity, the shared matrix kernels, host measurements |
| [`graph_execution.md`](graph_execution.md) | skip connections and `Add`: supported graphs, hold slots, gradients at forks, memory, partition cuts |
| [`recurrent_layers.md`](recurrent_layers.md) | LSTM and GRU: equations, state modes, head training, truncated BPTT, gradient clipping, memory |
| [`quantisation.md`](quantisation.md) | int8 with scales from the model, `inference_u8` and `train_sample_u8`, training a quantised model, frozen parameter blocks |
| [`hardware_acceleration.md`](hardware_acceleration.md) | an accelerator for the `Linear` and `Conv2d` layers of an inference: the interface and its three policies, NNLite on the PSOC Edge E84 (what runs in the NPU, how far its results are from the software's, what the bring-up found), the measurement on the kit |
| [`on_device_training.md`](on_device_training.md) | training modes, what can be trained, memory of partial training, loss functions, optimizers, micro batches, storage |
| [`memory_budget.md`](memory_budget.md) | flash and RAM of the reference models (MobileNetV1 0.25, LSTM, GRU, MNIST MLP) on the NUCLEO-H563ZI, pinned by a test |
| [`checkpointing.md`](checkpointing.md) | A/B flash slots for retrained weights: layout, commit sequence, recovery, wear, drivers |

## Several devices and the board

| Page | Content |
| --- | --- |
| [`distributed_protocol.md`](distributed_protocol.md) | one model split across devices: roles, frames, messages, sessions, checkpoint commit, errors, protocol versions |
| [`transports.md`](transports.md) | the transports `host_loopback`, `posix_tcp`, `lwip_tcp`, `w5500` and the manual hardware test |
| [`networking.md`](networking.md) | the abstract network layer of the firmware: interfaces (Ethernet, WLAN), services, which transport a board runs, what a cluster of Ethernet and WLAN nodes needs |
| [`../boards/README.md`](../boards/README.md) | board firmware: structure, interfaces between boards and Edgeist, adding a board; the five Ethernet boards and the WLAN boards: ESP32 ([`../boards/esp32-thing-plus/README.md`](../boards/esp32-thing-plus/README.md), [`../boards/wemos-lolin32/README.md`](../boards/wemos-lolin32/README.md), [`../boards/d1-mini-esp32/README.md`](../boards/d1-mini-esp32/README.md)), ESP32-C6 ([`../boards/codecell-c6/README.md`](../boards/codecell-c6/README.md)), ESP8266 with an OLED that shows the recognised class ([`../boards/heltec-wifi-kit-8/README.md`](../boards/heltec-wifi-kit-8/README.md)); the Linux board Raspberry Pi Zero W with its camera ([`../boards/raspberry-pi-zero-w/README.md`](../boards/raspberry-pi-zero-w/README.md), [`../examples/camera/README.md`](../examples/camera/README.md)) |
| [`stm32h563zi.md`](stm32h563zi.md) | the NUCLEO-H563ZI firmware: build, flash, console, memory layout, configuration, cluster of boards, verification status |

## Examples

| Page | Content |
| --- | --- |
| [`examples/train_compare/README.md`](../examples/train_compare/README.md) | MobileNet, LSTM or GRU: export, train on the PC and on the device, compare; also as firmware application |
| [`examples/mnist_training/README.md`](../examples/mnist_training/README.md) | MNIST with `edgeist-desktop`: packing the data, training, evaluation, checkpoints |
| [`examples/mnist_tiny/README.md`](../examples/mnist_tiny/README.md) | a small MNIST model (2 KB of parameters) for boards with little RAM, and a variant to split over a cluster |
| [`examples/distributed_host/README.md`](../examples/distributed_host/README.md) | one model in several processes over TCP |
| [`examples/showcase/README.md`](../examples/showcase/README.md) | train on the PC, split the network, retrain only the head on a board; with a dashboard |
| [`examples/sensors/README.md`](../examples/sensors/README.md) | the sensor application: windows of live sensor values (the samples or their statistics), classes taught over the network one after the other |
| [`examples/gestures/README.md`](../examples/gestures/README.md) | showcase: a board learns three movements, the displays of two other boards show what it recognises; what the teaching needs, with numbers |
| [`examples/camera/README.md`](../examples/camera/README.md) | the camera application: torchvision's MobileNets without PyTorch, classes learnt from the camera |

## History

| Page | Content |
| --- | --- |
| [`restore_plan.md`](restore_plan.md) | how the features that the refactoring to version 2 had dropped were brought back, and the decisions taken on the way |
| [`next_version_plan.md`](next_version_plan.md) | the plan for MobileNet, LSTM and GRU support and, in section 8, what was built and what is not verified |

## Where a topic is described

| Question | Page |
| --- | --- |
| Which layers and data types are supported? | [`../README.md`](../README.md), [`file_format.md`](file_format.md) section 4 |
| Will my model fit the board? | [`memory_budget.md`](memory_budget.md); `MemoryPlanner::estimate` or `edgeist-desktop --validate-only` for another model |
| Which training mode needs how much memory? | [`on_device_training.md`](on_device_training.md), "Memory of partial training"; [`recurrent_layers.md`](recurrent_layers.md) section 6; [`graph_execution.md`](graph_execution.md) section 5 |
| How are int8 values interpreted? | [`quantisation.md`](quantisation.md) section 1 |
| Can the NPU of a chip compute the layers, and what does that change? | [`hardware_acceleration.md`](hardware_acceleration.md) |
| What survives a reset, and what does not? | [`checkpointing.md`](checkpointing.md); [`on_device_training.md`](on_device_training.md), "Optimizers" (the optimizer state does not) |
| Where may a model be split across devices? | [`graph_execution.md`](graph_execution.md) section 6; [`distributed_protocol.md`](distributed_protocol.md) |
| How can a distributed model be larger than any one device? | [`file_format.md`](file_format.md) section 3.3 (partition images); [`distributed_protocol.md`](distributed_protocol.md), "Partition images"; [`../examples/train_compare/README.md`](../examples/train_compare/README.md) section 14.4 |
| What has been run on hardware? | thirteen boards since 2026-11-19 ([`../boards/README.md`](../boards/README.md) and the READMEs of the boards); [`../README.md`](../README.md), "Verification status"; [`stm32h563zi.md`](stm32h563zi.md) |
| What is still open? | [`roadmap.md`](roadmap.md) |
| How could the structure be more generic, and a board be added with less work? | [`roadmap.md`](roadmap.md), sections 2.7 and 3; in German with work packages: [`de/edgeist_masterarbeit.pdf`](de/edgeist_masterarbeit.pdf) |
| What could be shown with the lab's boards, sensors and displays, and how could runs be made visible? | [`roadmap.md`](roadmap.md), sections 2.10 and 2.11 |

## German documents

[`de/`](de/README.md) holds the documents in German: a handbook for first-time users, a quick
start, a two-page cheat sheet and a guide to the board firmware and to porting it (LaTeX
sources and PDF files, kept up to date with the English pages), the open work as the task of
a master's thesis (the counterpart of [`roadmap.md`](roadmap.md)), and three snapshots of
2026-11-18 as PDF files (the published state before this version, `c31c625`; version 2.1.0;
a guide that follows `examples/train_compare`). The English pages are the reference.
