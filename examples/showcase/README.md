# Showcase: train on the PC, retrain the head on a board, watch it in a dashboard

A demonstration of Edgeist's partial retraining, end to end:

1. **The PC trains a network** (PyTorch, every layer) on handwritten digits, but only on the
   digits 0 to 5. It recognizes those and nothing else.
2. **The network is split.** Its backbone (three convolutions) is frozen and stored in the
   model image (flash); only its head (two `Linear` layers) is trainable and lives in the
   trainable image (RAM).
3. **A cluster retrains only the head**, with 20 examples of each of the ten digits: this PC
   is the coordinator with the data and computes the frozen backbone (inference only), a board
   with enough RAM, the most suitable controller, retrains the head. All nodes run
   `FrozenLayerTraining` from the head on, so no gradient goes back to the frozen layers.
   Afterwards the cluster recognizes the digits 6 to 9 as well.
4. **A dashboard** in the browser shows the nodes in the network (Ethernet and WLAN), the model,
   which node infers and which one retrains, and the training as it happens.

```bash
.venv/bin/python examples/showcase/prepare.py --digits <path>/digits.csv.gz   # 1 and 2: about 10 s
python3 boards/common/tools/edgeist_dashboard.py                              # 4: open http://127.0.0.1:8090
python3 examples/showcase/run.py                                              # 3: about 1 minute with the flashing
```

## Result on the boards (2026-11-23)

This PC (coordinator, layers 0 to 6: the frozen backbone) and the NUCLEO-N657X0-Q (layers 7 to
10: the head, retrained), over Ethernet; 20 epochs of SGD over the 200 examples, learning rate
0.002, micro-batches of 5:

| Test set (400 images) | PC model | After retraining the head on the board |
| --- | ---: | ---: |
| All digits | 58.5 % | **90.5 %** |
| Digits 0-5 (the PC learned them) | 97.9 % | 93.7 % |
| Digits 6-9 (only the cluster saw them) | 0.0 % | **85.7 %** |

4,000 training samples in 6.2 s (1.5 ms each, the PC's backbone included); the coordinator's
single-process check found the same bits: inference outputs, training losses and the 33,512
bytes of the retrained head identical. With the NUCLEO-H563ZI (11.5 s) or the FRDM-MCXN947
(17.0 s) as head: the same numbers and the same bits (*Bit for bit* below). The export is exact
as well: Edgeist on the PC gets the accuracy of PyTorch (58.5 %,
234 of 400).

**More boards in the chain** (`--all-boards`, the same day): five nodes, this PC `conv1`, the
NUCLEO-H563ZI `relu1, conv2`, the NUCLEO-F767ZI `relu2, conv3`, the FRDM-MCXN947 `relu3,
flatten` (all inference), the NUCLEO-N657X0-Q the head (retraining). The same accuracies as
above, bit-identical to one process; 4,000 training samples in 58.4 s and 11,204 frames, since
every sample now crosses four links. (The MCBSTM32F200 showed the status on its display, as its
firmware did until 2026-11-25.)

Earlier attempts lost a frame between two boards (`inference failed: Timeout: a remote node
reported an error`; the worker in front reported *1 requests refused*, the next board had
received nothing after the session start). The cause was the network, not the transport: the
DHCP server of the lab network had given fixed addresses of the lab file to other devices (on
.37, .39 and .40 other MAC addresses answered, one of them a weather station that answers only
now and then), so frames to those boards went elsewhere. With addresses nobody else answers on
(.240 to .244) the chain runs, and `run.py` now checks the addresses before it builds.

### Bit for bit

The single-process check compares the cluster with one process on this PC. Softmax, the losses,
Sigmoid and Tanh need `exp`, `log` and `tanh`. Until 2026-11-23 the runtime took them from the C
library, and a node computing one of them gave the PC's bits only where its C library rounded
like glibc. newlib on the Cortex-M33 (NUCLEO-H563ZI, FRDM-MCXN947) and the Cortex-M3
(MCBSTM32F200) links a single-precision `expf` that rounds differently from glibc's in about one
case in ten; with the FRDM-MCXN947 as head the check found 378 of 4,000 outputs before training
different (by at most 1.2e-7), then the training losses and the retrained head in their last
bits, at the same accuracies. The Cortex-M7 and Cortex-M55 (NUCLEO-F767ZI, NUCLEO-N657X0-Q)
link the double-precision `expf` that glibc has too and matched.

The runtime now computes these functions itself (`runtime/include/edgeist/runtime/math.hpp`,
`doc/testing.md` section 7), with the same bits on every platform. The same day, on the boards:

| Head board | Core | Before | With the runtime's functions |
| --- | --- | --- | --- |
| FRDM-MCXN947 | Cortex-M33 | 378 of 4,000 outputs, the losses and the head different | identical (17.0 s); also as the head of a chain of four nodes, this PC, H563 and F767 in front (63.1 s) |
| NUCLEO-H563ZI | Cortex-M33 | (not checked; the same library as the MCXN947) | identical (11.5 s) |
| NUCLEO-N657X0-Q | Cortex-M55 | identical, also as the head of the five-node chain | identical (6.2 s); also as the head of the five-node chain (58.3 s) |

The accuracies are the same as before (58.5 % to 90.5 %). `run.py` makes the board with the
most RAM the head, the N657; `--head` picks another.

## The steps

### `prepare.py`: the network, trained on the PC, exported

- Data: scikit-learn's digits (the UCI "Optical Recognition of Handwritten Digits", 1,797 images
  of 8 x 8 pixels), scaled to 28 x 28 in [0, 1]: the record format of
  `examples/mnist_training`, so every Edgeist program that reads MNIST reads them.
  `--digits` names `digits.csv.gz` (it comes with scikit-learn:
  `sklearn/datasets/data/digits.csv.gz`; one is in the ModusToolbox Machine Learning pack, for
  example), else the script looks for an installed scikit-learn.
- 400 images are kept for the test; of the rest, the PC trains on the digits below `--known`
  (default 6: 844 images) and the cluster gets `--per-class` examples of every digit (default
  20: 200 images).
- The network: `conv1 Conv2d(1->8, 3x3, stride 2) ReLU conv2 Conv2d(8->16) ReLU conv3
  Conv2d(16->32) ReLU flatten (512)` frozen, `fc1 Linear(512->16) ReLU fc2 Linear(16->10)
  softmax` trainable: 14,266 parameters, of them 8,378 in the head. The head is small on
  purpose: the default application keeps the whole trainable image in each of its two
  checkpoint slots, 64 KiB on the NUCLEO-H563ZI, FRDM-MCXN947 and NUCLEO-N657X0-Q.
- The export: `nmcm_common`'s graph with `trainable=False` for the backbone and
  `frozen_placement="model"`: 24,240 bytes of model image, 33,512 bytes of trainable image. The
  script checks it with the Edgeist runtime on the PC (`edgeist-distributed-host`, one node).
- Files in `build/showcase`: `model.hex`, `model_trainable.hex`, `pc_train.bin`,
  `device_train.bin`, `test.bin`, `showcase.json` (the layers, the frozen prefix, the
  accuracies).

### `run.py`: the cluster

| Step | What happens |
| --- | --- |
| nodes | this PC is node 0; the head board is the board of the lab file (default `examples/train_compare/lab_5boards.json`) on USB with the most RAM for a node, or `--head <name>`; boards with a display (MCB, Heltec: the two smallest) are left out (`--with-displays`: they compute too; since 2026-11-25 a display shows the class a model reports and no status lines; built with `-DEDGEIST_BOARD_DISPLAY=status` it logs them as before); a board whose checkpoint slots cannot hold the head is left out |
| addresses | stops when another device answers on a board's fixed address (`boards/common/tools/net_addresses.py`: ping and the kernel's ARP, at most 15 s; it names addresses nobody answers on); `--no-address-check` skips it |
| division | the backbone `[0, 7)` on this PC (and with `--all-boards` evenly on further boards), the head `[7, 11)` on the head board |
| dry run | the whole cluster once on this PC, one process per node: the division works, and every node's RAM is measured: the runtime's planned peak and the node's frame buffers (`Node::arena_bytes`), plus 25 % and 4 KiB, is the arena of its board |
| boards | the default application with the model, the peer list, the division, `EDGEIST_BOARD_FROZEN_PREFIX=7` and the learning rate; built in `build/showcase/run/builds/<board>`, flashed with the methods of `cluster_test.py`; an old node that flashing does not replace at once (in RAM on the N657) is stopped first |
| start | waits until every board announces itself with its new node, then starts the coordinator: `edgeist-distributed-host --frozen-prefix 7 --train-images device_train.bin --test-images test.bin --epochs 20 --verify` |
| afterwards | every board gets its default firmware back (`--keep`: not); the N657's node is stopped (it ran in RAM) |

Every phase goes into `build/showcase/run/state.json` (the dashboard reads it) and as a status
line into the network (UDP 7010; the dashboards list it). Options: `--epochs`, `--learning-rate` (SGD on the mean gradient
of every micro-batch of 5, as PyTorch's `SGD` with the default `mean` reduction of its loss),
`--batch-size`, `--no-verify`, `--dry-run`, `--build-only`, `--lab`, `--boards`, `--skip`,
`--all-boards`, `--head`, `--no-address-check`, `--trace-transport` (the boards print on their
console what their cluster transport does: connections made and accepted with their ports, links
up, errors and drops, the first 30 frames; `EDGEIST_BOARD_TRANSPORT_TRACE`).

The boards connect to this PC (TCP port 47000): it must be in their network. With two
interfaces (here Ethernet 10.42.1.x for the boards and WLAN for the phone hotspot) the script
takes the address on the way to the boards.

## The dashboard

`boards/common/tools/edgeist_dashboard.py` serves one page on `http://127.0.0.1:8090` (`--bind
0.0.0.0` for other computers, a projector; `--port`). It needs only Python's standard library
(and numpy for the model file) and the page loads nothing from the internet.

| Part | Shows | From |
| --- | --- | --- |
| Nodes | this PC and its interfaces; every board that announces itself, grouped by Ethernet and WLAN, with address, DHCP or static, uptime, signal strength (WLAN), online or last seen; the boards of the lab files on USB (by probe serial or serial port), also when they are not in the network; each node's role and layers in the run | UDP 7007, `/sys/bus/usb`, `/dev/serial/by-id`, the lab files, the run state |
| Model | the layers (kind, parameters frozen and trainable), under each node's span: which layers it infers, which it retrains | the model file of the run (or `--model` and `--trainable`), read with `nmcm_common` |
| Training | phase, accuracy before and after (all digits, the PC's digits, the new digits), accuracy per digit, loss per epoch, timing, the single-process check | `build/showcase/run/state.json` (`--state`) |
| Log | the status lines in the network, or the coordinator's output | UDP 7010, the run state |

It updates every second and runs next to everything else: UDP 7007 and 7010 are opened with
`SO_REUSEPORT`, so `net_discover.py` and the boards keep hearing them.
