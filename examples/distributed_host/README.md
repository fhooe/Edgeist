# Distributed host example

Runs one Edgeist model across several processes. Each process is one node of
the cluster and executes a contiguous range of layers; the processes talk over
TCP with the protocol described in [`doc/distributed_protocol.md`](../../doc/distributed_protocol.md).
It is the host counterpart of several boards on one network and uses the same
`Coordinator`/`Worker` code the firmware uses.

Built on Linux and macOS (the `posix_tcp` transport needs BSD sockets).

## Quick start

```sh
cmake --preset host-release
cmake --build --preset host-release
examples/distributed_host/run_local.sh build/host-release        # 3 nodes, training
examples/distributed_host/run_local.sh build/host-release 4      # 2 to 4 nodes
examples/distributed_host/run_local.sh build/host-release 2 inference
```

`run_local.sh` generates a 4-layer model (`Linear(784,32) ReLU Linear(32,10)
Softmax`), writes a peer file for `127.0.0.1`, starts nodes `1..N-1` in the
background and node 0 in the foreground, trains on the 5-record MNIST fixture
and commits a checkpoint on all nodes. Node 0 then repeats the whole run on a
single runtime and compares:

```
[node 0] coordinator of 3 nodes, layers [0, 1) of 4, training session, planned peak SRAM 116160 bytes
Session started with 2 worker(s), checkpoint generation 0
Accuracy before training: 0%, loss 2.33256
Epoch 1/20: mean training loss 2.33256
...
Epoch 20/20: mean training loss 1.98176
Accuracy after training: 80%, loss 1.96746
Committed checkpoint generation 1 on all nodes
Single-process check: inference outputs identical (100 values), training losses identical (100 samples), parameters identical (101800 bytes)
[node 1] worker of 3 nodes, layers [1, 2) of 4, training session, planned peak SRAM 640 bytes
[node 2] worker of 3 nodes, layers [2, 4) of 4, training session, planned peak SRAM 2000 bytes
```

"identical" means bit-identical: the comparison is a `memcmp`. The script's
exit status is non-zero if anything differs or a node fails. The same run is
the CTest `edgeist_distributed_host_demo`.

The fixture has five records, so the accuracy only shows that training works.
`EDGEIST_DEMO_MODEL` and `EDGEIST_DEMO_TRAINABLE` run the demo with another model with 784
inputs instead of the generated one; the CTest `edgeist_distributed_host_residual_demo`
does that with a model that has a skip connection (`tests/make_residual_model.py`).
Pass real data with `EDGEIST_DEMO_DATA=/path/to/mnist_train_all_random.bin`
(see [`examples/mnist_training/README.md`](../mnist_training/README.md) for how
to pack MNIST).

## Running the nodes by hand

Every node gets the same peer file, model and options; only `--node` differs.

```
# peers.txt:  <node index> <ipv4>:<port>
0 192.168.1.10:47000
1 192.168.1.11:47000
2 192.168.1.12:47000
```

```sh
# on 192.168.1.11 and 192.168.1.12 (start order does not matter)
edgeist-distributed-host --node 1 --peers peers.txt --model mlp.hex --trainable mlp_trainable.hex
edgeist-distributed-host --node 2 --peers peers.txt --model mlp.hex --trainable mlp_trainable.hex

# on 192.168.1.10: node 0 is the coordinator and owns the data
edgeist-distributed-host --node 0 --peers peers.txt --model mlp.hex --trainable mlp_trainable.hex \
    --train-images mnist_train_all_random.bin --test-images mnist_test_all_random.bin \
    --epochs 1 --batch-size 64 --verify
```

* The node with the lower index listens, the node with the higher index
  connects and retries until `--connect-timeout-ms` expires.
* Layers are divided evenly unless `--split a,b,...` gives the first layer of
  node 1, 2, …. A node needs at least one layer. A model with skip connections
  can only be cut where no skip crosses the boundary
  ([`doc/graph_execution.md`](../../doc/graph_execution.md), section 6): the
  default split moves each boundary to the closest such position
  (`examples/common/include/default_partitions.hpp`); an explicit `--split` is
  used as given, and the runtime says why if it cannot be
  (`partition ends inside a skip connection: ...`).
* `--optimizer`, `--learning-rate`, `--loss`, `--inference-only` and `--split`
  must be the same on all nodes. The session handshake compares the model, the
  training configuration and the partition table; a node that differs refuses
  and prints why, for example
  `last refused request: InvalidArgument: training configuration differs from the coordinator's`.
* `--checkpoint-dir <dir>` keeps the node's A/B checkpoint slots in
  `<dir>/node<k>_flash.bin` (a simulated flash device). After training the
  coordinator runs the two-phase commit; the next start loads the committed
  weights. Without it the coordinator only collects the trained weights.
* `edgeist-distributed-host --help` lists all options.

`edgeist-make-mlp-model --layers 784,64,32,10 --seed 7 --model m.hex --trainable t.hex`
writes other fully connected models (`Linear`/`ReLU` pairs with a final
`Softmax`, Glorot-uniform weights, zero biases).

## All nodes that are there now: PC and boards

`boards/common/tools/distribute_model.py` does all of this, and the builds of the boards, for every
node that is there: this PC as node 0, the coordinator with the data; the ESP boards that announce
themselves (UDP 7007) and hang on a USB port of this PC (found by the MAC of the announcement); the
Raspberry Pi over SSH, which needs no running firmware. It

1. makes an MLP 784-32-...-10 with a layer for every node (or takes `--model`/`--trainable`),
2. runs the whole cluster once on this PC (a process per node on 127.0.0.1): the split must work,
   and every node's arena is measured; a board whose arena and weights do not fit its RAM is left
   out and the plan made again,
3. builds one firmware per board, the default application with the same peer list, split and
   learning rate for all, its index and its arena; flashes the ESP boards; copies the program to
   `~/edgeist-cluster` on the Pi and runs it there (the default firmware in `~/edgeist` stays),
4. starts the coordinator with `--verify`, which trains, commits a checkpoint on every node and
   repeats the run in one process,
5. flashes the default firmware back onto the ESP boards and removes `~/edgeist-cluster` (`--keep`:
   not).

```sh
python3 boards/common/tools/distribute_model.py --dry-run     # nodes, split and arenas; nothing is flashed
python3 boards/common/tools/distribute_model.py               # 10 epochs on the 5 samples of examples/mnist_training
python3 boards/common/tools/distribute_model.py --pc-nodes 1 --epochs 20 --train-images mnist_train_all_random.bin
python3 boards/common/tools/distribute_model.py --skip RPI-ZERO-W --keep
```

On 2026-11-21 with this PC, the D1 Mini ESP32 and the Raspberry Pi Zero W, all in the router's
network (3.5 minutes with the builds):

```
11:37:36 3 nodes, 4 layers:
11:37:36   node 0  PC                 192.168.178.38:47000   layers [0, 1)  arena 149504 bytes  (this PC)
11:37:36   node 1  D1-MINI-ESP32      192.168.178.112:47000  layers [1, 2)  arena 5120 bytes  (announcement, /dev/ttyUSB0)
11:37:36   node 2  RPI-ZERO-W         192.168.178.30:47000   layers [2, 4)  arena 7168 bytes  (ssh)
...
Accuracy before training: 0%, loss 2.33256
Accuracy after training: 80%, loss 2.12447
Distributed run: 50 training samples, 102 frames sent, 11.872 s
Committed checkpoint generation 1 on all nodes
Single-process check: inference outputs identical (100 values), training losses identical (50 samples), parameters identical (101800 bytes)
11:40:22 node 1 D1-MINI-ESP32: Cluster: connected | Worker: session ended, 543 frames received, 543 sent, 0 requests refused, arena peak 1220 bytes
11:40:22 node 2 RPI-ZERO-W: Cluster: connected | Worker: session ended, 483 frames received, 483 sent, 0 requests refused, arena peak 2492 bytes
```

Three processors (x86-64, the Xtensa of the ESP32 and the ARM1176 of the Pi) computed the same bits
as one process on the PC. What the script cannot program, it leaves out and says so: the Ethernet
boards (`examples/train_compare/cluster_test.py` flashes those), an ESP board that is not on USB, a
board whose part does not fit. The PC must take TCP connections on port 47000 (the boards connect to
the coordinator); all nodes use SGD, cross entropy and `--learning-rate` (the boards have it built
in). The files of a run, the logs of every node and the board builds (incremental next time) are in
`build/distribute`.

## Exit status

| Status | Meaning |
|---:|---|
| 0 | run completed (and `--verify` found no difference) |
| 1 | error: file, connection, handshake, or a failed request |
| 2 | bad command line |
| 4 | `--verify`: distributed and single-process results differ |
