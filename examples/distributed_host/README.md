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
  node 1, 2, …. A node needs at least one layer.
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

## Exit status

| Status | Meaning |
|---:|---|
| 0 | run completed (and `--verify` found no difference) |
| 1 | error: file, connection, handshake, or a failed request |
| 2 | bad command line |
| 4 | `--verify`: distributed and single-process results differ |
