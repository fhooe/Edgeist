# Sensors as a data source: the sensor application

`EDGEIST_BOARD_APP=sensors` turns the sensors of a board into the data of Edgeist: the board
samples them, runs a model on windows of the samples and learns on the board, with classes that you
give it over the network while the sensors see what the class means. Boards with sensors: the PSOC
Edge E84 AI Kit ([`boards/psoc-edge-e84-ai/README.md`](../../boards/psoc-edge-e84-ai/README.md):
16 channels of motion, magnetic field, pressure, humidity, microphones and radar; its model is
[`psoc_edge_e84_ai/`](psoc_edge_e84_ai), `Linear(400, 16)`, ReLU, `Linear(16, 3)`, made like the one
below with `--layers 400,16,3`), the
Microbots CodeCell C6 ([`boards/codecell-c6/README.md`](../../boards/codecell-c6/README.md):
accelerometer and gyroscope of a BNO085, light and proximity of a VCNL4040) and the NXP
FRDM-MCXN947 ([`boards/frdm-mcxn947/README.md`](../../boards/frdm-mcxn947/README.md): temperature
of its P3T1755DP and its touch pad, 2 channels, so the model below takes windows of 100 samples,
4 s, and predicts every 2 s).

```bash
EDGEIST_ESP_BUILD_DIR=$PWD/build/codecell-c6-sensors boards/codecell-c6/tools/idf.sh -D EDGEIST_BOARD_APP=sensors -p /dev/ttyACM0 flash
python3 boards/common/tools/sensor_teach.py 192.168.178.96 info
python3 boards/common/tools/sensor_teach.py 192.168.178.96 watch --time 10      # what it recognises
python3 boards/common/tools/sensor_teach.py 192.168.178.96 label 1 --time 15    # teach class 1 for 15 s
python3 boards/common/tools/sensor_teach.py 192.168.178.96 save                 # keep it across resets
```

## How it works

```text
 board_sensors_read() ──► 25 samples/s ──► ring of the last `steps` samples
   (edgeist_sensors.h:        │                        │ every steps/2 samples
    the board's drivers)      │ record on              ▼
                              ▼                window: steps x channels, each value divided
                     "s <ms> v0 v1 ..."        by the typical magnitude of its channel
                     to the laptop                    │
                                                      ▼
                                        model (inference) ──► class, probabilities
                                                      │          "pred ..." (watch on), a status
                                                      │          line when the class changes
                                    label <k> on ──►  ▼
                                        train_sample(window, class k), SGD step per micro batch
                                                      │
                                              save ──► checkpoint (A/B slots in flash)
```

* **Board side** (hardware, no Edgeist code): `edgeist_sensors.h` lists the channels of the sensors
  that answered (name, unit, typical magnitude) and gives the newest value of each. The CodeCell C6
  implements it in `boards/codecell-c6/board/sensors.c` with the common drivers
  `boards/common/drivers/bno085` and `vcnl4040`, the PSOC Edge E84 AI Kit in
  `boards/psoc-edge-e84-ai/board/sensors.c`, the FRDM-MCXN947 in
  `boards/frdm-mcxn947/board/sensors.c` (the temperature sensor on its I3C controller used as I2C
  bus, the touch pad on its TSI); every other board has none
  (`boards/common/firmware/sensors_none.c`).
* **Edgeist side** (`boards/common/app/app_sensors.cpp`): samples all channels at
  `EDGEIST_BOARD_SENSOR_RATE_HZ` (25), keeps the last `steps` samples, builds the window (time order,
  the channels of the oldest sample first, each value divided by its typical magnitude) and runs the
  model every `steps / 2` samples. `steps` follows from the model: inputs / channels.
* **Commands** come as UDP lines on `EDGEIST_BOARD_COMMAND_PORT` (7012) through the network layer
  (`edgeist_net_command()`, `edgeist_net_reply()`; [`doc/networking.md`](../../doc/networking.md)),
  and are answered to the sender:

| Command | Answer, effect |
| --- | --- |
| `info` | `info board=... channels=accel_x:m/s2,... rate=25 steps=25 hop=12 classes=3 generation=1 updates=0 training=1` |
| `watch on` / `watch off` | every prediction: `pred class=2 p=0.403 scores=0.343,0.254,0.403 window=17 us=3519`; while teaching also `train class=1 loss=0.765 windows=5 updates=2` |
| `label <k>` / `label off` | the following windows train the model with class k: micro batches of `EDGEIST_BOARD_BATCH_SIZE` (5) windows, SGD with `EDGEIST_BOARD_LEARNING_RATE` |
| `save` | the trained weights as a new checkpoint generation: `ok saved generation 1` |
| `forget` | the factory weights again (the checkpoints stay until the next `save`) |
| `record on` / `record off` | every sample: `s <ms> <value> <value> ...` (`sensor_teach.py record` writes a CSV) |

A change of the predicted class goes to the console and, as a status line (`Sensoren: Klasse 1
(p 0.463)`), into the network: the MCBSTM32F200 shows it on its display.

## The model

`model.hex` and `model_trainable.hex` here are a small MLP for the 8 channels of the CodeCell C6 and
windows of 25 samples (1 s at 25 Hz): `Linear(200, 16)`, ReLU, `Linear(16, 3)`, `Softmax`, with
random factory weights (13 KB), made with

```bash
build/host-release/examples/distributed_host/edgeist-make-mlp-model --layers 200,16,3 --seed 1 \
    --model examples/sensors/model.hex --trainable examples/sensors/model_trainable.hex
```

The build takes it unless `EDGEIST_BOARD_MODEL` names another one. Any model with
`channels x steps` inputs and 2 to 64 outputs fits: more classes (`--layers 200,16,5`), a longer
window (`--layers 400,16,3` for 2 s), or a model trained on the PC from recorded data and exported
with `nmcm`. The meaning of the classes is only what you teach.

## Measured on 2026-11-20 (CodeCell C6, laptop on the router's Ethernet, board on its WLAN)

* Reading all 8 channels: 1.0 ms; sampling at 25.0 Hz (101 samples in 4.00 s).
* Lying still on the desk: acceleration 9.56 m/s² in magnitude, nearly all of it on z (9.52;
  gravity, with the offset of the uncalibrated accelerometer), rotation 0 ± 0.04 rad/s, light
  25.7 lux, proximity 1 to 3 counts.
* One window through the model: 3.5 ms (software floating point).
* Teaching class 2 for 8 s (lying still): losses of the micro batches 1.500, 1.259, 1.097; the
  prediction went from class 0 (the factory weights) to class 2. `save` wrote generation 1; after a
  reset the board loaded it and predicted class 2 at once; `forget` brought back class 0.
* The status lines of a change of class arrived at the laptop.

What the classes stand for in practice (lying, tilted, shaking; dark, bright; near, far) is for you
to teach: the board in the hand, `label 0` while it lies still, `label 1` while you tilt it,
`label 2` while you shake it, then `watch`.
