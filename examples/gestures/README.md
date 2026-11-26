# Showcase: a board learns three movements, the displays show what it recognises

A demonstration of training on the device, in about five minutes and without a PC in the loop:

1. **A board with a motion sensor learns** to tell lying still, being tilted and being shaken
   apart: you do each movement for 15 s while a script tells the board its class. The board trains
   its own model while it samples.
2. **It recognises** the movements afterwards, and says so in the network: the class it
   recognises goes out as a result when it changes and every two seconds.
3. **Other boards show it**: the TFT of the MCBSTM32F200 and the OLED of the Heltec WiFi Kit 8
   show the class and its probability in large letters (`Kippen`, `93 %`) and nothing else, so
   the class appears on a device that did not learn it.
4. **It keeps what it learned**: `save` writes a checkpoint, and after a reset or a power cycle
   the board recognises the movements at once.

```bash
python3 examples/gestures/prepare.py c6     # builds the firmware and flashes the CodeCell C6: 4 min the first time
python3 examples/gestures/run.py            # leads through teaching, checking and saving: 2 min, then watches
```

The same showcase, and what can be rebuilt from it, is a set of profiles of the demo dashboard
([below](#the-showcase-as-profiles-of-the-demo-dashboard)): there the boards are chosen on a
web page, built and flashed from it, and taught with a click per class.

## What you need

| Role | Board | What it runs |
| --- | --- | --- |
| learns | CodeCell C6 (BNO085: acceleration and rotation; VCNL4040: light and proximity; 8 channels), or the PSOC Edge E84 AI Kit (BMI270 and its other sensors, 16 channels): `prepare.py psoc` | the sensor application ([`examples/sensors`](../sensors/README.md)) with the settings below |
| shows | MCBSTM32F200 (TFT) and/or Heltec WiFi Kit 8 (OLED) | their default firmware of 2026-11-25 or later: it shows the class the board recognises, and nothing else (a display flashed before shows a log of status lines: flash it once, `prepare.py heltec --display`) |
| leads | a PC in the same IP network | `run.py`; optional: a dashboard (`boards/common/tools/edgeist_dashboard.py`, or the demo dashboard), which shows what the displays show and lists the status lines of the steps |

All of them must be in one IP network, since the results for the displays are UDP broadcasts (port 7010): in
the lab the Ethernet boards on the switch and the WLAN boards in the WLAN of the bridge
(`boards/esp32-poe-iso`). A WLAN board joins the WLAN its firmware was built for
(`boards/common/wlan_credentials.cmake`): one that was flashed before the WLAN changed needs
its firmware built and flashed again, `prepare.py heltec --display` for the Heltec.
`boards/common/tools/net_discover.py` lists who is there. Without a display board the showcase
still runs: the script prints what the board recognises.

## The five minutes

| Step | You | The audience sees |
| --- | --- | --- |
| 1 | Start `run.py`. The board lies on the table. | The script names the board, its sensors and the classes; the displays show what the untrained model takes the rest for (any class, with a low probability). |
| 2 | *Ruhe*: leave the board alone for 15 s. | On the PC `Anlernen: Ruhe` and the loss of the micro batches falling; the displays turn to `Ruhe` and its probability rises. |
| 3 | *Kippen*: at NOW take the board and hold it on its edge, rocking slowly, until *stop*. | The displays turn to `Kippen` while the board learns it. |
| 4 | *Schütteln*: at NOW shake it, until *stop*. | The displays turn to `Schütteln`. Three classes, 45 s of data, trained on the board. |
| 5 | The check: the script calls each movement again for 8 s. | `Kippen` and `97 %` and so on, on both displays, as the board changes its mind; on the PC `14 of 14 windows` per class. |
| 6 | Nothing: the script sends `save`. | On the PC `Gespeichert: Gen. 1`; the displays go on showing the class. |
| 7 | Play: move the board as you like (the script watches until Ctrl-C). | The displays follow. |
| 8 | Press the board's reset button, or pull its plug and put it back. | After a few seconds the displays follow again: the model came from the checkpoint. |

The script counts down before every movement (`--countdown`), and the first window that counts
starts 1.5 s after NOW (`--lead`), so that it holds nothing of the movement before. Hold the
board during the check as you held it while teaching: the model learned your movement, not the
word. Light and proximity are channels too: a hand's shadow over the lying board is not what it
was taught as *Ruhe*. `--step` waits for Enter before every movement; `--teach`, `--check` and `--classes`
change the times and the order. The result with its times goes to `build/gestures/run-<time>.json`.

## What happens on the board

```text
 sensors, 25 samples/s ──► the last 25 samples (1 s) ──► per channel: mean and standard deviation
                                                          (16 values on the CodeCell C6)
                                                                    │ every 12 samples
                                                                    ▼
                    Linear(16, 16), ReLU, Linear(16, 3), Softmax: 323 parameters
                                                                    │
                       class and probability ──► to the displays: when the class changes, and every 2 s
                                                                    │ while `label k` is on
                                                                    ▼
        train this window as class k, and one kept window of each class taught before;
        SGD (learning rate 0.2) on the mean gradient of every 5 samples
                                                                    │
                                      save ──► checkpoint in flash (two slots)
```

`prepare.py` builds the sensor application with five settings:

| Setting | Value | Why |
| --- | --- | --- |
| `EDGEIST_BOARD_APP` | `sensors` | the sensors as data source, classes taught over the network |
| `EDGEIST_BOARD_SENSOR_INPUT` | `statistics` | the model gets the mean and the standard deviation of every channel over the window, not the 200 samples |
| `EDGEIST_BOARD_MODEL`, `EDGEIST_BOARD_TRAINABLE` | `codecell_c6/` or `psoc_edge_e84_ai/` here | 2 x channels inputs: 16 or 32 |
| `EDGEIST_BOARD_LABELS` | `labels.txt` | the names of the classes: `Ruhe`, `Kippen`, `Schütteln` |
| `EDGEIST_BOARD_LEARNING_RATE` | `0.2` | the default 0.01 is for models with hundreds of inputs |

Rehearsal is on by default (`EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES`): the board keeps the newest
32 windows of every taught class in RAM and trains one of each along with every new window.

## Why the statistics, and why rehearsal

Teaching one class after the other is the natural way to show a board something, and the worst
case for stochastic gradient descent. `tests/test_sensor_teaching.cpp` runs the application's
teaching on the PC, with the runtime and the models of this directory, on samples it makes itself
(the eight channels of a board that lies still, is rocked on its edge and is shaken, with the
numbers of the CodeCell C6 lying on a desk; one person's movements stay the same within a session,
noise and phases are new each time). Share of the windows of each movement that got its class,
after 15 s of teaching per class, mean over 50 sessions:

| Model input | Rehearsal | Learning rate | still | tilted | shaken | Sessions with every class at 90 % or more |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| statistics | yes | 0.2 | 100 % | 100 % | 100 % | **50 of 50** |
| statistics | no | 0.2 | 0 % | 15 % | 100 % | 0 of 50 |
| samples (`examples/sensors`, 200 inputs) | yes | 0.05 | 100 % | 100 % | 37 % | 0 of 50 |

* **Without rehearsal the class taught last wins.** While only shaking is trained, every step
  moves the model towards "shaken" for every input; lying still, taught first, is then recognised
  in none of its windows.
* **With the samples as input, shaking is not learned in this time.** Lying still and tilting
  differ in the mean of the samples, which a linear layer reads directly. Shaking has the mean of
  lying still and another phase in every window; the standard deviation says it at once.
* **The learning rate has room**: with statistics and rehearsal, 0.1 to 0.5 give 50 of 50; 0.05
  gives 17, and 1.0 gives 49. With 10 s per class, 0.2 to 0.5 give 50 of 50; with 6 s at most 39.

These are movements made by a program. What a hand does differs from person to person, which is
why the script checks every class after teaching and writes the numbers down.

## Result on the boards (2026-11-24)

The lab that day: the CodeCell C6 and the PSOC Edge E84 AI Kit in the WLAN of the bridge, the PC on
the switch. The two display boards were not in the network, and nobody moved the boards: what was
run is everything a board lying on the table can show.

| | CodeCell C6 | PSOC Edge E84 AI Kit |
| --- | --- | --- |
| Channels, model inputs | 8, 16 | 16, 32 |
| Reading all channels | 1.1 ms | 8.0 ms |
| One window through the model | 0.9 to 1.0 ms (the 200-input model of `examples/sensors`: 3.3 ms) | not noted |
| Teaching one class for 8 s | 17 windows, loss of the micro batches 1.27 to 0.50 | 17 windows, 1.61 to 0.05 |
| The class afterwards, 4 s | in 6 of 6 windows | in 6 of 6 windows |
| `save` | 0.03 s; after a reset `Weights: loaded from slot A, checkpoint generation 1` and `Sensoren: Kippen 82 %` in the first window | 0.96 to 1.06 s (a 256 KiB sector of the QSPI flash is erased); 10 of 10 after the correction below |
| Status lines | the script's (`Anlernen: Ruhe`, ...) and the board's (`Sensoren: Kippen 43 %`) arrived at the PC | - |

* **Three classes on a board that lies still cannot be told apart**: the sensors see the same for
  all of them, and the script reports 1 of 3. That is the expected answer, and the reason the last
  step needs a hand.
* **Found on the way, on the PSOC Edge E84 AI Kit**: `save` after teaching stopped the firmware
  for good in 10 of 12 tries. Its QSPI flash code (`boards/psoc-edge-e84-ai/board/board_qspi.c`)
  switched the flash controller back to memory mode without waiting until the controller had
  finished its last transfer, as the vendor's driver asks; the next read of the mapped flash then
  never returned. With the wait: 10 of 10. The default application had not run into it.
* **Still to do**: one session with the movements done by a hand (`run.py` writes the numbers).
  Since 2026-11-25 the displays show the class only, in large letters; that afternoon both
  display boards were flashed with it, and both showed the class the CodeCell C6 sent, the OLED
  of the Heltec and the TFT of the MCBSTM32F200 (their user confirmed it).

## The showcase as profiles of the demo dashboard

```bash
python3 boards/common/tools/demo_dashboard/demo_dashboard.py          # then open http://127.0.0.1:8092
```

The demo dashboard ([`boards/common/tools/demo_dashboard`](../../boards/common/tools/demo_dashboard/README.md))
describes a demonstration as data sources, processing nodes and data sinks. [`profiles/`](profiles)
holds this showcase in three forms; each is opened on the page, changed there and saved under a
name of your own:

| Profile | Who reads the sensors | Who runs the model | |
| --- | --- | --- | --- |
| `s1_c6.json` | the CodeCell C6 | the CodeCell C6 | what `prepare.py c6` builds |
| `s1_c6_psoc_split.json` | the CodeCell C6 | the CodeCell C6 `Linear` and `ReLU`, the PSOC Edge E84 AI Kit the second `Linear` and `Softmax` | one model over two boards on WLAN: both train and keep their layers |
| `s1_raw_three_nodes.json` | the CodeCell C6 and the PSOC kit: each sends the six channels of its motion sensor as raw values | NUCLEO-F767ZI, NUCLEO-H563ZI and FRDM-MCXN947, one layer block each | the sensor boards only collect; each of them is classified on its own with the same model (`motion6/`: 12 inputs) |

On the page a rebuild is a few clicks: take a board out of the nodes, add it to the sources, add
other boards as nodes, *Define a model…* for the new number of channels, *Divide evenly*, save,
*Build and flash*. The dashboard checks while you do it that the model takes what the sources
give, that every node fits its board and that every node can keep the trained weights; where one
cannot, it says so, and its *Weights* menu reads the trained weights from the nodes and flashes
them again. What was run on the boards with these profiles on 2026-11-25 is in the dashboard's
README; `run.py` works with a head of such a profile as with a single board.

## Other boards, other classes

* **Other classes**: write their names into a labels file, one per line (a name of up to 12
  characters keeps the letters of the Heltec's display large), and make a model with as many
  outputs. What a class means is only what you do while it is taught: a hand over the light
  sensor, the board upside down, a knock on the table.
* **Another board with sensors** (`edgeist_sensors.h`): a model with 2 x channels inputs,

  ```bash
  build/host-release/examples/distributed_host/edgeist-make-mlp-model --layers 32,16,3 --seed 1 \
      --model examples/gestures/psoc_edge_e84_ai/model.hex --trainable examples/gestures/psoc_edge_e84_ai/model_trainable.hex
  ```

  and an entry in `MODELS` of `prepare.py`. The script flashes the boards of a lab file
  (`examples/train_compare/lab_mixed.json`, `--lab`) with the methods of `cluster_test.py`; the
  serial numbers of the probes and the MAC addresses of a lab come from `lab.local.json` beside the
  lab file (`examples/train_compare/README.md` describes both).
* **After the showcase**: `prepare.py c6 --restore` flashes the board's own firmware of the lab file again.

## Files

| File | |
| --- | --- |
| `prepare.py` | builds the sensor application for the showcase and flashes it; `--display` for a display board's default firmware, `--restore`, `--build-only` |
| `run.py` | the session: finds the board, teaches, checks, saves, watches; `--help` lists the options |
| `labels.txt` | the names of the three classes |
| `codecell_c6/`, `psoc_edge_e84_ai/`, `motion6/` | the models: `Linear(2 x channels, 16)`, ReLU, `Linear(16, 3)`, Softmax, random factory weights; `motion6/` for the six motion channels that both sensor boards have |
| `profiles/` | the showcase as profiles of the demo dashboard: on one board, split over two, and with two boards that send raw values to three that compute |
| `tests/test_run.py` | `run.py` against a stand-in board on the loopback interface: `python3 -m unittest discover -s examples/gestures/tests` |
