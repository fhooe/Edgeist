# The camera as a data source: MobileNets on the Raspberry Pi Zero W

`EDGEIST_BOARD_APP=camera` turns the camera of a board into the data of Edgeist: the board
classifies what its camera sees with a pretrained MobileNet, and it learns on the board, with
classes that you give it over the network while the camera looks at what the class means. First
board with a camera: the Raspberry Pi Zero W with its camera module
([`../../boards/raspberry-pi-zero-w/README.md`](../../boards/raspberry-pi-zero-w/README.md)). The
models are torchvision's MobileNetV2 and MobileNetV3-Small with their ImageNet weights, read without
PyTorch.

```bash
python3 examples/camera/make_models.py                          # build/camera/mobilenet_v2, .../mobilenet_v3_small
build/host-release/examples/camera/edgeist-classify --model build/camera/mobilenet_v2 build/camera/mobilenet_v2/test
cmake --preset raspberry-pi-zero-w-camera && cmake --build --preset raspberry-pi-zero-w-camera
boards/raspberry-pi-zero-w/tools/pi.sh run build/raspberry-pi-zero-w-camera
python3 boards/common/tools/sensor_teach.py edgeist-pi0w.local watch --time 20   # what it recognises
python3 boards/common/tools/camera_stream.py --show                              # what it sees, as a window
```

## Files

| File | What |
| --- | --- |
| `make_models.py` | the camera models from torchvision's weight files: graph, export, test images |
| `classify.cpp` | `edgeist-classify`: a camera model on PPM images, on the PC and on the board; timing, also per kind of layer (`--layers`), and a hash of the outputs |
| `../../boards/common/app/app_camera.cpp` | the camera application of the boards |
| `../../boards/common/include/edgeist_camera.h` | the camera of a board (hardware abstraction) |
| `../../boards/common/drivers/rpicam/` | that camera on Raspberry Pi OS (`rpicam-vid`), and a stand-in for tests on the PC |
| `../../boards/common/tools/camera_stream.py` | the frames the board classified, on the PC: PNG files or a window (below) |
| `../../boards/common/tools/camera_vlc.py` | the same as a video for VLC or a browser, with the predictions in the picture (below) |
| `../../runtime/include/edgeist/runtime/image.hpp` | a frame as the input of a model: crop and scaling in integers |
| `../../nmcm/common/nmcm_common/frontends/torch_pickle.py`, `torchvision.py` | torchvision's weight files without PyTorch ([`../../doc/exporter.md`](../../doc/exporter.md), section 3.1) |

## The models

`make_models.py` reads the weight files of torchvision (by default from `build/pretrained/`:
`mobilenet_v2-b0353104.pth`, `mobilenet_v3_small-047dcff4.pth` and `imagenet_classes.txt`, the names
of the 1000 classes; they are not part of the sources) and writes for each model a directory
`build/camera/<name>/` with `model.hex`, `model_trainable.hex`, `labels.txt`, `model.json` (the
decoded model without its values) and `report.txt` (what every pass did and how it was verified, and
the classes of the test images).

**Every camera model takes pixels:** 3 x H x W values 0..255, the colour planes R, G and B one after
the other. torchvision's normalisation, `(pixel / 255 - mean) / std` with the ImageNet mean and std,
is folded into the first convolution, so a float model takes the pixel values as floats and an int8
model the bytes themselves (`ModelRuntime::inference_u8`). The first convolution pads with zeros,
which are now black instead of the mean colour: its outputs along the top and left edge of the image
change (row 0 and column 0 of 112 x 112). On the 15 test photos of MobileNetV2 that changed the
probabilities by at most 0.036 and the best class of one photo, where the two best classes were 0.04
apart (canoe 0.445 and paddle 0.403 before, paddle 0.432 after). Every model ends in a `Softmax`: the camera application prints probabilities and trains with
cross-entropy on them.

**Only the last `Linear` layer is trainable**; everything else is stored frozen in `model.hex`, so the
trainable image and a checkpoint hold the classifier alone, and the board trains with
`LastLayerTraining`: the backward pass ends at the classifier.

| Directory | Model | Parameters | `model.hex` | `model_trainable.hex` | Test photos: best class as float32 |
| --- | --- | --- | ---: | ---: | --- |
| `mobilenet_v2` | MobileNetV2, float32, 224 x 224, 1000 classes | 3.5 M | 8 833 088 | 5 124 000 | (the reference) |
| `mobilenet_v2_fp16` | the same with float16 parameters (float32 arithmetic) | 3.5 M | 4 419 456 | 2 562 000 | 15 of 15 |
| `mobilenet_v2_int8` | int8 weights and activations, calibrated on the 15 photos (`--quantization-tolerance 0.6`) | 3.5 M | 2 332 036 | 1 284 000 | 13 of 15 (probabilities up to 0.31 off) |
| `mobilenet_v3_small` | MobileNetV3-Small, float32, 224 x 224, 1000 classes | 2.5 M | 6 053 676 | 4 100 000 | (the reference) |
| `mobilenet_v3_small_fp16` | float16 parameters | 2.5 M | 3 030 076 | 2 050 000 | 15 of 15 |
| `mobilenet_v2_teach3`, `mobilenet_v3_small_teach3` | `--teach 3`: a new classifier with 3 classes and zero weights | | 8 833 088, 6 053 676 | 15 372, 12 300 | (learns on the board) |

The int8 variant of MobileNetV3-Small cannot be had this way: with scales from the minimum and maximum
of 15 photos (per tensor for the activations, per channel for the weights) its outputs are wrong
(HardSwish, squeeze-and-excitation and the narrow layers of V3 are known to need more than that), and
the export stops at its check. MobileNetV2's int8 export passes with a higher tolerance; better
calibration data are photos of what the camera will see (`--images <directory>`).

Test images: the photos in `--images` (default: the 15 avatars of `/usr/share/pixmaps/faces` of a
GNOME desktop, if there are any), cut and scaled as the board does (below); their model inputs are
written to `<name>/test/*.ppm` for `edgeist-classify`. With MobileNetV2 the reference executor and the
C++ runtime agree: Egyptian cat 0.75, espresso 0.98, hummingbird 1.00, electric guitar 0.94, volcano
1.00, wing (of an aeroplane) 1.00.

## What the board does with a frame

```text
 rpicam-vid ──► YUV 4:2:0, 384 x 288, 5 frames/s ──► reader thread: the newest frame
 (the GPU's image processor scales the sensor's image)          │ when the model is ready
                                                                ▼
                       RGB (sYCC, BT.601 or Rec.709; integers) ─► the middle 288 x 288, scaled to 224 x 224
                                                                │ (center_crop_resize: bilinear, 16.16 fixed point)
                                                                ▼
                               model (float: pixel values; int8: the bytes) ──► probabilities of the classes
                                                                │                 console, status line, "watch"
                                    label <k> on ──►            ▼
                               train_sample(frame, class k), SGD step per micro batch (the classifier only)
                                                                │
                                                        save ──► checkpoint (A/B slots in the storage file)
```

`edgeist::image::center_crop_resize()` computes in integers only, so the PC, every board and
`make_models.py` (`crop_resize`, the same arithmetic in numpy) get the same bytes for the same frame
(`tests/test_image.cpp` compares their hashes).

On the Raspberry Pi Zero W one inference of MobileNetV3-Small takes 1.3 s and one of MobileNetV2 7.6 s;
the camera application classified a frame every 1.43 s with MobileNetV3-Small. The board's README has
the times of all variants and what made the convolutions faster.

## Commands

The camera application takes the commands of the sensor application, over UDP port 7012, with
`boards/common/tools/sensor_teach.py` (or any script):

| Command | Answer |
| --- | --- |
| `info` | board, camera (the sensor's name), frame size and rate, model input, classes, time of the last classification, checkpoint generation, the stream's port and its clients |
| `watch on`, `watch off` | every classification: the three best classes with their probabilities, the frame number and the time |
| `label <k>`, `label off` | the following frames train the classifier with class k (micro batches of `EDGEIST_BOARD_BATCH_SIZE`, SGD with `EDGEIST_BOARD_LEARNING_RATE`) |
| `save` | the trained classifier as a new checkpoint generation (it survives a restart) |
| `forget` | the factory weights again |
| `snapshot` | the model input of the newest frame as `~/.local/state/edgeist/camera-snapshot.ppm` on the board: what the model sees |

To teach the board three things of your own: build the camera application with a `--teach 3` model
(`-DEDGEIST_BOARD_MODEL=$PWD/build/camera/mobilenet_v3_small_teach3/model.hex
-DEDGEIST_BOARD_TRAINABLE=$PWD/build/camera/mobilenet_v3_small_teach3/model_trainable.hex`), put the
first thing in front of the camera and run `sensor_teach.py <board> label 0 --time 30`, then the
second with `label 1`, the third with `label 2`, then `watch` and `save`. The names of the classes
are the lines of `labels.txt` of the model (`class0` ... until you edit it and build again).

## The frames on the network

The camera application sends every frame it classified, as the model saw it, to the programs that
connect to its stream: TCP port 7013 (`EDGEIST_BOARD_STREAM_PORT`; 0 turns it off), up to four at
once ([`../../doc/networking.md`](../../doc/networking.md), "A stream to several clients"). A
program that connects gets the newest frame at once and then each new one; one that reads slowly
skips frames and holds up neither the others nor the board. The address announcement names the
stream (`stream=camera:7013`), so a program finds the board without its address. Each frame is one
line of JSON and then the pixels:

```text
{"stream":"camera","board":"RPI-ZERO-W","camera":"ov5647","frame":95,"classified":13,"time_ms":21334,
 "inference_ms":1445,"width":224,"height":224,"format":"rgb8","bytes":150528,
 "top":[{"class":908,"name":"wing","p":0.1660},{"class":818,"name":"spotlight","p":0.1630},
        {"class":557,"name":"flagpole","p":0.0730}],"label":-1,"generation":0}
<150528 bytes: R, G, B of each pixel, row after row from the top>
```

`frame` is the camera's number of the frame, `classified` the number of classifications so far,
`label` the class that the frames train (`label <k>`; -1: none). `boards/common/tools/camera_stream.py`
receives them and writes PNG files, or shows the newest in a window:

```bash
python3 boards/common/tools/camera_stream.py                         # the board that announces a camera
python3 boards/common/tools/camera_stream.py edgeist-pi0w.local --count 5 --out build/camera-frames
python3 boards/common/tools/camera_stream.py edgeist-pi0w.local --latest-only   # only latest.png, replaced
python3 boards/common/tools/camera_stream.py edgeist-pi0w.local --show          # a window (tkinter)
```

```text
RPI-ZERO-W at 192.168.178.30: camera stream on TCP port 7013
frame 73: wing 0.260, flagpole 0.243, beacon 0.062 (1417 ms) -> build/camera-frames/frame-000073.png
frame 80: wing 0.174, flagpole 0.143, spotlight 0.126 (1464 ms) -> build/camera-frames/frame-000080.png
```

On the Raspberry Pi Zero W a frame of 224 x 224 is 150 KB, one per classification (every 1.45 s with
MobileNetV3-Small): about 100 KB/s for each client over WLAN. The stream made a classification about
1 % slower (1.44 to 1.45 s instead of 1.43 s).

### In VLC, with the predictions in the picture

`boards/common/tools/camera_vlc.py` turns the stream into a video that VLC plays: it draws every
frame twice as large, with the three best classes, their probabilities as bars and the frame number
below it, and serves it as MJPEG over HTTP (Pillow on the PC; Debian: `python3-pil`). With the
Raspberry Pi Zero W one command does all of it: it starts the camera application on the Pi (from
`build/raspberry-pi-zero-w-camera`, in `~/edgeist-camera` with a checkpoint file of its own; the
default firmware in `~/edgeist` stays), the video and VLC, and closing VLC or Ctrl-C stops it all:

```bash
python3 boards/common/tools/camera_vlc.py --pi --vlc          # camera application, video and VLC
python3 boards/common/tools/camera_vlc.py                     # when the camera application runs already
vlc http://localhost:8090/camera.mjpg                          # then this, or Media > Open Network Stream
python3 boards/common/tools/camera_vlc.py edgeist-pi0w.local --scale 3 --http-port 8091
```

```text
video: vlc http://localhost:8090/camera.mjpg   (browser: http://localhost:8090/)
Raspberry Pi edgeist-pi0w.local: looking for it
Raspberry Pi 192.168.178.30: camera application started (~/edgeist-camera; its log: camera.log), loading its model ...
VLC: http://localhost:8090/camera.mjpg
connected to 192.168.178.30:7013
127.0.0.1: video started (VLC/3.0.24)
```

The video is there before the board is: VLC shows a picture that says what the bridge waits for
(a board that announces a camera, or the camera application to start) instead of failing with
"unable to open the MRL", and gets the video at every address of the server, also with a typo after
`/camera.mjpg`. The bridge looks for the board until one announces a camera.

Every client gets the newest picture four times a second (`--fps`), so VLC sees a steady video
although the board classifies every 1.45 s; before the first frame and while the board is away, a
picture says what it waits for, and the bridge connects again when the board is back. A browser
shows `http://<PC>:8090/`; `/latest.jpg` is the newest picture, `/latest.json` its predictions. On
2026-11-21 VLC 3.0.24 played it with its `mjpeg` demuxer (`cvlc http://localhost:8090/camera.mjpg`),
448 x 572 pixels, and the bridge came back by itself after the firmware on the board was restarted;
on 2026-11-22 `--pi --vlc` started everything from a freshly booted Pi (first picture after about 30 s:
copying the program over WLAN, loading the model) and stopped the camera application again when VLC
was closed, and when the bridge got SIGTERM.
