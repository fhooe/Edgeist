#!/usr/bin/env python3
"""Builds the sensor application for the gesture showcase and flashes it onto a board with a motion
sensor; `--display` gives a board with a display its default firmware.

    python3 examples/gestures/prepare.py c6              # CodeCell C6: BNO085 (motion), VCNL4040 (light, proximity)
    python3 examples/gestures/prepare.py psoc            # PSOC Edge E84 AI Kit: BMI270 and its other sensors
    python3 examples/gestures/prepare.py c6 --build-only
    python3 examples/gestures/prepare.py c6 --restore    # the board's own firmware of the lab again
    python3 examples/gestures/prepare.py heltec --display  # Heltec WiFi Kit 8: built for the WLAN of today, flashed

The board is an entry of the lab file (default examples/train_compare/lab_mixed.json: probe or
serial port, how it is flashed); it is built in build/gestures/<board directory> and flashed with
the methods of examples/train_compare/cluster_test.py. What the showcase sets (README.md):

    EDGEIST_BOARD_APP=sensors                the sensors as data source, classes taught over the network
    EDGEIST_BOARD_SENSOR_INPUT=statistics    mean and standard deviation of every channel over a window
    EDGEIST_BOARD_MODEL, _TRAINABLE          Linear(2 x channels, 16), ReLU, Linear(16, 3), Softmax of this directory
    EDGEIST_BOARD_LABELS=labels.txt          Ruhe, Kippen, Schütteln: the displays show the names
    EDGEIST_BOARD_LEARNING_RATE=0.2          SGD; what tests/test_sensor_teaching.cpp teaches with

Afterwards the script waits until the board answers in the network and names the next command.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "examples", "train_compare"))
sys.path.insert(0, os.path.join(ROOT, "boards", "common", "tools"))
import cluster_test  # noqa: E402  (building and flashing a board of the lab file)
import lab_file  # noqa: E402  (the lab file with the probe serials and addresses of this lab)
import net_addresses  # noqa: E402  (the names the boards announce themselves with)
import run as showcase  # noqa: E402  (finding the board in the network)

#: Board directory -> the model of this directory for its channels (2 x channels inputs).
MODELS = {"codecell-c6": "codecell_c6", "psoc-edge-e84-ai": "psoc_edge_e84_ai"}
LEARNING_RATE = "0.2"
DEFAULT_LAB = os.path.join(ROOT, "examples", "train_compare", "lab_mixed.json")


def settings(board_directory):
    """The cache variables of the showcase's firmware for this board."""
    model = os.path.join(HERE, MODELS[board_directory])
    return {
        "EDGEIST_BOARD_APP": "sensors",
        "EDGEIST_BOARD_SENSOR_INPUT": "statistics",
        "EDGEIST_BOARD_MODEL": os.path.join(model, "model.hex"),
        "EDGEIST_BOARD_TRAINABLE": os.path.join(model, "model_trainable.hex"),
        "EDGEIST_BOARD_LABELS": os.path.join(HERE, "labels.txt"),
        "EDGEIST_BOARD_LEARNING_RATE": LEARNING_RATE,
    }


def build(board, directory, values, log_file):
    """Configures and builds; returns the firmware (the ELF the flash methods start from)."""
    name = cluster_test.board_dir(board)
    defines = [f"-D{key}={value}" for key, value in values.items()]
    if board["flash"] in cluster_test.ESP_METHODS:
        cluster_test.run([cluster_test.esp_tool(board), *defines, "build"], env={"EDGEIST_ESP_BUILD_DIR": directory}, timeout=3600, output=log_file)
        return os.path.join(directory, f"edgeist-{name}.elf")
    _, configured = cluster_test.run(["cmake", "--preset", f"{name}-release", "-B", directory, *defines], timeout=600)
    _, built = cluster_test.run(["cmake", "--build", directory], timeout=3600)
    with open(log_file, "w", encoding="utf-8") as handle:
        handle.write(configured + built)
    return os.path.join(directory, "boards", name, f"edgeist-{name}.elf")


def wait_for(board_name, seconds, expect_sensors):
    """Waits until a board of this name announces itself (and answers `info`): (address, info or None)."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        addresses = [address for address, found in showcase.discover(6.0).items() if found.get("board") == board_name]
        if addresses and not expect_sensors:
            return addresses[0], None
        answers = showcase.sensor_boards(addresses)
        if answers:
            return answers[0]
    return None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("board", help="name of the board in the lab file: c6, psoc (with --display: heltec, mcb)")
    parser.add_argument("--lab", default=DEFAULT_LAB, help="lab file (default examples/train_compare/lab_mixed.json)")
    parser.add_argument("--build-only", action="store_true", help="build, do not flash")
    parser.add_argument("--restore", action="store_true", help="flash the board's default firmware of the lab instead (cluster_test.py's)")
    parser.add_argument("--display", action="store_true", help="a board with a display: build its default firmware and flash it")
    parser.add_argument("--wait", type=float, default=90.0, help="seconds to wait for the board in the network after flashing (default 90)")
    args = parser.parse_args()

    lab = lab_file.load(args.lab)
    board = next((entry for entry in lab["boards"] if entry["name"] == args.board), None)
    if board is None:
        parser.error(f"{args.board} is not in {os.path.relpath(args.lab)} ({', '.join(entry['name'] for entry in lab['boards'])})")
    name = cluster_test.board_dir(board)
    work = os.path.join(ROOT, "build", "gestures")
    os.makedirs(work, exist_ok=True)
    try:
        if args.restore:
            firmware = cluster_test.default_firmware(board)
            if not os.path.exists(firmware):
                raise cluster_test.TestError(f"no default firmware at {os.path.relpath(firmware, ROOT)}: build it first (boards/{name}/README.md)")
            sensors = False
        elif args.display:
            directory = os.path.join(work, name)
            cluster_test.log(f"{args.board}: building its default firmware in {os.path.relpath(directory, ROOT)}")
            firmware = build(board, directory, {"EDGEIST_BOARD_APP": "default"}, os.path.join(work, f"{name}.build.txt"))
            sensors = False
        else:
            if name not in MODELS:
                raise cluster_test.TestError(f"{args.board} ({name}) has no model here; boards with one: " + ", ".join(sorted(MODELS))
                                             + " (README.md says how to make one for other channels)")
            directory = os.path.join(work, name)
            cluster_test.log(f"{args.board}: building the sensor application of the showcase in {os.path.relpath(directory, ROOT)}")
            firmware = build(board, directory, settings(name), os.path.join(work, f"{name}.build.txt"))
            sensors = True
        if args.build_only:
            cluster_test.log(f"{args.board}: built {os.path.relpath(firmware, ROOT)}")
            return 0
        cluster_test.log(f"{args.board}: flashing {os.path.relpath(firmware, ROOT)}")
        cluster_test.flash(lab, board, firmware, work)
    except cluster_test.TestError as error:
        print(f"prepare.py: {error}", file=sys.stderr)
        return 1

    cluster_test.log(f"{args.board}: flashed; waiting for it in the network")
    address, info = wait_for(net_addresses.ANNOUNCED_NAMES.get(name, name.upper()), args.wait, sensors)
    if address is None:
        print(f"prepare.py: {args.board} did not {'answer `info`' if sensors else 'announce itself'} within {args.wait:g} s "
              "(boards/common/tools/net_discover.py lists the boards; a WLAN board needs boards/common/wlan_credentials.cmake)", file=sys.stderr)
        return 1
    if info:
        showcase.describe(address, info)
        cluster_test.log(f"next: python3 examples/gestures/run.py --board {address}")
    else:
        cluster_test.log(f"{args.board}: in the network at {address}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
