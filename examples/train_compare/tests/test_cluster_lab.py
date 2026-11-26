"""The lab files of cluster_test.py and how it chooses the boards of a scenario.

cluster_test.py builds, flashes and runs a scenario on the boards of a lab file. These tests
need no board: they check the lab files of this directory, moving a lab into another network,
the serial port patterns, the summary, and divide(), which chooses the boards that take part
(left out: boards too small for any part, boards beyond the parts of the model; displays first)
and divides the layers among them. The memory plans of the device program are made up here, so
that no host build is needed.
"""

import contextlib
import copy
import io
import itertools
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
import unittest.mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support  # noqa: E402
from train_compare import case, nodes  # noqa: E402

sys.path.insert(0, support.EXAMPLE_DIR)
import cluster_test  # noqa: E402
import lab_file  # noqa: E402  (boards/common/tools, on the path through cluster_test)
import net_addresses  # noqa: E402  (boards/common/tools, on the path through cluster_test)


def load_lab(name):
    with open(os.path.join(support.EXAMPLE_DIR, name), encoding="utf-8") as handle:
        return json.load(handle)


class LabFileTest(unittest.TestCase):
    def test_the_lab_files_of_this_directory(self):
        for name in ("lab_5boards.json", "lab_mixed.json"):
            with self.subTest(name):
                lab = load_lab(name)
                cluster_test.check_lab(lab)
                for board in lab["boards"]:
                    self.assertTrue(cluster_test.case_budget(board) > 0 and cluster_test.ram_budget(board) > 0, board["name"])
        mixed = load_lab("lab_mixed.json")
        self.assertEqual({board["flash"] for board in mixed["boards"]}, set(cluster_test.CMAKE_METHODS + cluster_test.ESP_METHODS))
        self.assertEqual(len({board["ip"] for board in mixed["boards"]}), len(mixed["boards"]))

    def test_entries_the_script_cannot_use(self):
        lab = load_lab("lab_mixed.json")
        broken = copy.deepcopy(lab)
        broken["boards"].insert(0, broken["boards"].pop(5))  # an ESP board as the coordinator
        with self.assertRaisesRegex(cluster_test.TestError, "resets the chip"):
            cluster_test.check_lab(broken)
        broken = copy.deepcopy(lab)
        m0s = next(index for index, board in enumerate(broken["boards"]) if board["flash"] == "bouffalo")
        broken["boards"].insert(0, broken["boards"].pop(m0s))  # the Sipeed M0S Dock as the coordinator
        with self.assertRaisesRegex(cluster_test.TestError, "gone while it is flashed"):
            cluster_test.check_lab(broken)
        for change, message in ((lambda b: b.update(flash="jtag"), "unknown flash method"), (lambda b: b.pop("console"), "console"),
                                (lambda b: b.update(name="h563"), "name of its own"), (lambda b: b.update(board="no-such-board"), "no boards/")):
            broken = copy.deepcopy(lab)
            change(broken["boards"][5])
            with self.subTest(message), self.assertRaisesRegex(cluster_test.TestError, message):
                cluster_test.check_lab(broken)

    def test_move_to_another_network(self):
        lab = load_lab("lab_mixed.json")
        with contextlib.redirect_stdout(io.StringIO()):
            cluster_test.move_to_subnet(lab, "192.168.178", None)
        self.assertEqual(lab["gateway"], "192.168.178.254")
        self.assertEqual(lab["boards"][0]["ip"], "192.168.178.240")
        self.assertEqual(next(board["ip"] for board in lab["boards"] if board["flash"] == "pi"), "auto")
        with contextlib.redirect_stdout(io.StringIO()):
            cluster_test.move_to_subnet(lab, "10.42.2", "10.42.2.254")
        self.assertEqual((lab["gateway"], lab["boards"][1]["ip"]), ("10.42.2.254", "10.42.2.241"))
        with self.assertRaisesRegex(cluster_test.TestError, "first three numbers"):
            cluster_test.move_to_subnet(lab, "10.42", None)

    def test_serial_port_patterns(self):
        directory = tempfile.mkdtemp(prefix="cluster_lab_")
        try:
            for name in ("usb-CP2104_000000D1-if00-port0", "usb-CP2104_00000032-if00-port0"):
                open(os.path.join(directory, name), "w").close()
            board = {"name": "d1mini", "console": os.path.join(directory, "*000000D1*")}
            self.assertTrue(cluster_test.console_port(board).endswith("000000D1-if00-port0"))
            board["console"] = os.path.join(directory, "*CP2104*")
            with self.assertRaisesRegex(cluster_test.TestError, "2 serial ports match"):
                cluster_test.console_port(board)
            board["console"] = os.path.join(directory, "*FFFF*")
            with self.assertRaisesRegex(cluster_test.TestError, "no serial ports match"):
                cluster_test.console_port(board)
            board["console"] = "/dev/ttyACM7"  # no pattern: as it is
            self.assertEqual(cluster_test.console_port(board), "/dev/ttyACM7")
        finally:
            shutil.rmtree(directory, ignore_errors=True)

    def test_ram_budgets_shrink_with_the_cluster(self):
        h563, mcb, c6 = ({"name": name, "board": board} for name, board in (("h563", "nucleo-h563zi"), ("mcb", "mcbstm32f200"), ("c6", "codecell-c6")))
        # The budgets of the five-board lab (measured with five nodes) are the ones of 2026-11-20.
        self.assertEqual((cluster_test.ram_budget(h563, 5), cluster_test.ram_budget(mcb, 5)), (546_216, 70_864))
        # Every further node costs a receive window and a TCP connection on lwIP, nothing on an ESP board.
        self.assertEqual(cluster_test.ram_budget(h563, 12), 546_216 - 7 * 6_004)
        self.assertEqual(cluster_test.ram_budget(mcb, 12), 70_864 - 7 * 3_084)
        self.assertEqual(cluster_test.ram_budget(c6, 12), cluster_test.ram_budget(c6, 2))
        self.assertEqual(cluster_test.ram_budget(dict(h563, ram_budget=1234), 12), 1234)  # the lab file's own figure, as it is
        self.assertEqual((cluster_test.max_nodes({"name": "heltec", "board": "heltec-wifi-kit-8"}), cluster_test.max_nodes(c6)), (8, 16))

    def test_summary_names_the_boards_left_out(self):
        results = [{"title": "LSTM", "nodes": [{"board": "h563", "first": 0, "last": 1}, {"board": "psoc", "first": 1, "last": 6}],
                    "left_out": [{"board": "heltec", "reason": "..."}], "host_local": {"pass": True}, "host_cluster": {"pass": True},
                    "boards": {"pass": None, "loss_per_step_abs": None}},
                   {"title": "GRU", "error": "fewer than two boards can take part"}]
        table = cluster_test.summary_table(results).splitlines()
        self.assertIn("Ausgelassen", table[0])
        self.assertEqual(table[2], "| LSTM | h563 [0,1), psoc [1,6) | heltec | PASS | PASS | - | - |")
        self.assertEqual(table[3], "| GRU | fewer than two boards can take part | - | - | - | - | - |")


class AddressCheckTest(unittest.TestCase):
    """net_addresses.py, which cluster_test.py and the showcase run before flashing: how it reads the
    kernel's neighbour table, and which answers it counts as conflicts. No network is used."""

    def test_the_mac_esptool_reports(self):
        # An ESP32 prints its MAC (twice); an ESP32-C6, which has an 802.15.4 radio as well, prints the
        # 8-byte address as "MAC:" and the one of its WLAN, which the lab file names, as "BASE MAC:".
        esp32 = "esptool v5.1.0\nChip type:          ESP32-D0WD-V3\nMAC:                B8:D6:1A:00:00:0C\nMAC:                b8:d6:1a:00:00:0c\n"
        c6 = "Chip type:          ESP32-C6FH8 (QFN32) (revision v0.2)\nMAC:                cc:ba:97:ff:fe:00:00:c6\nBASE MAC:           cc:ba:97:00:00:c6\nMAC_EXT:            ff:fe\n"
        self.assertEqual(net_addresses.esptool_mac(esp32), "b8:d6:1a:00:00:0c")
        self.assertEqual(net_addresses.esptool_mac(c6), "cc:ba:97:00:00:c6")
        self.assertIsNone(net_addresses.esptool_mac("A fatal error occurred: Could not open /dev/ttyUSB7"))
        self.assertIsNone(net_addresses.esptool_mac("MAC:                cc:ba:97:ff:fe:00:00:c6\n"))  # no 6-byte address: nothing to compare

    def test_the_lab_files_use_distinct_addresses(self):
        for name in ("lab_5boards.json", "lab_mixed.json"):
            with self.subTest(name):
                addresses = net_addresses.lab_addresses(os.path.join(support.EXAMPLE_DIR, name))
                self.assertEqual(len(addresses), sum(1 for board in load_lab(name)["boards"] if board["ip"] != "auto"))

    def test_neighbour_states_until_settled(self):
        old, new, board = "06:00:00:00:00:0a", "06:00:00:00:00:0b", "02:ed:00:00:56:34"

        def entry(address, state, mac=None):
            return dict({"dst": address, "state": [state]}, **({"lladdr": mac} if mac else {}))

        # One table per pass of probe()'s loop. 10.0.0.1: nobody answers the broadcast request.
        # 10.0.0.2: an older entry of a device that left fails its unicast requests (FAILED does
        # not count yet); the broadcast request finds the device that holds the address now.
        # 10.0.0.3: a device that answers the ping. 10.0.0.4: the kernel never settles it.
        tables = [
            [entry("10.0.0.1", "INCOMPLETE"), entry("10.0.0.2", "STALE", old), entry("10.0.0.3", "DELAY", board)],
            [entry("10.0.0.1", "INCOMPLETE"), entry("10.0.0.2", "DELAY", old), entry("10.0.0.3", "DELAY", board)],
            [entry("10.0.0.1", "FAILED"), entry("10.0.0.2", "PROBE", old)],
            [entry("10.0.0.2", "FAILED")],
            [entry("10.0.0.2", "INCOMPLETE")],
            [entry("10.0.0.2", "REACHABLE", new)],
        ]
        passes = []

        def ip_json(*args):
            self.assertEqual(args, ("-4", "neigh", "show"))
            passes.append(None)
            return tables[min(len(passes), len(tables)) - 1]

        class Ping:
            def __init__(self, command, **_):
                self.returncode = 0 if command[-1] == "10.0.0.3" else 1

            def poll(self):
                return self.returncode

        clock = [0.0]
        with unittest.mock.patch.object(net_addresses, "_ip_json", ip_json), \
                unittest.mock.patch.object(net_addresses.subprocess, "Popen", Ping), \
                unittest.mock.patch.object(net_addresses.time, "monotonic", lambda: clock[0]), \
                unittest.mock.patch.object(net_addresses.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
            answers = net_addresses.probe(["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4"], seconds=3.0)
        self.assertEqual(answers, {"10.0.0.1": None, "10.0.0.2": new, "10.0.0.3": board, "10.0.0.4": "?"})

    def test_which_answers_are_conflicts(self):
        found = {
            "10.0.0.1": {"route": "link", "mac": None, "board": None},
            "10.0.0.2": {"route": "link", "mac": "02:ed:00:00:00:02", "board": "NUCLEO-H563ZI"},
            "10.0.0.3": {"route": "link", "mac": "02:ed:00:00:00:03", "board": "FRDM-MCXN947"},
            "10.0.0.4": {"route": "link", "mac": "02:ed:00:00:00:04", "board": "MCBSTM32F200"},
            "10.0.0.5": {"route": "link", "mac": "06:00:00:00:00:0a", "board": None},
            "10.0.0.6": {"route": "link", "mac": "02:ed:00:00:00:06", "board": None},
            "10.0.0.7": {"route": "local", "mac": None, "board": None},
            "10.0.0.8": {"route": "routed", "mac": None, "board": None},
            "10.0.0.9": {"route": "link", "mac": "?", "board": None},
            "10.0.0.10": {"route": "link", "mac": "b0:65:3a:00:00:84", "board": "KIT_PSE84_AI"},
        }
        planned = {"10.0.0.1": "nucleo-n657x0-q", "10.0.0.2": "nucleo-h563zi", "10.0.0.3": "nucleo-f767zi", "10.0.0.4": "nucleo-n657x0-q",
                   "10.0.0.5": "nucleo-f767zi", "10.0.0.6": "nucleo-f767zi", "10.0.0.7": "nucleo-h563zi", "10.0.0.8": "esp32-thing-plus",
                   "10.0.0.9": "frdm-mcxn947", "10.0.0.10": "psoc-edge-e84-ai"}
        with unittest.mock.patch.object(net_addresses, "survey", lambda addresses, seconds: ({a: found[a] for a in addresses}, None)):
            problems, notes = net_addresses.check(planned)
        # Free, the board's own (also under another name: KIT_PSE84_AI) and a board of the run: no conflict.
        self.assertEqual(problems, ["10.0.0.4 (nucleo-n657x0-q) is taken by the board MCBSTM32F200 (02:ed:00:00:00:04), which does not take part",
                                    "10.0.0.5 (nucleo-f767zi) is taken by another device (MAC 06:00:00:00:00:0a)",
                                    "10.0.0.7 (nucleo-h563zi) is an address of this PC"])
        self.assertEqual([note.split(" ", 1)[0] for note in notes], ["10.0.0.3", "10.0.0.6", "10.0.0.8", "10.0.0.9"])
        self.assertIn("takes part", notes[0])
        self.assertIn("does not announce itself", notes[1])


class EspPortTest(unittest.TestCase):
    """esp_port(): an ESP board is flashed on the port whose chip has the lab file's "mac". Two
    CH340 without a serial number share one /dev/serial/by-id name (the Thing Plus and the lab
    bridge), so the port the name leads to may be another board. No serial port is used."""

    def port_of(self, board, macs, kinds, links=None):
        # macs: port -> MAC the chip there reports; kinds: port -> (vendor, product); links: name -> port
        links = links or {"/dev/serial/by-id/ch340": "/dev/ttyUSB2"}
        globs = {"/dev/ttyUSB*": sorted(p for p in kinds if p.startswith("/dev/ttyUSB")), "/dev/ttyACM*": sorted(p for p in kinds if p.startswith("/dev/ttyACM"))}
        asked = []

        def read_mac(port):
            asked.append(port)
            return macs.get(port)

        with unittest.mock.patch.object(cluster_test, "read_mac", read_mac), \
                unittest.mock.patch.object(cluster_test, "usb_id", lambda port: kinds.get(port)), \
                unittest.mock.patch.object(cluster_test.glob, "glob", lambda pattern: globs.get(pattern, [])), \
                unittest.mock.patch.object(cluster_test.os.path, "realpath", lambda path: links.get(path, path)), \
                contextlib.redirect_stdout(io.StringIO()):
            return cluster_test.esp_port(board), asked

    def test_the_port_with_the_board_s_mac(self):
        ch340, cp2104 = ("1a86", "7523"), ("10c4", "ea60")
        kinds = {"/dev/ttyUSB0": ch340, "/dev/ttyUSB1": cp2104, "/dev/ttyUSB2": ch340}
        thingplus = {"name": "thingplus", "console": "/dev/serial/by-id/ch340", "mac": "B8:D6:1A:00:00:0C"}
        # The name leads to the bridge (ttyUSB2): the other CH340 is asked, the CP2104 is not.
        port, asked = self.port_of(thingplus, {"/dev/ttyUSB2": "4c:11:ae:00:00:10", "/dev/ttyUSB0": "b8:d6:1a:00:00:0c"}, kinds)
        self.assertEqual((port, asked), ("/dev/ttyUSB0", ["/dev/ttyUSB2", "/dev/ttyUSB0"]))
        # The name leads to the board itself: one question.
        port, asked = self.port_of(thingplus, {"/dev/ttyUSB2": "b8:d6:1a:00:00:0c"}, kinds)
        self.assertEqual((port, asked), ("/dev/ttyUSB2", ["/dev/ttyUSB2"]))
        # Not plugged in: an error that names what answered.
        with self.assertRaisesRegex(cluster_test.TestError, "no serial port answers with its MAC b8:d6:1a:00:00:0c.*4c:11:ae:00:00:10"):
            self.port_of(thingplus, {"/dev/ttyUSB2": "4c:11:ae:00:00:10"}, kinds)
        # Without "mac": the console as it is, no chip is asked (and reset).
        port, asked = self.port_of({"name": "x", "console": "/dev/serial/by-id/ch340"}, {}, kinds)
        self.assertEqual((port, asked), ("/dev/serial/by-id/ch340", []))

    def test_the_usb_socket_first(self):
        ch340 = ("1a86", "7523")
        kinds = {"/dev/ttyUSB0": ch340, "/dev/ttyUSB2": ch340}
        macs = {"/dev/ttyUSB2": "4c:11:ae:00:00:10", "/dev/ttyUSB0": "b8:d6:1a:00:00:0c"}
        socket = "/dev/serial/by-path/pci-0000:00:14.0-usb-0:1:1.0-port0"
        thingplus = {"name": "thingplus", "console": "/dev/serial/by-id/ch340", "mac": "b8:d6:1a:00:00:0c", "usb_path": socket}
        links = {"/dev/serial/by-id/ch340": "/dev/ttyUSB2", socket: "/dev/ttyUSB0"}
        # The board in its socket: only its own chip is asked, the bridge behind the shared name is not.
        with unittest.mock.patch.object(cluster_test.os.path, "exists", lambda path: path in links):
            port, asked = self.port_of(thingplus, macs, kinds, links)
        self.assertEqual((port, asked), ("/dev/ttyUSB0", ["/dev/ttyUSB0"]))
        # Moved to another socket (the path is gone): the search of before, console first.
        with unittest.mock.patch.object(cluster_test.os.path, "exists", lambda path: False):
            port, asked = self.port_of(thingplus, macs, kinds, links)
        self.assertEqual((port, asked), ("/dev/ttyUSB0", ["/dev/ttyUSB2", "/dev/ttyUSB0"]))
        # "usb_path" without "mac" is a mistake in the lab file.
        lab = load_lab("lab_mixed.json")
        broken = copy.deepcopy(lab)
        del next(board for board in broken["boards"] if board.get("usb_path"))["mac"]
        with self.assertRaisesRegex(cluster_test.TestError, "usb_path"):
            cluster_test.check_lab(broken)

    def test_a_mac_must_be_one(self):
        lab = load_lab("lab_mixed.json")
        self.assertTrue(all(board.get("mac") for board in lab["boards"] if board["flash"] in cluster_test.ESP_METHODS))
        broken = copy.deepcopy(lab)
        next(board for board in broken["boards"] if board["name"] == "thingplus")["mac"] = "b8:d6:1a:00:00"
        with self.assertRaisesRegex(cluster_test.TestError, "not a MAC address"):
            cluster_test.check_lab(broken)


class ChoosingBoardsTest(unittest.TestCase):
    """divide() on a small stacked LSTM, with memory plans made up: the node with the last layer needs the most."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.mkdtemp(prefix="cluster_choose_")
        cls.case = os.path.join(cls.directory, "case")
        case.export_case(cls.case, support.tiny_config("lstm", num_layers=3, dense_layers=1), train_count=8, eval_count=4)
        with open(os.path.join(cls.case, "model.hex"), "rb") as model, open(os.path.join(cls.case, "model_trainable.hex"), "rb") as trainable:
            cls.sizes = nodes.image_sizes(model.read(), trainable.read())
        bounds = [0] + cls.sizes.cuts + [cls.sizes.layers]
        arena = {(a, b): (30000 if b == cls.sizes.layers else 2000) for a, b in itertools.combinations(bounds, 2)}
        weights = {(a, b): cls.sizes.trainable_bytes(a, b) for a, b in itertools.combinations(bounds, 2)}
        cls.plans = nodes.RangePlans(cls.sizes.layers, arena, weights)
        cls.parts = len(cls.sizes.cuts) + 1
        cls.saved_plan_ranges = nodes.plan_ranges
        nodes.plan_ranges = lambda planner, directory: cls.plans

    @classmethod
    def tearDownClass(cls):
        nodes.plan_ranges = cls.saved_plan_ranges
        shutil.rmtree(cls.directory, ignore_errors=True)

    def divide(self, boards, all_boards=False):
        args = types.SimpleNamespace(all_boards=all_boards, host_build="unused")
        work = tempfile.mkdtemp(dir=self.directory)
        with contextlib.redirect_stdout(io.StringIO()):
            members, left_out = cluster_test.divide(args, self.case, work, boards)
        return [board["name"] for board in members], [(board["name"], reason) for board, reason in left_out]

    @staticmethod
    def board(name, ram=10**6, monitor=False):
        return {"name": name, "board": "nucleo-h563zi", "case_budget": 10**6, "ram_budget": ram, "monitor": monitor}

    def test_boards_too_small_for_any_part_are_left_out(self):
        smallest = min(self.plans.ram(a, b) for a, b in itertools.combinations([0] + self.sizes.cuts + [self.sizes.layers], 2) if a > 0)
        boards = [self.board("coordinator"), self.board("tiny", ram=smallest - 1), self.board("worker")]
        members, left_out = self.divide(boards)
        self.assertEqual(members[0], "coordinator")
        self.assertEqual(sorted(members), ["coordinator", "worker"])
        self.assertEqual([name for name, _ in left_out], ["tiny"])
        self.assertIn("too small for any part", left_out[0][1])
        with self.assertRaisesRegex(cluster_test.TestError, "--all-boards"):
            self.divide(boards, all_boards=True)

    def test_not_more_boards_than_parts_displays_first(self):
        workers = [self.board(f"worker{k}", ram=10**6 - k) for k in range(self.parts)]  # one more than there is room for
        boards = [self.board("coordinator"), self.board("display", monitor=True), *workers]
        members, left_out = self.divide(boards)
        self.assertEqual(len(members), self.parts)
        self.assertEqual([name for name, _ in left_out], ["display", f"worker{self.parts - 1}"])  # the display, then the smallest
        self.assertIn(f"{self.parts} parts at most", left_out[0][1])
        with self.assertRaisesRegex(cluster_test.TestError, "--all-boards"):
            self.divide(boards, all_boards=True)
        members, left_out = self.divide(boards[:-1], all_boards=True)  # only the display has to go: allowed
        self.assertEqual(([name for name, _ in left_out], len(members)), (["display"], self.parts))

    def test_boards_that_cannot_hold_the_connections_are_left_out(self):
        boards = [self.board("coordinator"), *(self.board(f"worker{k}") for k in range(3))]
        boards[2] = dict(boards[2], max_nodes=3)
        members, left_out = self.divide(boards)
        self.assertEqual((sorted(members), [name for name, _ in left_out]), (["coordinator", "worker0", "worker2"], ["worker1"]))
        self.assertIn("cluster of 3 nodes at most", left_out[0][1])

    def test_a_small_board_does_not_get_the_last_layer(self):
        small = self.plans.ram(self.sizes.cuts[0], self.sizes.cuts[1]) + 1000  # enough for a middle part, not for the last
        boards = [self.board("coordinator"), self.board("small", ram=small), self.board("large")]
        members, left_out = self.divide(boards)
        self.assertEqual((members, left_out), (["coordinator", "small", "large"], []))


class LocalValuesTest(unittest.TestCase):
    """boards/common/tools/lab_file.py: what only one lab knows about its hardware (the serial numbers of
    its probes, its serial ports, the MAC addresses of its boards) lies beside the lab file, in a file
    that Git ignores, and every tool reads a lab file with it laid over."""

    def setUp(self):
        self.directory = tempfile.mkdtemp(prefix="edgeist-lab-")
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)
        self.lab = os.path.join(self.directory, "lab.json")
        with open(self.lab, "w", encoding="utf-8") as handle:
            json.dump({"boards": [{"name": "h563", "board": "nucleo-h563zi", "ip": "10.0.0.1", "serial": "000000000000000000000563"},
                                  {"name": "c6", "board": "codecell-c6", "ip": "10.0.0.2", "mac": "cc:ba:97:00:00:c6"}],
                       "tools": {"openocd": "openocd", "pyocd_python": "python3"}}, handle)
        self.local = os.path.join(self.directory, lab_file.LOCAL_NAME)
        environment = unittest.mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(lab_file.ENVIRONMENT, None)  # support.py turns the local file off for this suite; here it is the subject

    def write_local(self, content):
        with open(self.local, "w", encoding="utf-8") as handle:
            handle.write(content if isinstance(content, str) else json.dumps(content))

    def test_without_a_local_file_a_lab_is_its_file(self):
        self.assertEqual(lab_file.load(self.lab)["boards"][0]["serial"], "000000000000000000000563")
        self.assertEqual(lab_file.files(self.lab), [self.lab])

    def test_local_values_lie_over_the_boards_of_the_same_name(self):
        self.write_local({"description": "this lab",
                          "boards": {"h563": {"serial": "REAL", "console": "/dev/ttyACM7"}, "c6": {"mac": "cc:ba:97:12:34:56"}, "elsewhere": {"serial": "X"}},
                          "tools": {"openocd": "/opt/openocd/bin/openocd"}})
        lab = lab_file.load(self.lab)
        boards = {entry["name"]: entry for entry in lab["boards"]}
        self.assertEqual((boards["h563"]["serial"], boards["h563"]["console"], boards["h563"]["ip"]), ("REAL", "/dev/ttyACM7", "10.0.0.1"))
        self.assertEqual(boards["c6"]["mac"], "cc:ba:97:12:34:56")
        self.assertEqual(sorted(boards), ["c6", "h563"])  # a board that the lab file does not have is not added
        self.assertEqual(lab["tools"], {"openocd": "/opt/openocd/bin/openocd", "pyocd_python": "python3"})
        self.assertEqual(lab_file.files(self.lab), [self.lab, self.local])  # what a dashboard watches to read the lab again
        with open(self.lab, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["boards"][0]["serial"], "000000000000000000000563")  # the lab file is not written

    def test_the_environment_names_another_file_or_none(self):
        self.write_local({"boards": {"h563": {"serial": "REAL"}}})
        other = os.path.join(self.directory, "other.json")
        with open(other, "w", encoding="utf-8") as handle:
            json.dump({"boards": {"h563": {"serial": "OTHER"}}}, handle)
        os.environ[lab_file.ENVIRONMENT] = other
        self.assertEqual(lab_file.load(self.lab)["boards"][0]["serial"], "OTHER")
        os.environ[lab_file.ENVIRONMENT] = ""  # as the tests set it
        self.assertEqual(lab_file.load(self.lab)["boards"][0]["serial"], "000000000000000000000563")
        self.assertEqual(lab_file.files(self.lab), [self.lab])

    def test_a_local_file_that_is_not_valid_is_named(self):
        for content, said in (("{", "lab.local.json"), ([1], "an object"), ({"boards": [{"name": "h563"}]}, "not a list"),
                              ({"boards": {"h563": "REAL"}}, "board name -> fields"), ({"tools": []}, "tool name -> path"),
                              ({"board": {}}, "unknown entry board")):
            with self.subTest(said):
                self.write_local(content)
                with self.assertRaisesRegex(ValueError, said):
                    lab_file.load(self.lab)

    def test_a_tool_reads_the_lab_with_its_local_values(self):
        self.write_local({"boards": {"h563": {"ip": "10.0.0.9"}}})
        self.assertEqual(net_addresses.lab_addresses(self.lab), {"10.0.0.9": "nucleo-h563zi", "10.0.0.2": "codecell-c6"})

    def test_the_example_of_this_directory(self):
        # lab.local.json.example names the fields of the shipped lab files that identify hardware, with
        # the placeholders those files carry: copied to lab.local.json it changes nothing yet.
        example = lab_file.read_local(os.path.join(support.EXAMPLE_DIR, "lab.local.json.example"))
        names = set()
        for name in ("lab_5boards.json", "lab_mixed.json"):
            lab = load_lab(name)
            names.update(board["name"] for board in lab["boards"])
            self.assertEqual(lab_file.apply(copy.deepcopy(lab), example), lab, name)
        self.assertLessEqual(set(example["boards"]), names)
        fields = {field for values in example["boards"].values() for field in values}
        self.assertEqual(fields, {"serial", "console", "mac", "usb_path"})


if __name__ == "__main__":
    unittest.main()
