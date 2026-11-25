"""Talking to the boards: their answers, the weights of the nodes, the steps of a teaching session.

Against stand-in boards on the loopback interface (helpers.FakeNode); the firmware itself is tested on the boards.
"""

import time
import unittest
import zlib

import helpers
import link
from helpers import FakeNode


def connect_to(*nodes):
    """A `connect` for collect_weights() and Session that finds the stand-in boards by the address the test gave them."""
    ports = {f"node{index}": node.port for index, node in enumerate(nodes)}

    def connect(address):
        return link.Link("127.0.0.1", ports[address], wait=0.5, tries=2)

    return connect


def wait_until(condition, seconds=6.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


class Answers(unittest.TestCase):
    def test_what_a_head_says_of_itself(self):
        line = ("info board=NUCLEO-F767ZI role=head node=0/3 layers=0-1 model=1afd1a12 trainable=1036 own=832 crc=94c685c4 generation=3 persistent=1 "
                "capacity=262064 training=1 channels=c6.0:?,c6.1:?,psoc.0:?,psoc.1:? rate=25 steps=25 hop=12 classes=3 updates=18 input=statistics "
                "rehearsal=32 kept=32,32,14 fusion=separate streams=c6:2,psoc:2 sources=c6:2:alive,psoc:2:silent cluster=up labels=Ruhe,Kippen,Zwei_Worte")
        info = link.parse_info(line)
        self.assertEqual((info["board"], info["role"], info["node"], info["nodes"], info["first"], info["last"]), ("NUCLEO-F767ZI", "head", 0, 3, 0, 1))
        self.assertEqual((info["model"], info["trainable"], info["own"], info["crc"], info["generation"], info["capacity"]),
                         ("1afd1a12", 1036, 832, "94c685c4", 3, 262064))
        self.assertTrue(info["persistent"] and info["training"])
        self.assertEqual(info["labels"], ["Ruhe", "Kippen", "Zwei Worte"])
        self.assertEqual(info["kept"], [32, 32, 14])
        self.assertEqual(info["streams"], [{"name": "c6", "channels": 2}, {"name": "psoc", "channels": 2}])
        self.assertEqual(info["sources"][1], {"name": "psoc", "channels": 2, "state": "silent"})
        self.assertEqual((info["fusion"], info["cluster"], info["input"], info["steps"], info["hop"]), ("separate", "up", "statistics", 25, 12))

    def test_what_a_worker_and_a_source_say(self):
        worker = link.parse_info("info board=NUCLEO-H563ZI role=worker node=1/3 layers=1-2 model=1afd1a12 trainable=1036 own=0 crc=00000000 generation=3 "
                                 "persistent=0 capacity=65456 training=1")
        self.assertEqual((worker["role"], worker["node"], worker["first"], worker["last"], worker["own"]), ("worker", 1, 1, 2, 0))
        self.assertFalse(worker["persistent"])
        self.assertNotIn("classes", worker)
        source = link.parse_info("info board=CODECELL-C6 role=source name=c6 channels=accel_x:m/s2,gyro_z:rad/s rate=25 target=10.42.1.241:7014 sent=729 "
                                 "failed=124 read_errors=0")
        self.assertEqual((source["role"], source["name"], source["channels"], source["target"], source["sent"], source["failed"]),
                         ("source", "c6", ["accel_x", "gyro_z"], "10.42.1.241:7014", 729, 124))
        # The firmware of the showcase before the roles: no role, no node.
        old = link.parse_info("info board=CODECELL-C6 channels=accel_x:m/s2 rate=25 steps=25 hop=12 classes=3 generation=1 updates=0 training=1 input=statistics rehearsal=32")
        self.assertEqual((old["role"], old["node"], old["nodes"], old["classes"], old["labels"]), ("alone", 0, 1, 3, ["Klasse 0", "Klasse 1", "Klasse 2"]))
        for line in (None, "", "ok watch on", "error unknown command"):
            self.assertIsNone(link.parse_info(line))

    def test_the_lines_of_the_stream(self):
        prediction = link.parse_prediction("pred class=1 p=0.861 scores=0.078,0.861,0.062 window=37 us=6449 stream=psoc label=1")
        self.assertEqual(prediction, {"class": 1, "p": 0.861, "scores": [0.078, 0.861, 0.062], "stream": "psoc", "window": 37, "us": 6449, "label": 1})
        plain = link.parse_prediction("pred class=0 p=0.448 scores=0.448,0.314,0.238 window=27 us=1018")
        self.assertEqual((plain["stream"], plain["label"]), ("", None))
        self.assertEqual(link.parse_training("train class=1 loss=0.331 windows=5 updates=2"), {"class": 1, "loss": 0.331, "windows": 5, "updates": 2})
        for line in ("pred", "pred class=x p=1", "train class=1", "s 123 0.1 0.2"):
            self.assertIsNone(link.parse_prediction(line))
            self.assertIsNone(link.parse_training(line))
        sources = link.parse_sources("sources strangers=0 local:8:sensors:read_errors=0 psoc:6:alive:received=258:lost=0:late=0:repeated=1:skipped=0:mismatched=0")
        self.assertEqual(sources[0], {"name": "local", "channels": 8, "state": "sensors", "read_errors": 0})
        self.assertEqual((sources[1]["name"], sources[1]["state"], sources[1]["received"], sources[1]["repeated"]), ("psoc", "alive", 258, 1))


class Port(unittest.TestCase):
    def setUp(self):
        self.node = FakeNode()
        self.link = link.Link("127.0.0.1", self.node.port, wait=0.5, tries=2)

    def tearDown(self):
        self.link.close()
        self.node.close()

    def test_commands_and_their_answers(self):
        info = self.link.info()
        self.assertEqual((info["role"], info["classes"], info["labels"]), ("alone", 3, ["Ruhe", "Kippen", "Schütteln"]))
        self.assertEqual(self.link.ok("label 1"), "ok label 1 (Kippen)")
        with self.assertRaisesRegex(link.LinkError, "label needs a class"):
            self.link.ok("label 7")
        self.assertTrue(self.link.command("sources").startswith("sources "))
        self.assertTrue(self.link.command("nonsense").startswith("error unknown command"))

    def test_the_stream_does_not_hide_an_answer(self):
        self.link.ok("watch on")
        self.link.ok("label 2")
        self.assertTrue(wait_until(lambda: self.node.windows > 10))
        info = self.link.info()  # among pred and train lines
        self.assertEqual(info["role"], "alone")
        lines = self.link.take()
        self.assertTrue(any(line.startswith("pred ") and "label=2" in line for line in lines))
        self.assertTrue(any(line.startswith("train class=2") for line in lines))
        self.link.ok("label off")
        self.link.ok("watch off")
        self.link.take()
        time.sleep(0.1)
        self.assertEqual(self.link.take(), [])

    def test_a_board_that_does_not_answer(self):
        self.node.silent = True
        started = time.monotonic()
        with self.assertRaisesRegex(link.LinkError, "no answer from 127.0.0.1"):
            self.link.info(wait=0.1, tries=2)
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertEqual(self.node.commands, [])
        self.node.silent = False
        self.assertEqual(self.link.info()["role"], "alone")  # a lost datagram: asked again

    def test_weights_in_chunks(self):
        self.assertEqual(self.link.weights(0, 1024), self.node.factory)
        self.assertEqual(self.link.weights(1000, 24), self.node.factory[1000:])
        self.assertEqual([command for command in self.node.commands if command.startswith("weights")],
                         ["weights 0 448", "weights 448 448", "weights 896 128", "weights 1000 24"])
        with self.assertRaises(link.LinkError):
            self.link.weights(1000, 100)  # beyond the image: the board says error


class Weights(unittest.TestCase):
    """One model over three nodes: blocks of layer 0 on node 0, none on node 1 (a ReLU), layer 2 on node 2."""

    BLOCKS = [{"layer": 0, "offset": 0, "bytes": 600}, {"layer": 0, "offset": 600, "bytes": 40}, {"layer": 2, "offset": 640, "bytes": 380}, {"layer": 2, "offset": 1020, "bytes": 4}]

    def setUp(self):
        self.factory = bytes(range(256)) * 4
        self.nodes = [FakeNode("head", 0, 3, 0, 1, blocks=[(0, 600), (600, 40)]), FakeNode("worker", 1, 3, 1, 2, blocks=[]),
                      FakeNode("worker", 2, 3, 2, 4, blocks=[(640, 380), (1020, 4)])]
        self.profile_nodes = [{"board": f"board{index}", "address": f"node{index}", "first": node.first, "last": node.last} for index, node in enumerate(self.nodes)]

    def tearDown(self):
        for node in self.nodes:
            node.close()

    def test_every_node_gives_what_it_trains(self):
        # Each node trained its own layers; what it holds of the others' is stale and must not be taken.
        self.nodes[0].weights[0:640] = b"\x11" * 640
        self.nodes[0].weights[640:] = b"\xEE" * 384  # stale copy of node 2's layers
        self.nodes[2].weights[640:1024] = b"\x22" * 384
        self.nodes[2].weights[0:640] = b"\xEE" * 640
        self.nodes[2].generation = 4
        result = link.collect_weights(self.profile_nodes, self.BLOCKS, self.factory, connect_to(*self.nodes))
        self.assertEqual(result["image"], b"\x11" * 640 + b"\x22" * 384)
        self.assertEqual([(node["board"], node["bytes"], node["generation"]) for node in result["nodes"]], [("board0", 640, 0), ("board1", 0, 0), ("board2", 384, 4)])
        self.assertEqual(result["nodes"][0]["crc"], f"{zlib.crc32(b'\x11' * 640) & 0xFFFFFFFF:08x}")
        self.assertEqual(result["nodes"][1]["crc"], "00000000")
        self.assertEqual([block["layer"] for block in result["nodes"][2]["blocks"]], [2, 2])

    def test_untrained_nodes_give_the_factory_weights(self):
        result = link.collect_weights(self.profile_nodes, self.BLOCKS, self.factory, connect_to(*self.nodes))
        self.assertEqual(result["image"], self.factory)

    def test_a_node_of_another_profile_is_refused(self):
        self.nodes[2].first = 3  # runs other layers than the profile gives it
        with self.assertRaisesRegex(link.LinkError, "board2.*deploy the profile first"):
            link.collect_weights(self.profile_nodes, self.BLOCKS, self.factory, connect_to(*self.nodes))
        self.nodes[2].first = 2
        with self.assertRaisesRegex(link.LinkError, "trainable image of 1024 bytes"):
            link.collect_weights(self.profile_nodes, self.BLOCKS, self.factory + b"more", connect_to(*self.nodes))
        self.nodes[1].role = "source"
        with self.assertRaisesRegex(link.LinkError, "board1"):
            link.collect_weights(self.profile_nodes, self.BLOCKS, self.factory, connect_to(*self.nodes))

    def test_weights_that_change_while_they_are_read(self):
        self.nodes[0].changing = True  # the board is being taught
        with self.assertRaisesRegex(link.LinkError, "changed its weights while they were read"):
            link.collect_weights(self.profile_nodes, self.BLOCKS, self.factory, connect_to(*self.nodes))

    def test_a_node_that_is_gone(self):
        self.nodes[1].silent = True
        with self.assertRaisesRegex(link.LinkError, "no answer"):
            link.collect_weights(self.profile_nodes, self.BLOCKS, self.factory, connect_to(*self.nodes))


class Teaching(unittest.TestCase):
    def setUp(self):
        self.node = FakeNode()
        self.status = []
        self.session = link.Session("node0", ["Ruhe", "Kippen", "Schütteln"], status=self.status.append, connect=connect_to(self.node))
        self.assertTrue(wait_until(lambda: self.session.state()["info"] is not None))

    def tearDown(self):
        self.session.close()
        self.node.close()

    def done(self, seconds=10.0):
        self.assertTrue(wait_until(lambda: not self.session.state()["busy"], seconds), "the steps did not end")
        return [result for result in self.session.state()["results"] if result["kind"] != "countdown"]

    def test_what_the_head_recognises(self):
        self.assertTrue(wait_until(lambda: "all" in self.session.state()["streams"]))
        state = self.session.state()
        self.assertEqual((state["info"]["role"], state["error"], state["busy"]), ("alone", None, False))
        self.assertEqual(state["sources"][0]["name"], "c6")
        stream = state["streams"]["all"]
        self.assertEqual((stream["class"], stream["p"], stream["label"]), (0, 0.8, None))
        self.assertEqual(len(stream["scores"]), 3)
        self.assertIn("watch on", self.node.commands)

    def test_a_class_is_taught_for_its_time(self):
        self.session.queue([{"kind": "countdown", "class": 1, "seconds": 0.2}, {"kind": "teach", "class": 1, "seconds": 0.6}])
        self.assertTrue(wait_until(lambda: (self.session.state()["step"] or {}).get("kind") == "teach"))
        step = self.session.state()["step"]
        self.assertEqual((step["name"], step["class"]), ("Kippen", 1))
        self.assertLessEqual(step["remaining"], 0.6)
        result = self.done()[-1]
        self.assertEqual((result["kind"], result["name"]), ("teach", "Kippen"))
        self.assertGreater(result["windows"], 5)
        self.assertGreater(result["losses"][0], result["losses"][-1])
        commands = [command for command in self.node.commands if command.startswith("label")]
        self.assertEqual(commands, ["label 1", "label off"])
        self.assertEqual(self.status, ["Gleich: Kippen", "Anlernen: Kippen"])
        self.assertIsNone(self.node.label)
        self.assertGreater(len(self.session.state()["losses"]), 0)

    def test_a_class_is_checked(self):
        self.node.kept = [0, 8, 0]  # it was taught "Kippen": that is what it sees
        self.session.queue([{"kind": "check", "class": 1, "seconds": 0.5}, {"kind": "check", "class": 2, "seconds": 0.5}])
        results = self.done()
        self.assertEqual([(result["name"], result["right"] == result["windows"], result["right"]) for result in results][1][1:], (False, 0))
        self.assertEqual(results[0]["right"], results[0]["windows"])
        self.assertGreater(results[0]["windows"], 2)
        self.assertEqual(self.status, ["Prüfen: Kippen", "Prüfen: Schütteln"])

    def test_one_stream_of_several(self):
        self.session.close()
        self.node.close()
        self.node = FakeNode(role="head", nodes=2, streams=(("c6", 6), ("psoc", 6)))
        self.session = link.Session("node0", ["Ruhe", "Kippen", "Schütteln"], status=self.status.append, connect=connect_to(self.node))
        self.assertTrue(wait_until(lambda: len(self.session.state()["streams"]) == 2))
        self.session.queue([{"kind": "teach", "class": 2, "seconds": 0.4, "stream": "psoc"}, {"kind": "check", "class": 2, "seconds": 0.4}])
        results = self.done()
        self.assertIn("label 2 psoc", self.node.commands)
        self.assertEqual(results[0]["stream"], "psoc")
        self.assertEqual(sorted(results[1]["streams"]), ["c6", "psoc"])
        self.assertEqual(results[1]["windows"], sum(tally["windows"] for tally in results[1]["streams"].values()))

    def test_a_whole_session(self):
        steps = link.guided_steps(["Ruhe", "Kippen", "Schütteln"], teach=0.3, check=0.3, countdown=0.1)
        self.assertEqual([step["kind"] for step in steps], ["countdown", "teach"] * 3 + ["countdown", "check"] * 3 + ["save"])
        self.assertEqual(len(link.guided_steps(["a", "b"], 1, 1, 0, save=False)), 4)
        self.session.queue(steps)
        results = self.done(20.0)
        self.assertEqual([result["kind"] for result in results], ["teach"] * 3 + ["check"] * 3 + ["save"])
        self.assertEqual(results[-1]["answer"], "ok saved generation 1")
        self.assertEqual(self.node.generation, 1)
        self.assertEqual(self.status[-1], "Gespeichert")
        self.assertTrue(wait_until(lambda: self.session.state()["info"]["generation"] == 1))

    def test_a_board_that_cannot_keep_the_weights(self):
        self.node.persistent = False
        self.session.queue([{"kind": "save", "seconds": 0}])
        result = self.done()[-1]
        self.assertTrue(result["answer"].startswith("error a node of the cluster cannot keep the weights"))
        self.assertEqual(self.status, ["Nicht gespeichert"])
        self.session.queue([{"kind": "forget", "seconds": 0}])
        self.assertEqual(self.done()[-1]["answer"], "ok factory weights")

    def test_steps_can_be_stopped(self):
        self.session.queue([{"kind": "teach", "class": 0, "seconds": 30}, {"kind": "teach", "class": 1, "seconds": 30}])
        self.assertTrue(wait_until(lambda: self.node.label == 0))
        self.session.stop_steps()
        results = self.done()
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]["stopped"])
        self.assertIsNone(self.node.label)  # the board was told `label off`

    def test_a_head_that_goes_away_and_comes_back(self):
        self.session.queue([{"kind": "teach", "class": 0, "seconds": 30}])
        self.assertTrue(wait_until(lambda: self.node.label == 0))
        self.node.silent = True
        self.assertTrue(wait_until(lambda: self.session.state()["error"] is not None, 12.0))
        state = self.session.state()
        self.assertFalse(state["busy"])
        self.assertIn("did not answer", state["results"][-1]["failed"])
        self.node.silent = False
        self.node.watch = False  # it was reset
        self.assertTrue(wait_until(lambda: self.session.state()["error"] is None, 8.0))
        self.assertTrue(wait_until(lambda: self.node.watch, 4.0))  # the session asks for its stream again

    def test_a_command_between_the_steps(self):
        self.assertEqual(self.session.request("label off"), {"answer": "ok label off"})
        self.assertTrue(self.session.request("nonsense")["answer"].startswith("error"))


if __name__ == "__main__":
    unittest.main()
