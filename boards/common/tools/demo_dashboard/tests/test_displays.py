"""What the displays of the network show, as the tools on the PC read and write it (boards/common/tools/net_status.py):
the line of a result and the rows a display makes of results. The firmware has the same in C
(boards/common/firmware/edgeist_results.c, tests/test_display_results.cpp); the lines and rows here are those of that test.
"""

import os
import socket
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import net_status  # noqa: E402


class Results(unittest.TestCase):
    def test_a_result_is_a_line_of_text(self):
        self.assertEqual(net_status.result_line("Kippen", 93), "class\t\tKippen\t93")
        self.assertEqual(net_status.result_line("Schütteln", 100, "c6"), "class\tc6\tSchütteln\t100")
        self.assertEqual(net_status.result_line("Ruhe", 250, "c6"), "class\tc6\tRuhe\t100")
        self.assertEqual(net_status.result_line("Ruhe", -3), "class\t\tRuhe\t0")
        self.assertEqual(net_status.parse_result("class\tpsoc\tSchütteln\t7"), {"stream": "psoc", "label": "Schütteln", "per_cent": 7})
        self.assertEqual(net_status.parse_result("class\t\tRuhe\t0\r\n"), {"stream": "", "label": "Ruhe", "per_cent": 0})
        for line in ("Sensoren: Kippen 93 %", "Adresse 10.42.1.24 (DHCP)", "class", "class\t", "class\tc6\tKippen", "class\tc6\t\t93", "class\tc6\tKippen\t",
                     "class\tc6\tKippen\t101", "class\tc6\tKippen\t9x", "class\tc6\tKippen\t-1", "Class\tc6\tKippen\t93", " class\tc6\tKippen\t93",
                     "class\ta_stream_name_that_is_too_long\tKippen\t93", "class\tc6\tKippen\t²", ""):
            self.assertIsNone(net_status.parse_result(line), line)

    def test_names_that_are_too_long_are_cut_between_characters(self):
        line = net_status.result_line("Ein sehr langer Klassenname mit Ümläuten", 50, "a-stream-name-far-too-long")
        self.assertEqual(net_status.parse_result(line), {"stream": "a-stream-na", "label": "Ein sehr langer Klassenname", "per_cent": 50})
        self.assertEqual(net_status.parse_result(net_status.result_line("Ä" * 14, 50))["label"], "Ä" * 13)  # 27 bytes hold 13 of them
        self.assertEqual(net_status.parse_result(net_status.result_line("x\ny", 1, "a\tb")), {"stream": "a b", "label": "x y", "per_cent": 1})

    def test_the_rows_of_a_display(self):
        one = {"stream": "", "label": "Kippen", "per_cent": 93}
        self.assertEqual(net_status.display_rows([]), [])
        self.assertEqual(net_status.display_rows([one]), ["Kippen", "93 %"])
        self.assertEqual(net_status.display_rows([{"stream": "c6", "label": "Kippen", "per_cent": 93}]), ["c6: Kippen 93 %"])
        self.assertEqual(net_status.display_rows([{"stream": "c6", "label": "Schütteln", "per_cent": 71}, {"stream": "psoc", "label": "Ruhe", "per_cent": 99}]),
                         ["c6: Schütteln 71 %", "psoc: Ruhe 99 %"])
        self.assertEqual(net_status.display_rows([one, {"stream": "", "label": "Katze", "per_cent": 80}]), ["Kippen 93 %", "Katze 80 %"])
        self.assertEqual(len(net_status.display_rows([one] * 6)), 4)  # a display has four rows for results

    def test_a_result_and_a_status_line_on_the_wire(self):
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addCleanup(receiver.close)
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(2.0)
        port = receiver.getsockname()[1]
        self.assertTrue(net_status.send_result("Kippen", 93, "c6", to="127.0.0.1", port=port))
        self.assertEqual(receiver.recv(256), "class\tc6\tKippen\t93".encode())
        self.assertTrue(net_status.send_status("Test 3/6: läuft", to="127.0.0.1", port=port))
        self.assertEqual(receiver.recv(256).decode(), "Test 3/6: läuft")
        self.assertTrue(net_status.send_status("x" * 300, to="127.0.0.1", port=port))
        self.assertEqual(len(receiver.recv(512)), net_status.MAX_BYTES)


if __name__ == "__main__":
    unittest.main()
