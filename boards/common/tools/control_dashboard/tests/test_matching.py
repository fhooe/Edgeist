"""Which announcement belongs to which board of the lab files, also for two boards of the same kind.

    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s boards/common/tools/control_dashboard/tests -v
"""

from __future__ import annotations

import os
import tempfile
import unittest

import helpers  # noqa: F401  (paths; sys.path)

import control_dashboard  # noqa: E402

NOW = 1000.0


def announcement(board: str, ip: str, mac: str, seen: float = NOW - 1) -> dict:
    return {"board": board, "ip": ip, "mac": mac, "via": "dhcp", "link": "ethernet", "uptime": "40", "last_seen": seen, "count": 3}


def entry(name: str, kind: str, ip: str, **extra) -> dict:
    return {"name": name, "board": kind, "ip": ip, "flash": "openocd-stlink-dap", "serial": f"SERIAL-{name}", **extra}


class Matching(unittest.TestCase):
    def match(self, entries, announced, usb=()):
        return control_dashboard.match_boards(entries, announced, list(usb), [], NOW)

    def test_two_boards_of_one_kind_are_not_guessed(self) -> None:
        seen = self.match([entry("h563a", "nucleo-h563zi", "10.42.1.240"), entry("h563b", "nucleo-h563zi", "10.42.1.245")],
                          [announcement("NUCLEO-H563ZI", "10.42.1.23", "02:ed:00:00:00:01", NOW - 3), announcement("NUCLEO-H563ZI", "10.42.1.31", "02:ed:00:00:00:02")])
        self.assertFalse(seen["h563a"]["online"] or seen["h563b"]["online"])
        self.assertTrue(seen["h563a"]["ambiguous"] and seen["h563b"]["ambiguous"])
        others = {name: state for name, state in seen.items() if name not in ("h563a", "h563b")}
        self.assertEqual(sorted(state["ip"] for state in others.values()), ["10.42.1.23", "10.42.1.31"])  # both listed, none lost
        self.assertTrue(all(state["ambiguous"] for state in others.values()))

    def test_by_mac(self) -> None:
        seen = self.match([entry("h563a", "nucleo-h563zi", "10.42.1.240", mac="02:ED:00:00:00:01"), entry("h563b", "nucleo-h563zi", "10.42.1.245", mac="02:ed:00:00:00:02")],
                          [announcement("NUCLEO-H563ZI", "10.42.1.23", "02:ed:00:00:00:01", NOW - 3), announcement("NUCLEO-H563ZI", "10.42.1.31", "02:ed:00:00:00:02")])
        self.assertEqual((seen["h563a"]["ip"], seen["h563b"]["ip"]), ("10.42.1.23", "10.42.1.31"))
        self.assertTrue(seen["h563a"]["online"] and seen["h563b"]["online"])
        self.assertEqual(len(seen), 2)

    def test_an_esp_board_by_the_base_mac_esptool_shows(self) -> None:
        # esptool read-mac shows the base MAC; an ESP32 announces its station MAC (the same) in the WLAN and
        # base + 3 over Ethernet; the C6's esptool shows an EUI-64. Another chip's MACs are four apart.
        esp = {"flash": "esp-idf", "serial": None}
        thing = entry("thingplus", "esp32-thing-plus", "192.168.178.206", mac="B8-D6-1A-00-00-0C", **esp)
        bridge_side = entry("poe", "esp32-thing-plus", "192.168.178.250", mac="4c:11:ae:00:00:10", **esp)
        c6 = entry("c6", "codecell-c6", "192.168.178.209", mac="cc:ba:97:ff:fe:00:00:c6", **esp)
        seen = self.match([thing, bridge_side, c6],
                          [announcement("ESP32-THING-PLUS", "10.106.159.218", "b8:d6:1a:00:00:0c"),
                           announcement("ESP32-THING-PLUS", "10.42.1.48", "4c:11:ae:00:00:13"),
                           announcement("CODECELL-C6", "10.106.159.30", "cc:ba:97:00:00:c6")])
        self.assertEqual((seen["thingplus"]["ip"], seen["poe"]["ip"], seen["c6"]["ip"]), ("10.106.159.218", "10.42.1.48", "10.106.159.30"))
        self.assertFalse(control_dashboard.same_board_mac(thing, "b8:d6:1a:00:00:10"))  # the next chip's base
        self.assertFalse(control_dashboard.same_board_mac(thing, "b8:d6:1a:00:00:0b"))
        # Boards that are not ESP boards: the MAC itself only.
        self.assertTrue(control_dashboard.same_board_mac(entry("h563", "nucleo-h563zi", "", mac="02:ED:00:00:56:34"), "02:ed:00:00:56:34"))
        self.assertFalse(control_dashboard.same_board_mac(entry("h563", "nucleo-h563zi", "", mac="02:ed:00:00:56:34"), "02:ed:00:00:56:35"))
        self.assertIsNone(control_dashboard.mac_number("not a mac"))

    def test_an_older_announcement_of_the_same_board_is_no_second_board(self) -> None:
        # After a run the board announced its node from the static address of the lab file; now its default
        # firmware announces from DHCP, with the same MAC: one board, shown with its newest announcement.
        seen = self.match([entry("mcxn", "frdm-mcxn947", "10.42.1.243")],
                          [announcement("FRDM-MCXN947", "10.42.1.243", "02:ed:00:00:94:01", NOW - 600),
                           announcement("FRDM-MCXN947", "10.42.1.25", "02:ED:00:00:94:01")])
        self.assertEqual(list(seen), ["mcxn"])
        self.assertEqual(seen["mcxn"]["ip"], "10.42.1.25")
        self.assertTrue(seen["mcxn"]["online"])
        # During a run the node's announcement is the newest one.
        seen = self.match([entry("mcxn", "frdm-mcxn947", "10.42.1.243")],
                          [announcement("FRDM-MCXN947", "10.42.1.243", "02:ed:00:00:94:01"),
                           announcement("FRDM-MCXN947", "10.42.1.25", "02:ed:00:00:94:01", NOW - 600)])
        self.assertEqual((list(seen), seen["mcxn"]["ip"]), (["mcxn"], "10.42.1.243"))
        # Seen on 2026-11-23: the FRDM-MCXN947's node firmware announced another MAC than its default firmware.
        # The only board of its kind still shows its newest announcement, and the old one is no second board.
        seen = self.match([entry("mcxn", "frdm-mcxn947", "10.42.1.243"), entry("h563", "nucleo-h563zi", "10.42.1.240")],
                          [announcement("FRDM-MCXN947", "10.42.1.243", "02:ed:00:00:94:02", NOW - 600),
                           announcement("FRDM-MCXN947", "10.42.1.25", "02:ed:00:00:94:01"),
                           announcement("NUCLEO-H563ZI", "10.42.1.23", "02:ed:00:00:56:34")])
        self.assertEqual(sorted(seen), ["h563", "mcxn"])
        self.assertEqual((seen["mcxn"]["ip"], seen["mcxn"]["online"]), ("10.42.1.25", True))

    def test_on_usb_by_the_usb_socket_when_the_lab_names_it(self) -> None:
        # Two CH340 (ESP32 Thing Plus and the lab's ESP32-POE-ISO bridge) share one by-id name: "usb_path" names the socket.
        with tempfile.TemporaryDirectory() as folder:
            shared = os.path.join(folder, "usb-1a86_USB_Serial-if00-port0")
            socket_path = os.path.join(folder, "pci-0000:07:00.3-usb-0:1.3.3.2:1.0-port0")
            open(shared, "w").close()  # the by-id name exists: the bridge is plugged in
            thing = entry("thingplus", "esp32-thing-plus", "10.42.1.246", flash="esp-idf", serial=None, console=shared,
                          usb_path=socket_path, mac="b8:d6:1a:00:00:0c")
            self.assertFalse(self.match([thing], [])["thingplus"]["usb"])  # not its socket
            open(socket_path, "w").close()
            self.assertTrue(self.match([thing], [])["thingplus"]["usb"])

    def test_by_the_static_address_of_a_node(self) -> None:
        seen = self.match([entry("h563a", "nucleo-h563zi", "10.42.1.240"), entry("h563b", "nucleo-h563zi", "10.42.1.245")],
                          [announcement("NUCLEO-H563ZI", "10.42.1.245", "02:ed:00:00:00:02"), announcement("NUCLEO-H563ZI", "10.42.1.240", "02:ed:00:00:00:01")])
        self.assertEqual((seen["h563a"]["ip"], seen["h563b"]["ip"]), ("10.42.1.240", "10.42.1.245"))

    def test_one_board_of_a_kind_takes_the_newest_and_hides_no_other(self) -> None:
        seen = self.match([entry("h563", "nucleo-h563zi", "10.42.1.240"), entry("f767", "nucleo-f767zi", "10.42.1.241")],
                          [announcement("NUCLEO-H563ZI", "10.42.1.23", "02:ed:00:00:00:01", NOW - 4), announcement("NUCLEO-H563ZI", "10.42.1.31", "02:ed:00:00:00:02"),
                           announcement("NUCLEO-F767ZI", "10.42.1.24", "02:ed:00:00:00:03", NOW - 30)])
        self.assertEqual(seen["h563"]["ip"], "10.42.1.31")
        self.assertEqual(seen["f767"]["ip"], "10.42.1.24")
        self.assertFalse(seen["f767"]["online"])  # its last announcement is 30 s old
        extra = [state for name, state in seen.items() if name not in ("h563", "f767")]
        self.assertEqual([state["ip"] for state in extra], ["10.42.1.23"])
        self.assertFalse(extra[0]["ambiguous"])

    def test_usb_by_serial_whatever_the_kind(self) -> None:
        seen = self.match([entry("h563a", "nucleo-h563zi", "10.42.1.240"), entry("h563b", "nucleo-h563zi", "10.42.1.245")], [],
                          usb=[{"serial": "SERIAL-h563b"}])
        self.assertEqual((seen["h563a"]["usb"], seen["h563b"]["usb"]), (False, True))


if __name__ == "__main__":
    unittest.main()
