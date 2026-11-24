#!/usr/bin/env python3
"""Flash, reset or unlock the FRDM-MCXN947 with pyOCD, around four problems found on the board.

    mcxn_flash.py flash <firmware.elf>   unlock, program without any reset, then pulse nRESET
    mcxn_flash.py reset                  pulse nRESET (hardware reset through the MCU-Link)
    mcxn_flash.py unlock                 only open a debug session (then pyocd commander works)

Needs pyOCD (tested with 0.39) and the pack NXP.MCXN947_DFP (``pyocd pack install mcxn947vdf``).
Run it with the Python interpreter that has pyOCD installed (for a pipx install:
``~/.local/share/pipx/venvs/pyocd/bin/python``).

1. Debug access is closed after a normal boot: memory accesses through the MEM-AP end in FAULT,
   and so does ``pyocd flash``. The boot ROM opens it on request through the debug mailbox
   (access port 2): RESYNCH + chip reset, then the command "start debug session" (7). This is
   the ``EnableDebugMailbox`` sequence of the NXP pack, which pyOCD does not run by itself here.
2. The pack's ``ResetSystem`` sequence fails with FAULT on this board, and pyOCD's flash loader
   runs a system reset before it programs. After that reset the old firmware runs and access is
   closed again, so the loader is patched to program without the reset (the core is already
   halted by the debug session).
3. Firmware that faults right after reset makes the chip unreachable even under reset. Then start
   the chip in ISP mode (USB off, hold ISP = SW3, USB on, release) and run ``flash`` again.
4. After power-on (USB plugged in, also into ISP mode) the debug port of the MCXN947 is in JTAG
   mode: every SWD access, even the DPIDR read, gets no ACK until the SWJ switch sequence (line
   reset, JTAG-to-SWD, line reset). The raw probe connection of ``unlock`` does not send it by
   itself (a pyOCD session does), so ``unlock`` sends it before every DPIDR read. Without it the
   script worked only while an earlier session had left the port in SWD mode (found on the
   board, 2026-11-20: no ACK at 10 kHz to 1 MHz; DPIDR 0x6ba02477 right after the sequence).
"""
import os
import sys
import time

from pyocd.core.helpers import ConnectHelper
from pyocd.flash.file_programmer import FileProgrammer
from pyocd.flash.flash import Flash
from pyocd.probe.debug_probe import DebugProbe
from pyocd.probe.swj import SWJSequenceSender

DM_AP = 2  # NXP debug mailbox access port


def _probe_id():
    """The MCU-Link of the board: MCXN_PROBE if set, otherwise the only NXP probe connected (other
    probes, such as the ST-LINKs of other boards, may be connected at the same time)."""
    if os.environ.get("MCXN_PROBE"):
        return os.environ["MCXN_PROBE"]
    from pyocd.probe.aggregator import DebugProbeAggregator
    probes = [p for p in DebugProbeAggregator.get_all_connected_probes()
              if "MCU-LINK" in p.product_name.upper() or "NXP" in p.vendor_name.upper()]
    if len(probes) != 1:
        sys.exit(f"found {len(probes)} MCU-Link probes; set MCXN_PROBE to the unique ID of the right one")
    return probes[0].unique_id


def _raw_session():
    return ConnectHelper.session_with_chosen_probe(unique_id=_probe_id(),
        target_override="cortex_m", auto_open=False, options={"pack.debug_sequences.enable": False})


def unlock() -> None:
    """Asks the boot ROM for a debug session through the debug mailbox."""
    probe = _raw_session().probe
    probe.open()
    probe.connect(DebugProbe.Protocol.SWD)
    swj = SWJSequenceSender(probe, False)

    def recover():
        for _ in range(50):
            try:
                # Select SWD (problem 4 above): after power-on the port is in JTAG mode. The
                # sequence also does no harm when the port is in SWD mode already.
                swj.select_protocol(DebugProbe.Protocol.SWD)
                # After a line reset the debug port answers nothing but a DPIDR read (ADIv5);
                # without it every access had no ACK (found on the board, 2026-11-19).
                probe.read_dp(0x0)
                probe.write_dp(0x0, 0x1E)  # ABORT: clear the sticky error flags
                probe.write_dp(0x4, 0x50000000)  # debug and system power-up request
                return
            except Exception:  # noqa: BLE001 - the probe raises several types while the chip resets
                time.sleep(0.02)

    def access(apsel, reg, value=None):
        last = None
        for _ in range(100):
            try:
                probe.write_dp(0x8, (apsel << 24) | (reg & 0xF0))
                if value is None:
                    return probe.read_ap((apsel << 24) | reg)
                probe.write_ap((apsel << 24) | reg, value)
                return None
            except Exception as error:  # noqa: BLE001
                last = error
                recover()
                time.sleep(0.01)
        raise last

    recover()
    access(DM_AP, 0x0, 0x21)  # CSW: RESYNCH_REQ | CHIP_RESET_REQ
    time.sleep(0.3)
    recover()
    access(DM_AP, 0x0)
    access(DM_AP, 0x4, 0x07)  # REQUEST: start debug session
    time.sleep(0.1)
    access(DM_AP, 0x8)  # RETURN
    probe.disconnect()
    probe.close()


def program(path: str) -> None:
    original_init = Flash.init

    def init_without_reset(self, operation, address=None, clock=0, reset=True):
        return original_init(self, operation, address, clock, reset=False)

    Flash.init = init_without_reset
    session = ConnectHelper.session_with_chosen_probe(unique_id=_probe_id(),
        target_override="mcxn947vdf", connect_mode="attach", options={"resume_on_disconnect": False})
    session.open()
    target = session.target
    target.halt()
    FileProgrammer(session, chip_erase="sector", no_reset=True).program(path)
    print("vector table: SP %#010x, reset %#010x" % (target.read32(0), target.read32(4)))
    session.close()


def reset() -> None:
    probe = _raw_session().probe
    probe.open()
    probe.assert_reset(True)
    time.sleep(0.05)
    probe.assert_reset(False)
    probe.close()


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "flash":
        unlock()
        program(sys.argv[2])
        reset()
    elif len(sys.argv) == 2 and sys.argv[1] == "reset":
        reset()
    elif len(sys.argv) == 2 and sys.argv[1] == "unlock":
        unlock()
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
