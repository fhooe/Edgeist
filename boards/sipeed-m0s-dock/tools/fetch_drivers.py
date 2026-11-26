#!/usr/bin/env python3
"""Fetches the parts of Bouffalo's SDK for the Sipeed M0S Dock that are not in this repository:
the four libraries of the BL616's WLAN that Bouffalo Lab publishes as binaries only (the MAC
software and its default configuration, the WLAN manager fhost, the PHY/RF driver). The
repository does not redistribute binaries of a vendor (README.md of the board, "Third-party
code"); everything else of the SDK that the firmware needs is in drivers/bouffalo_sdk.

    python3 boards/sipeed-m0s-dock/tools/fetch_drivers.py           # fetch what is missing
    python3 boards/sipeed-m0s-dock/tools/fetch_drivers.py --check   # only say what is missing

They come from github.com/bouffalolab/bouffalo_sdk at the release this board was written for
(2.3.39). Only the files named in drivers/fetched.sha256 are taken, and each one is checked
against its SHA-256 sum there. Needs git 2.25 or newer and access to github.com. Whoever runs
this accepts the SDK's licence of the files (drivers/bouffalo_sdk/LICENSE).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common", "tools"))
import vendor_files  # noqa: E402  (boards/common/tools: the fetch itself, shared by the boards)

#: Library (its directory under drivers/) -> repository and release tag.
SOURCES = {
    "bouffalo_sdk": ("https://github.com/bouffalolab/bouffalo_sdk.git", "v2.3.39"),
}

if __name__ == "__main__":
    sys.exit(vendor_files.main(__doc__, __file__, SOURCES))
