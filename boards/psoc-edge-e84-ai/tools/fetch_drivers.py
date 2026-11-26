#!/usr/bin/env python3
"""Fetches the parts of Infineon's software for the PSOC Edge E84 AI Kit that are not in this
repository: emUSB-Host, mtb-srf and wifi-resources, which are under Infineon's end user licence
agreement and not under an open-source licence, and the firmware of the WLAN chip CYW55513 from
Infineon's wifi-host-driver, a binary under its permissive binary licence. The repository does
not redistribute them (README.md of the board, "Third-party code").

    python3 boards/psoc-edge-e84-ai/tools/fetch_drivers.py           # fetch what is missing
    python3 boards/psoc-edge-e84-ai/tools/fetch_drivers.py --check   # only say what is missing

Each library comes from its repository at github.com/Infineon, at the release this board was
written for. Only the files named in drivers/fetched.sha256 are taken, and each one is checked
against its SHA-256 sum there. Needs git 2.25 or newer and access to github.com. Whoever runs
this accepts Infineon's licence of the files (drivers/<library>/LICENSE*; for the firmware
drivers/wifi-host-driver/WHD/COMPONENT_WIFI6/resources/LICENSE-permissive-binary-license-1.0.txt).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common", "tools"))
import vendor_files  # noqa: E402  (boards/common/tools: the fetch itself, shared by the boards)

#: Library (its directory under drivers/) -> repository and release tag.
SOURCES = {
    "emusb-host": ("https://github.com/Infineon/emusb-host.git", "release-v2.3.1"),
    "mtb-srf": ("https://github.com/Infineon/mtb-srf.git", "release-v1.2.1"),
    "wifi-resources": ("https://github.com/Infineon/wifi-resources.git", "release-v3.0.6"),
    # The rest of wifi-host-driver 5.3.1 (Apache-2.0) is in the repository; only the chip's firmware is fetched.
    "wifi-host-driver": ("https://github.com/Infineon/wifi-host-driver.git", "release-v5.3.1"),
}

if __name__ == "__main__":
    sys.exit(vendor_files.main(__doc__, __file__, SOURCES))
