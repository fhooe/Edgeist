#!/usr/bin/env python3
"""Console of the Heltec WiFi Kit 8 over its USB-UART bridge (/dev/ttyUSB0, 115200 8N1): the shared
boards/common/tools/esp_console.py with this board's port as default. Same options:

    boards/heltec-wifi-kit-8/tools/console.py --reset --until "Network: address"
"""
import os
import runpy
import sys

os.environ.setdefault("ESP_PORT", "/dev/ttyUSB0")
sys.argv[0] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common", "tools", "esp_console.py")
runpy.run_path(sys.argv[0], run_name="__main__")
