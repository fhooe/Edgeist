#!/usr/bin/env python3
"""Console of the SparkFun Thing Plus ESP32 over its CH340C (/dev/ttyUSB0): the shared
boards/common/tools/esp_console.py with this board's port as default. Same options:

    boards/esp32-thing-plus/tools/console.py --reset --until "Network: address"
"""
import os
import runpy
import sys

os.environ.setdefault("ESP_PORT", "/dev/ttyUSB0")
sys.argv[0] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common", "tools", "esp_console.py")
runpy.run_path(sys.argv[0], run_name="__main__")
