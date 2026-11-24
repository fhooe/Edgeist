#!/usr/bin/env bash
# One-time set-up of the Raspberry Pi Zero W for Edgeist, from the PC over SSH (board_ssh.sh):
#
#   boards/raspberry-pi-zero-w/tools/setup_pi.sh
#
# - a udev rule that lets the group gpio (the user of the SD card set-up is in it) set the LEDs
#   (trigger and brightness of /sys/class/leds/*): the firmware shows its state on the ACT LED;
# - the directory ~/edgeist for the firmware (pi.sh deploy).
# Nothing else is changed or installed. Then it prints the system, the camera and the network.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=board_ssh.sh
. "$here/board_ssh.sh"

on_board 'sudo tee /etc/udev/rules.d/90-edgeist-leds.rules > /dev/null' <<'EOF'
# Edgeist (boards/raspberry-pi-zero-w/tools/setup_pi.sh): the group gpio may set the LEDs.
SUBSYSTEM=="leds", ACTION=="add", RUN+="/bin/chgrp gpio /sys%p/trigger /sys%p/brightness", RUN+="/bin/chmod g+w /sys%p/trigger /sys%p/brightness"
EOF
on_board 'sudo udevadm control --reload && sudo udevadm trigger --subsystem-match=leds --action=add && mkdir -p ~/edgeist'
echo "LED rule installed, ~/edgeist made"
on_board 'set +e
echo "--- system"; uname -srm; tr -d "\0" < /sys/firmware/devicetree/base/model; echo
grep -m1 "model name" /proc/cpuinfo; echo "cores: $(nproc), clock: $(($(cat /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq) / 1000)) MHz"
free -m | head -2
echo "--- LED"; ls -l /sys/class/leds/ACT/brightness /sys/class/leds/ACT/trigger 2>&1
echo "--- camera"; rpicam-hello --list-cameras 2>&1 | grep -v "^\[" | head -8
echo "--- network"; nmcli -t -f DEVICE,STATE,CONNECTION device 2>/dev/null | head -4; ip -4 -br addr | grep -v "^lo"'
