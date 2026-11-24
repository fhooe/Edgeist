#!/usr/bin/env bash
# The Raspberry Pi Zero W from the PC, over SSH: run commands, copy the firmware, start it.
#
#   boards/raspberry-pi-zero-w/tools/pi.sh ssh [command ...]     a shell (or one command) on the board
#   boards/raspberry-pi-zero-w/tools/pi.sh deploy [build dir]    copies the firmware and edgeist-classify to ~/edgeist/
#   boards/raspberry-pi-zero-w/tools/pi.sh run [build dir]       deploy, then the firmware in the foreground (Ctrl-C ends it)
#   boards/raspberry-pi-zero-w/tools/pi.sh service install|start|stop|restart|status|log|remove
#                                                                the deployed firmware as a systemd service (starts at boot)
#   boards/raspberry-pi-zero-w/tools/pi.sh copy <file ...> <dir on the board>
#   boards/raspberry-pi-zero-w/tools/pi.sh fetch <file on the board> [local dir]
#
# The build dir defaults to build/raspberry-pi-zero-w-release (cmake --preset raspberry-pi-zero-w-release);
# the camera application is build/raspberry-pi-zero-w-camera. Which board, user and key: board_ssh.sh
# (EDGEIST_RPI_HOST, default edgeist-pi0w.local). README.md says how the board was set up.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=board_ssh.sh
. "$here/board_ssh.sh"
root="$board_root"
host="$board_host"
user="$board_user"
ssh_options=("${board_ssh_options[@]}")
remote_dir="edgeist"
firmware="edgeist-raspberry-pi-zero-w"

build_dir() {
    local dir="${1:-$root/build/raspberry-pi-zero-w-release}"
    if [ ! -x "$dir/boards/raspberry-pi-zero-w/$firmware" ]; then
        echo "no firmware in $dir (cmake --build --preset raspberry-pi-zero-w-release)" >&2
        exit 1
    fi
    (cd "$dir" && pwd)
}

deploy() {
    local dir
    dir="$(build_dir "${1:-}")"
    local files=("$dir/boards/raspberry-pi-zero-w/$firmware")
    if [ -x "$dir/examples/camera/edgeist-classify" ]; then
        files+=("$dir/examples/camera/edgeist-classify")
    fi
    on_board "mkdir -p ~/$remote_dir"
    # The service may run the firmware: replace the file, do not overwrite a running program.
    for file in "${files[@]}"; do
        scp -q "${ssh_options[@]}" "$file" "$user@$host:$remote_dir/$(basename "$file").new"
        on_board "mv -f ~/$remote_dir/$(basename "$file").new ~/$remote_dir/$(basename "$file")"
    done
    # The echo service of the network layer listens on port 7, below 1024: the firmware may open it.
    on_board "sudo setcap cap_net_bind_service=+ep ~/$remote_dir/$firmware"
    echo "deployed $(basename "${files[0]}")$( [ ${#files[@]} -gt 1 ] && echo " and edgeist-classify") from $dir to $host:~/$remote_dir/"
}

service() {
    local unit="edgeist.service"
    case "${1:-}" in
    install)
        on_board "sudo tee /etc/systemd/system/$unit > /dev/null" <<EOF
[Unit]
Description=Edgeist firmware (boards/raspberry-pi-zero-w)
After=network-online.target
Wants=network-online.target

[Service]
User=$user
WorkingDirectory=/home/$user/$remote_dir
ExecStart=/home/$user/$remote_dir/$firmware
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
        on_board "sudo systemctl daemon-reload && sudo systemctl enable --now $unit"
        ;;
    start | stop | restart | status)
        on_board "sudo systemctl $1 $unit --no-pager" || true
        ;;
    log)
        on_board "journalctl -u $unit -n ${2:-60} --no-pager"
        ;;
    remove)
        on_board "sudo systemctl disable --now $unit; sudo rm -f /etc/systemd/system/$unit; sudo systemctl daemon-reload"
        ;;
    *)
        echo "service install|start|stop|restart|status|log [lines]|remove" >&2
        exit 2
        ;;
    esac
}

case "${1:-}" in
ssh)
    shift
    if [ $# -eq 0 ]; then
        ssh -t "${ssh_options[@]/BatchMode=yes/BatchMode=no}" "$user@$host"
    else
        on_board "$@"
    fi
    ;;
deploy)
    deploy "${2:-}"
    ;;
run)
    deploy "${2:-}"
    if on_board "systemctl is-active --quiet edgeist.service"; then
        echo "the service runs the firmware already: pi.sh service stop first" >&2
        exit 1
    fi
    exec ssh -t "${ssh_options[@]}" "$user@$host" "cd ~/$remote_dir && exec ./$firmware"
    ;;
service)
    shift
    service "$@"
    ;;
copy)
    shift
    [ $# -ge 2 ] || { echo "copy <file ...> <dir on the board>" >&2; exit 2; }
    target="${*: -1}"
    on_board "mkdir -p '$target'"
    scp -q -r "${ssh_options[@]}" "${@:1:$#-1}" "$user@$host:$target/"
    ;;
fetch)
    [ $# -ge 2 ] || { echo "fetch <file on the board> [local dir]" >&2; exit 2; }
    scp -q "${ssh_options[@]}" "$user@$host:$2" "${3:-.}/"
    ;;
*)
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
