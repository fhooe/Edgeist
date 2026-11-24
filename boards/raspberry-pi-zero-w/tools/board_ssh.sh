# The SSH connection to the Raspberry Pi Zero W, for the scripts of this directory (sourced, not run).
#
# EDGEIST_RPI_HOST  the board (default edgeist-pi0w.local: its host name by mDNS; or its address)
# EDGEIST_RPI_USER  the user on the board (default Edgeist)
# EDGEIST_RPI_KEY   the SSH key (default ~/.ssh/edgeist_pi_ed25519; without it ssh tries its own keys)
# The board's host key goes into build/raspberry-pi-zero-w-known_hosts (accepted the first time),
# so that ~/.ssh/known_hosts is not touched.
_board_tools="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
board_root="$(cd "$_board_tools/../../.." && pwd)"
board_host="${EDGEIST_RPI_HOST:-edgeist-pi0w.local}"
board_user="${EDGEIST_RPI_USER:-Edgeist}"
board_key="${EDGEIST_RPI_KEY:-$HOME/.ssh/edgeist_pi_ed25519}"
board_known_hosts="$board_root/build/raspberry-pi-zero-w-known_hosts"
mkdir -p "$board_root/build"

board_ssh_options=(-o "UserKnownHostsFile=$board_known_hosts" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10
    -o ServerAliveInterval=15 -o BatchMode=yes)
if [ -f "$board_key" ]; then
    board_ssh_options+=(-i "$board_key" -o IdentitiesOnly=yes)
fi

# on_board <command ...>: runs a command line on the board.
on_board() {
    ssh "${board_ssh_options[@]}" "$board_user@$board_host" "$@"
}

# The ssh command for rsync -e.
board_rsync_shell() {
    printf 'ssh'
    printf ' %q' "${board_ssh_options[@]}"
}
