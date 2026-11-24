#!/usr/bin/env bash
# CTest's emulator of the cross build for the Raspberry Pi (cmake/toolchains/raspberry-pi-zero-w.cmake):
# runs a program of the build on the board over SSH, with its arguments, in its working directory and
# with the EDGEIST_* variables of the environment that CTest gives it, and returns its exit code.
#
#   run_on_pi.sh --source <source dir> --build <build dir> -- <program> [arguments ...]
#
#   ctest --preset raspberry-pi-zero-w-release           (what the toolchain file sets up)
#
# The board keeps copies under ~/edgeist-ctest/: source/ of the sources (without build/, .venv/, .git/
# and the vendor drivers of the boards: some 20 MB, copied again when a file has changed) and build/
# for the files of the build directory that a test names. A path in the arguments, in the working
# directory or in an EDGEIST_* variable that lies in the sources or in the build directory becomes the
# path of the copy, and a file of the build directory is copied first (rsync: only what changed), the
# program itself as well, and the data files of a working directory in the build (not its programs).
# The working directory gets a link edgeist-source to the copy of the sources: a cross build
# compiles the paths of its tests relative to it (tests/CMakeLists.txt).
# Which board: board_ssh.sh.
set -uo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=board_ssh.sh
. "$here/board_ssh.sh"

source_dir=""
build_dir=""
while [ $# -gt 0 ]; do
    case "$1" in
    --source) source_dir="$(cd "$2" && pwd)"; shift 2 ;;
    --build) build_dir="$(cd "$2" && pwd)"; shift 2 ;;
    --) shift; break ;;
    *) break ;;
    esac
done
if [ -z "$source_dir" ] || [ -z "$build_dir" ] || [ $# -lt 1 ]; then
    echo "usage: run_on_pi.sh --source <dir> --build <dir> -- <program> [arguments ...]" >&2
    exit 2
fi
rsync_shell="$(board_rsync_shell)"

# The home directory on the board (asked once per build directory).
home_file="$build_dir/.run_on_pi_home"
if [ ! -s "$home_file" ] || [ "$(head -n 1 "$home_file")" != "$board_user@$board_host" ]; then
    remote_home="$(on_board 'printf %s "$HOME"')" || { echo "run_on_pi.sh: the board $board_host does not answer" >&2; exit 125; }
    printf '%s\n%s\n' "$board_user@$board_host" "$remote_home" > "$home_file"
fi
remote_home="$(sed -n 2p "$home_file")"
mirror="$remote_home/edgeist-ctest"

# The path on the board for a path on the PC (unchanged outside the sources and the build).
map_path() {
    case "$1" in
    "$build_dir" | "$build_dir"/*) printf '%s' "$mirror/build${1#"$build_dir"}" ;;
    "$source_dir" | "$source_dir"/*) printf '%s' "$mirror/source${1#"$source_dir"}" ;;
    *) printf '%s' "$1" ;;
    esac
}

# The copy of the sources, brought up to date when a file changed since the last copy.
sync_sources() {
    local stamp="$build_dir/.run_on_pi_sources"
    if [ -f "$stamp" ] && [ -z "$(find "$source_dir" \( -path "$source_dir/build" -o -path "$source_dir/.venv" -o -path "$source_dir/.git" \
        -o -path "$source_dir/boards/*/drivers" \) -prune -o -newer "$stamp" -print -quit)" ]; then
        return 0
    fi
    touch "$stamp.new"
    on_board "mkdir -p '$mirror/source' '$mirror/build'" || { echo "run_on_pi.sh: the board $board_host does not answer" >&2; exit 125; }
    rsync -a --delete --exclude=/build --exclude=/.venv --exclude=/.git --exclude='/boards/*/drivers' --exclude=__pycache__ \
        -e "$rsync_shell" "$source_dir/" "$board_user@$board_host:$mirror/source/" ||
        { echo "run_on_pi.sh: copying the sources to the board failed" >&2; exit 125; }
    mv -f "$stamp.new" "$stamp"
}

declare -A synced=()
# A file or directory of the build directory, copied to the board.
sync_path() {
    local path="$1" relative
    [ -e "$path" ] || return 0
    [ -n "${synced[$path]:-}" ] && return 0
    synced[$path]=1
    case "$path" in
    "$build_dir"/*) ;;
    *) return 0 ;; # the sources are copied as a whole
    esac
    relative="${path#"$build_dir"/}"
    rsync -a --relative --exclude=CMakeFiles -e "$rsync_shell" "$build_dir/./$relative" "$board_user@$board_host:$mirror/build/" ||
        { echo "run_on_pi.sh: copying $path to the board failed" >&2; exit 125; }
}

# A path in an argument: the argument itself, or what follows the = of --option=<path>.
map_argument() {
    local argument="$1"
    case "$argument" in
    "$source_dir"* | "$build_dir"*)
        sync_path "$argument"
        map_path "$argument"
        ;;
    --*=/*)
        local option="${argument%%=*}" value="${argument#*=}"
        sync_path "$value"
        printf '%s=%s' "$option" "$(map_path "$value")"
        ;;
    *)
        printf '%s' "$argument"
        ;;
    esac
}

program="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
shift
sync_sources
sync_path "$program"
remote_program="$(map_path "$program")"
remote_arguments=()
for argument in "$@"; do
    remote_arguments+=("$(map_argument "$argument")")
done
working="$(pwd)"
remote_working="$(map_path "$working")"
# The data files next to the program in a working directory of the build (a test that opens
# model.hex by its name): the files of that directory that are not programs, without subdirectories.
case "$working" in
"$build_dir"/*)
    data_list="$(mktemp)"
    (cd "$build_dir" && find "${working#"$build_dir"/}" -maxdepth 1 -type f ! -perm -u+x ! -name '*.ninja' ! -name 'CMakeCache.txt' -print) > "$data_list"
    if [ -s "$data_list" ]; then
        rsync -a --files-from="$data_list" -e "$rsync_shell" "$build_dir/" "$board_user@$board_host:$mirror/build/" ||
            { rm -f "$data_list"; echo "run_on_pi.sh: copying the files of $working to the board failed" >&2; exit 125; }
    fi
    rm -f "$data_list"
    ;;
esac
environment=()
while IFS='=' read -r name _; do
    value="${!name}"
    case "$value" in
    "$source_dir"* | "$build_dir"*) sync_path "$value"; value="$(map_path "$value")" ;;
    esac
    environment+=("$name=$value")
done < <(env | grep -E '^EDGEIST_[A-Z0-9_]*=' | grep -v '^EDGEIST_RPI_')

command="mkdir -p $(printf '%q' "$remote_working") && cd $(printf '%q' "$remote_working") && ln -sfn $(printf '%q' "$mirror/source") edgeist-source && exec env"
for item in "${environment[@]}"; do
    command+=" $(printf '%q' "$item")"
done
command+=" $(printf '%q' "$remote_program")"
for argument in "${remote_arguments[@]}"; do
    command+=" $(printf '%q' "$argument")"
done
ssh "${board_ssh_options[@]}" "$board_user@$board_host" "$command"
