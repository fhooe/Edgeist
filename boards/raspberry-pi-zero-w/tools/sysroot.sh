#!/usr/bin/env bash
# The sysroot of the cross build (cmake/toolchains/raspberry-pi-zero-w.cmake): the headers and
# libraries of the board's Raspberry Pi OS, in build/raspberry-pi-zero-w-sysroot.
#
#   boards/raspberry-pi-zero-w/tools/sysroot.sh                      from the board, over SSH (board_ssh.sh)
#   boards/raspberry-pi-zero-w/tools/sysroot.sh --from <rootfs dir>  from a mounted system, e.g. the
#                                                                    rootfs partition of the SD card image
#
# Copies what clang and lld need to compile and link a program for it: /usr/include,
# /usr/lib/arm-linux-gnueabihf (C and C++ libraries, crt files), /usr/lib/gcc/arm-linux-gnueabihf
# (the GCC of the board: libstdc++ headers, crtbegin.o, libgcc), /usr/lib/linux (the kernel's
# headers, to which /usr/include/arm-linux-gnueabihf/asm points) and the link of the dynamic loader;
# lib is a link to usr/lib, as on the board. About 240 MB. Run it again after packages with headers
# or libraries were installed on the board.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=board_ssh.sh
. "$here/board_ssh.sh"
target="${EDGEIST_RPI_SYSROOT:-$board_root/build/raspberry-pi-zero-w-sysroot}"
paths=(usr/include usr/lib/arm-linux-gnueabihf usr/lib/gcc/arm-linux-gnueabihf usr/lib/linux usr/lib/ld-linux-armhf.so.3)

mkdir -p "$target"
if [ "${1:-}" = "--from" ]; then
    source_root="$(cd "${2:?--from needs the root directory of a Raspberry Pi OS}" && pwd)"
    for path in "${paths[@]}"; do
        rsync -a --relative "$source_root/./$path" "$target/"
    done
else
    for path in "${paths[@]}"; do
        rsync -a --relative -e "$(board_rsync_shell)" "$board_user@$board_host:/./$path" "$target/"
    done
fi
ln -sfn usr/lib "$target/lib"
dangling="$(find "$target" -xtype l -not -name 'liblto_plugin.so' | head -3)"
if [ -n "$dangling" ]; then
    echo "warning: links that point nowhere, e.g.: $dangling" >&2
fi
echo "sysroot in $target ($(du -sh "$target" | cut -f1))"
