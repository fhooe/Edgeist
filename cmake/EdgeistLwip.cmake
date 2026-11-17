# edgeist_add_lwip(<target> PORT_DIRS <dir>...)
#
# Builds the vendored lwIP (third_party/lwip) as a static library for use without an
# OS (NO_SYS = 1): core, IPv4 and the Ethernet layer. PORT_DIRS are the directories
# that hold lwipopts.h and arch/cc.h of the build that uses it. lwIP is third-party
# code: it is compiled without the Edgeist warning flags. The C language must be enabled.
function(edgeist_add_lwip target)
    cmake_parse_arguments(ARG "" "" "PORT_DIRS" ${ARGN})
    if(NOT ARG_PORT_DIRS)
        message(FATAL_ERROR "edgeist_add_lwip needs PORT_DIRS (lwipopts.h, arch/cc.h)")
    endif()
    set(_src ${PROJECT_SOURCE_DIR}/third_party/lwip/src)
    add_library(${target} STATIC
        ${_src}/core/altcp.c
        ${_src}/core/altcp_alloc.c
        ${_src}/core/altcp_tcp.c
        ${_src}/core/def.c
        ${_src}/core/dns.c
        ${_src}/core/inet_chksum.c
        ${_src}/core/init.c
        ${_src}/core/ip.c
        ${_src}/core/mem.c
        ${_src}/core/memp.c
        ${_src}/core/netif.c
        ${_src}/core/pbuf.c
        ${_src}/core/raw.c
        ${_src}/core/stats.c
        ${_src}/core/sys.c
        ${_src}/core/tcp.c
        ${_src}/core/tcp_in.c
        ${_src}/core/tcp_out.c
        ${_src}/core/timeouts.c
        ${_src}/core/udp.c
        ${_src}/core/ipv4/autoip.c
        ${_src}/core/ipv4/dhcp.c
        ${_src}/core/ipv4/etharp.c
        ${_src}/core/ipv4/icmp.c
        ${_src}/core/ipv4/igmp.c
        ${_src}/core/ipv4/ip4.c
        ${_src}/core/ipv4/ip4_addr.c
        ${_src}/core/ipv4/ip4_frag.c
        ${_src}/netif/ethernet.c
    )
    # SYSTEM: users of the library do not get warnings from lwIP headers either.
    target_include_directories(${target} SYSTEM PUBLIC ${_src}/include ${ARG_PORT_DIRS})
    target_compile_options(${target} PRIVATE -w)
    set_target_properties(${target} PROPERTIES C_STANDARD 11 C_EXTENSIONS ON)
endfunction()
