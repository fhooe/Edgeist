# edgeist::distributed: wire protocol, Transport interface, coordinator and worker.
# Chip-independent; transports live in their own libraries below.
add_library(edgeist_distributed STATIC
    src/node.cpp
    src/peer_table.cpp
    src/protocol.cpp
)
add_library(edgeist::distributed ALIAS edgeist_distributed)
target_include_directories(edgeist_distributed PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(edgeist_distributed PUBLIC edgeist::runtime)
edgeist_apply_common_options(edgeist_distributed)

if(EDGEIST_HOST_BUILD)
    find_package(Threads REQUIRED)

    # In-process queues with fault injection, used by the tests.
    add_library(edgeist_transport_host_loopback STATIC transports/host_loopback/host_loopback.cpp)
    add_library(edgeist::transport_host_loopback ALIAS edgeist_transport_host_loopback)
    target_include_directories(edgeist_transport_host_loopback PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/transports/host_loopback/include)
    target_link_libraries(edgeist_transport_host_loopback PUBLIC edgeist::distributed Threads::Threads)
    edgeist_apply_common_options(edgeist_transport_host_loopback)

    if(UNIX)
        # One process per node over BSD sockets.
        add_library(edgeist_transport_posix_tcp STATIC transports/posix_tcp/posix_tcp.cpp)
        add_library(edgeist::transport_posix_tcp ALIAS edgeist_transport_posix_tcp)
        target_include_directories(edgeist_transport_posix_tcp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/transports/posix_tcp/include)
        target_link_libraries(edgeist_transport_posix_tcp PUBLIC edgeist::distributed)
        edgeist_apply_common_options(edgeist_transport_posix_tcp)
    endif()
endif()

# lwip_tcp (bare metal, lwIP raw API) is compiled against the lwIP configuration of the
# build that uses it: the board firmware, or the host test with a loopback interface.
#   edgeist_add_lwip_tcp_transport(<target> <lwip library target>)
set(EDGEIST_LWIP_TCP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/transports/lwip_tcp CACHE INTERNAL "")
function(edgeist_add_lwip_tcp_transport target lwip_target)
    add_library(${target} STATIC ${EDGEIST_LWIP_TCP_DIR}/lwip_tcp.cpp)
    target_include_directories(${target} PUBLIC ${EDGEIST_LWIP_TCP_DIR}/include)
    target_link_libraries(${target} PUBLIC edgeist::distributed PRIVATE ${lwip_target})
    edgeist_apply_common_options(${target})
endfunction()
