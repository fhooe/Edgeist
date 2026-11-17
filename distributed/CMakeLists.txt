# edgeist::distributed: wire protocol, Transport interface, coordinator and worker.
# Chip-independent; transports live in their own libraries below.
add_library(edgeist_distributed STATIC
    src/node.cpp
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
endif()
