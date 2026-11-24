add_library(edgeist_runtime STATIC
    src/activations.cpp
    src/checkpoint.cpp
    src/graph_plan.cpp
    src/image.cpp
    src/layers/activation_layer.cpp
    src/layers/add_layer.cpp
    src/layers/adaptive_avg_pool1d_layer.cpp
    src/layers/adaptive_avg_pool2d_layer.cpp
    src/layers/batch_norm_layer.cpp
    src/layers/common.cpp
    src/layers/conv2d_layer.cpp
    src/layers/cross_entropy_loss.cpp
    src/layers/dropout_layer.cpp
    src/layers/flatten_layer.cpp
    src/layers/kernels.cpp
    src/layers/linear_layer.cpp
    src/layers/max_pool2d_layer.cpp
    src/layers/mul_layer.cpp
    src/layers/recurrent_layer.cpp
    src/layers/relu_layer.cpp
    src/layers/softmax_layer.cpp
    src/losses.cpp
    src/math.cpp
    src/memory.cpp
    src/model_format.cpp
    src/model_requirements.cpp
    src/model_runtime.cpp
    src/numeric.cpp
    src/optimizers.cpp
    src/parallel.cpp
    src/partition_image.cpp
    src/pending_features.cpp
    src/recurrent_plan.cpp
    src/simulated_flash.cpp
    src/storage.cpp
    src/training_plan.cpp
)

add_library(edgeist::runtime ALIAS edgeist_runtime)

target_include_directories(edgeist_runtime
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_compile_definitions(edgeist_runtime PUBLIC
    EDGEIST_ENABLE_TRAINING=$<BOOL:${EDGEIST_ENABLE_TRAINING}>
    EDGEIST_DETERMINISTIC_MATH=$<BOOL:${EDGEIST_DETERMINISTIC_MATH}>
)

edgeist_apply_common_options(edgeist_runtime)

# Installation for host builds. The ESP-IDF firmware builds the library inside its own
# project (boards/common/cmake/EdgeistEspIdf.cmake), where ESP-IDF links its system libraries
# into every target and an exported target set cannot be written.
if(NOT ESP_PLATFORM)
    install(TARGETS edgeist_runtime EXPORT EdgeistRuntimeTargets ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
    install(DIRECTORY include/ DESTINATION include)
    install(EXPORT EdgeistRuntimeTargets NAMESPACE edgeist:: DESTINATION lib/cmake/EdgeistRuntime)
endif()
