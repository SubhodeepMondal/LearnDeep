
enable_language(CXX)

# Single public API library: tensor, layer, and callback APIs are all exposed
# through tensor.h / tensor_api.
add_library(tensor_api SHARED
    tensor.h
    tensor.cpp
    ops_api.h
    ops_api.cpp
    layer_api.h
    layer_api.cpp
    callback_api.hpp
    callback_api.cpp
    kernel_api.h
)

target_include_directories(tensor_api PUBLIC ${CMAKE_SOURCE_DIR})

target_link_libraries(tensor_api
    PUBLIC
    core
    layer
    loss
    model
    optimizer
    callback
    absl::log
    absl::log_initialize
    absl::flags_parse
)
