cmake_minimum_required(VERSION 3.18)
project(fast_nms_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FAST_NMS_BUILD_PYTHON "Build the pybind11 Python module" ON)

add_library(fast_nms_core STATIC
    src/nms.cpp
)

target_include_directories(fast_nms_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen-3.4.0
)

if(MSVC)
    target_compile_options(fast_nms_core PRIVATE /O2 /EHsc)
else()
    target_compile_options(fast_nms_core PRIVATE -O3 -DNDEBUG)
endif()

if(FAST_NMS_BUILD_PYTHON)
    find_package(pybind11 CONFIG QUIET)
    if(pybind11_FOUND)
        pybind11_add_module(fast_nms_cpp bindings/pybind_module.cpp)
        target_link_libraries(fast_nms_cpp PRIVATE fast_nms_core)
        target_include_directories(fast_nms_cpp PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen-3.4.0
        )
        if(MSVC)
            target_compile_options(fast_nms_cpp PRIVATE /O2 /EHsc)
        else()
            target_compile_options(fast_nms_cpp PRIVATE -O3 -DNDEBUG)
        endif()
    else()
        message(WARNING "pybind11 not found via CMake, skipping fast_nms_cpp Python module.")
    endif()
endif()
