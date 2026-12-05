cmake_minimum_required(VERSION 3.20)

project(ggml_wsp_bridge LANGUAGES C CXX)

set(LLAMA_CPP_DIR "" CACHE PATH "Path to a caller-supplied pinned llama.cpp checkout")
set(GGML_WSP_LLAMA_COMMIT "" CACHE STRING "Pinned llama.cpp git commit compiled into the ABI")
set(GGML_WSP_PINNED_LLAMA_COMMIT "f5e6915c28f10330885fcb9243a93ae98d3115ab")

if(NOT LLAMA_CPP_DIR)
  message(FATAL_ERROR "LLAMA_CPP_DIR is required; this project never clones llama.cpp")
endif()
get_filename_component(LLAMA_CPP_DIR "${LLAMA_CPP_DIR}" REALPATH)
if(NOT EXISTS "${LLAMA_CPP_DIR}/ggml/CMakeLists.txt")
  message(FATAL_ERROR "LLAMA_CPP_DIR does not contain ggml/CMakeLists.txt")
endif()
string(LENGTH "${GGML_WSP_LLAMA_COMMIT}" GGML_WSP_LLAMA_COMMIT_LENGTH)
if(
  NOT GGML_WSP_LLAMA_COMMIT_LENGTH EQUAL 40
  OR NOT GGML_WSP_LLAMA_COMMIT MATCHES "^[0-9a-f]+$"
)
  message(FATAL_ERROR "GGML_WSP_LLAMA_COMMIT must be the exact 40-character source commit")
endif()
if(NOT GGML_WSP_LLAMA_COMMIT STREQUAL GGML_WSP_PINNED_LLAMA_COMMIT)
  message(FATAL_ERROR "This study requires llama.cpp commit ${GGML_WSP_PINNED_LLAMA_COMMIT}")
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_SERVER OFF CACHE BOOL "" FORCE)

add_subdirectory("${LLAMA_CPP_DIR}/ggml" "${CMAKE_BINARY_DIR}/llama-ggml" EXCLUDE_FROM_ALL)

add_library(ggml_wsp_bridge SHARED ggml_wsp_bridge.cpp)
target_compile_features(ggml_wsp_bridge PRIVATE cxx_std_17)
target_compile_definitions(
  ggml_wsp_bridge
  PRIVATE GGML_WSP_LLAMA_COMMIT="${GGML_WSP_LLAMA_COMMIT}"
)
target_include_directories(
  ggml_wsp_bridge
  PRIVATE
    "${LLAMA_CPP_DIR}/ggml/include"
    "${LLAMA_CPP_DIR}/ggml/src"
)
target_link_libraries(ggml_wsp_bridge PRIVATE ggml::ggml)
set_target_properties(
  ggml_wsp_bridge
  PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
    INSTALL_RPATH_USE_LINK_PATH YES
)

