# ----------------------------------------------------------------------------------------------------------
# BuildNlohmannJson.cmake
# Download nlohmann/json header-only library
# ----------------------------------------------------------------------------------------------------------

include_guard(GLOBAL)

set(NLOHMANN_JSON_VERSION "3.11.3")
set(NLOHMANN_JSON_INSTALL_DIR ${CMAKE_BINARY_DIR}/3rd_party/nlohmann_json)

include(ExternalProject)
ExternalProject_Add(
    third_party_nlohmann_json
    URL "https://gitcode.com/cann-src-third-party/json/releases/download/v${NLOHMANN_JSON_VERSION}/json.tar.xz"
    TLS_VERIFY OFF
    DOWNLOAD_DIR ${CMAKE_BINARY_DIR}/downloads
    SOURCE_DIR ${NLOHMANN_JSON_INSTALL_DIR}/src
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ""
    INSTALL_COMMAND ""
    LOG_DOWNLOAD ON
)

# Header-only: just add include path
set(NLOHMANN_JSON_INCLUDE_DIR ${NLOHMANN_JSON_INSTALL_DIR}/src/include)
file(MAKE_DIRECTORY ${NLOHMANN_JSON_INCLUDE_DIR})

add_library(nlohmann_json INTERFACE)
target_include_directories(nlohmann_json INTERFACE ${NLOHMANN_JSON_INCLUDE_DIR})
add_dependencies(nlohmann_json third_party_nlohmann_json)

message(STATUS "")
message(STATUS "=== nlohmann/json Configuration ===")
message(STATUS "  Version: ${NLOHMANN_JSON_VERSION}")
message(STATUS "  Include Dir: ${NLOHMANN_JSON_INCLUDE_DIR}")
message(STATUS "====================================")
message(STATUS "")
