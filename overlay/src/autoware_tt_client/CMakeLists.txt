cmake_minimum_required(VERSION 3.14)
project(autoware_tt_client)

find_package(ament_cmake REQUIRED)
find_package(CURL 7.62 REQUIRED)  # curl_url() API (7.62) parses base_url for the bounded name lookup
find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)
find_package(nlohmann_json REQUIRED)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
endif()

# Overlay-only package: the warning set of the task (-Werror -Wall -Wextra -Wpedantic) is on by default.
option(AUTOWARE_TT_CLIENT_WERROR "Treat warnings as errors" ON)
set(TT_CLIENT_WARNINGS -Wall -Wextra -Wpedantic)
if(AUTOWARE_TT_CLIENT_WERROR)
  list(APPEND TT_CLIENT_WARNINGS -Werror)
endif()

add_library(autoware_tt_client SHARED
  src/base64.cpp
  src/client.cpp
  src/npz.cpp)
target_include_directories(autoware_tt_client PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>)
target_link_libraries(autoware_tt_client
  PUBLIC nlohmann_json::nlohmann_json
  PRIVATE CURL::libcurl ZLIB::ZLIB Threads::Threads)
target_compile_options(autoware_tt_client PRIVATE ${TT_CLIENT_WARNINGS})

add_executable(tt_client_probe src/tt_client_probe.cpp)
target_link_libraries(tt_client_probe autoware_tt_client)
target_compile_options(tt_client_probe PRIVATE ${TT_CLIENT_WARNINGS})

install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(TARGETS autoware_tt_client EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(TARGETS tt_client_probe RUNTIME DESTINATION lib/${PROJECT_NAME})
# The Python fake server and its replies, for the tests of packages that depend on this one
# (autoware_diffusion_planner finds them under share/autoware_tt_client/test through AMENT_PREFIX_PATH).
install(PROGRAMS test/fake_ttaw_server.py DESTINATION share/${PROJECT_NAME}/test)
install(DIRECTORY test/data DESTINATION share/${PROJECT_NAME}/test)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  set(TT_CLIENT_TEST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/test)
  foreach(t test_codec test_client test_resolver)
    ament_add_gtest(${t} test/${t}.cpp TIMEOUT 120)
    target_link_libraries(${t} autoware_tt_client CURL::libcurl ZLIB::ZLIB)
    target_include_directories(${t} PRIVATE src test)
    target_compile_definitions(${t} PRIVATE TT_CLIENT_TEST_DIR="${TT_CLIENT_TEST_DIR}"
      TT_CLIENT_PROBE_EXE="$<TARGET_FILE:tt_client_probe>")
    add_dependencies(${t} tt_client_probe)
    target_compile_options(${t} PRIVATE ${TT_CLIENT_WARNINGS})
  endforeach()
  # test_resolver defines its own getaddrinfo() to stall the resolver; the executable must export it so that
  # libcurl and the client's lookup thread (both in shared objects) bind to it
  set_target_properties(test_resolver PROPERTIES ENABLE_EXPORTS ON)
  target_link_libraries(test_resolver ${CMAKE_DL_LIBS})
endif()

ament_export_include_directories("include/${PROJECT_NAME}")
ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(CURL ZLIB nlohmann_json)
ament_package()
