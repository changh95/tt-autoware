cmake_minimum_required(VERSION 3.14)
project(autoware_tt)

find_package(ament_cmake REQUIRED)

# Launch files only: there is nothing to compile.
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

ament_package()
