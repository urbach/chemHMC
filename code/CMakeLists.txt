# 3.18 is required for libtorch, if we do not compile with libtorch 3.13 is ok
cmake_minimum_required(VERSION 3.18)
project(chemHMC CXX)

option(CHEMHMC_ENABLE_MLIAP "Build the MLIAP backend" OFF)
option(CHEMHMC_ENABLE_MBX "Build the MBX backend" OFF)
option(CHEMHMC_ENABLE_DEEPMD "Build the DeePMD backend" OFF)
option(CHEMHMC_ENABLE_DETAILED_TIMING "Measure individual potentials, forces and neighbor lists" ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "DEBUG")
  set(CMAKE_CXX_FLAGS " ${CMAKE_CXX_FLAGS} ${CXXFLAGS} -DDEBUG  -g   -lm  ")
  # The following need to be set from the command line
  # set(Kokkos_ENABLE_DEBUG ON)
  # set(Kokkos_ENABLE_DEBUG_BOUNDS_CHECK ON)
  # set(Kokkos_ENABLE_DEBUG_DUALVIEW_MODIFY_CHECK ON)
  message("DEBUG mode ON")
  message("Kokkos_ENABLE_DEBUG = ${Kokkos_ENABLE_DEBUG}")
  message("Kokkos_ENABLE_DEBUG_BOUNDS_CHECK = ${Kokkos_ENABLE_DEBUG_BOUNDS_CHECK}")
endif()

message("CMAKE_CXX_FLAGS   ${CMAKE_CXX_FLAGS}")

# Kokkos
add_subdirectory("${PROJECT_SOURCE_DIR}/external/kokkos" "external/kokkos")
include_directories(${Kokkos_INCLUDE_DIRS_RET})

# Git version
include(cmake/CheckGit.cmake)
CheckGitSetup()

# yaml-cpp
find_package(yaml-cpp)
include_directories(${YAML_CPP_INCLUDE_DIR})

message("YAML INCLUDE_DIR: ${YAML_CPP_INCLUDE_DIR}")
message("YAML LIBRARIES: ${YAML_CPP_LIBRARIES}")
message("YAML LIBRARY_DIR: ${YAML_CPP_LIBRARY_DIR}")

if(NOT yaml-cpp_FOUND)
  message("find_package faild to find yaml-cpp: you need to do it manually")
  message("hint:  yaml-cpp_DIR or CMAKE_PREFIX_PATH need to be global path or relative to the source dir")
  message(FATAL_ERROR)
endif()

include_directories(${PROJECT_SOURCE_DIR}/include)

# OpenMP
find_package(OpenMP REQUIRED)

if(CHEMHMC_ENABLE_MLIAP)
  find_package(Torch REQUIRED)
endif()

if(CHEMHMC_ENABLE_MBX)
  find_path(CHEMHMC_MBX_INCLUDE_DIR NAMES bblock/system.h
    HINTS "${MBX_HOME}" "$ENV{MBX_HOME}"
    PATH_SUFFIXES include
    REQUIRED
  )
  find_library(CHEMHMC_MBX_LIBRARY NAMES mbx
    HINTS "${MBX_HOME}" "$ENV{MBX_HOME}"
    PATH_SUFFIXES lib lib64
    REQUIRED
  )
  find_library(CHEMHMC_FFTW_LIBRARY NAMES fftw3
    HINTS "${FFTW_HOME}" "$ENV{FFTW_HOME}"
    PATH_SUFFIXES lib lib64
    REQUIRED
  )
endif()

# chemHMC library
add_subdirectory(include include)

target_include_directories(chemHMC
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include/modules>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include/Input>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>
)

# Executables and tests
macro(add_target_with_lib TARGETNAME)
  add_executable(${TARGETNAME} ${ARGN})

  target_link_libraries(${TARGETNAME} PRIVATE
    chemHMC
    git_version
    Kokkos::kokkos
  )

  target_compile_features(${TARGETNAME} PRIVATE cxx_std_17)
endmacro()

add_subdirectory(main)
add_subdirectory(test)
