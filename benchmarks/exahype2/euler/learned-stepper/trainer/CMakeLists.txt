# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
cmake_minimum_required(VERSION 3.21)
project(train-flux-network LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE)

find_package(Torch REQUIRED)

add_executable(train-flux-network train-flux-network.cpp)
target_include_directories(train-flux-network PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(train-flux-network PRIVATE ${TORCH_LIBRARIES})
