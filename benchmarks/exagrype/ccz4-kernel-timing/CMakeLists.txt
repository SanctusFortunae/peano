# This file is part of the ExaGRyPE project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
#
# Times the CCZ4 kernels of a Peano build with ExaGRyPE, see README.dox:
#
#   cmake -S benchmarks/exagrype/ccz4-kernel-timing -B <directory> -DCMAKE_PREFIX_PATH=<Peano build>
#   cmake --build <directory>
#   <directory>/ccz4-kernel-timing
cmake_minimum_required(VERSION 3.21)
project(ccz4-kernel-timing LANGUAGES CXX)

find_package(Peano CONFIG REQUIRED)

if(NOT TARGET Peano::ExaGRyPECore3d_release)
  message(FATAL_ERROR "The Peano build has no ExaGRyPE library. Configure Peano with -DENABLE_EXAGRYPE=ON.")
endif()

add_executable(ccz4-kernel-timing ccz4-kernel-timing.cpp)
# PeanoOptions carries the include paths and the definitions, as the libraries
# link it LINK_ONLY. The generated projects link it the same way.
target_link_libraries(ccz4-kernel-timing PRIVATE
  Peano::PeanoOptions
  Peano::ExaGRyPECore3d_release
  Peano::ExaHyPE2Core3d_release
  Peano::Peano4Core3d_release
  Peano::Tarch_release
)
