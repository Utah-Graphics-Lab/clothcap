cmake_minimum_required(VERSION 3.22)

# Auto-detect Conan toolchain (run `conan install cpp/` first to generate it)
if(NOT CMAKE_TOOLCHAIN_FILE)
    set(_conan_tc "${CMAKE_CURRENT_SOURCE_DIR}/cpp/build/conan_toolchain.cmake")
    if(EXISTS "${_conan_tc}")
        set(CMAKE_TOOLCHAIN_FILE "${_conan_tc}" CACHE STRING "Conan toolchain")
        message(STATUS "Using Conan toolchain: ${_conan_tc}")
    endif()
endif()

project(clothcap_triangulate CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Ceres is at /usr/local; TBB and OpenCV are system packages
list(PREPEND CMAKE_PREFIX_PATH "/usr/local")

# When using an external (self-built / vcpkg) Ceres, the conanfile passes its
# install prefix here. Prepend it so find_package(Ceres) and Ceres' own
# find_dependency(glog/SuiteSparse/...) resolve from that tree.
if(EXTERNAL_CERES_PREFIX)
    list(PREPEND CMAKE_PREFIX_PATH "${EXTERNAL_CERES_PREFIX}")

    if(WIN32)
        # vcpkg's glog links the imported target gflags::gflags, but gflags-config
        # only defines the namespaced targets (and the gflags::gflags convenience
        # alias) when GFLAGS_USE_TARGET_NAMESPACE is set; otherwise it exports the
        # unnamespaced gflags/gflags_shared. Enable the namespace and load gflags up
        # front so gflags::gflags exists for Ceres' transitive find_dependency(glog).
        set(GFLAGS_USE_TARGET_NAMESPACE TRUE)
        find_package(gflags CONFIG QUIET)

        # gflags' convenience target doesn't always carry its full-path import lib
        # into the link line, so the linker sees a bare "gflags.lib". Put the vcpkg
        # lib dir on the search path so such bare names resolve.
        link_directories("${EXTERNAL_CERES_PREFIX}/lib")
    endif()
endif()

# Enable CUDA sparse solver only if Ceres was built with CUDA support
option(USE_CUDA_SPARSE "Use CUDA sparse solver in Ceres" OFF)

find_package(pybind11 REQUIRED)
find_package(spdlog REQUIRED)       # via Conan
find_package(Eigen3 REQUIRED)       # via Conan
find_package(Ceres REQUIRED)        # system (/usr/local)
find_package(TBB REQUIRED)          # system
find_package(OpenCV REQUIRED COMPONENTS core calib3d)  # system
if(USE_CUDA_SPARSE)
    find_package(CUDAToolkit REQUIRED)
endif()

pybind11_add_module(_triangulate
    cpp/src/triangulation.cpp
    cpp/src/bindings.cpp
)

target_compile_definitions(_triangulate PRIVATE
    $<$<BOOL:${USE_CUDA_SPARSE}>:USE_CUDA_SPARSE>
    # glog drags in <windows.h>; without these its min/max macros clobber
    # std::max/std::min inside oneTBB and other headers.
    $<$<PLATFORM_ID:Windows>:NOMINMAX>
    $<$<PLATFORM_ID:Windows>:WIN32_LEAN_AND_MEAN>
)

target_include_directories(_triangulate PRIVATE cpp/src)

target_link_libraries(_triangulate PRIVATE
    spdlog::spdlog
    Ceres::ceres
    Eigen3::Eigen
    ${OpenCV_LIBS}
    TBB::tbb
    $<$<BOOL:${USE_CUDA_SPARSE}>:CUDA::cusparse>
    $<$<BOOL:${USE_CUDA_SPARSE}>:CUDA::cublas>
    $<$<BOOL:${USE_CUDA_SPARSE}>:CUDA::cusolver>
)

install(TARGETS _triangulate DESTINATION .)

# On Windows, shared dependencies (TBB, hwloc, ...) are DLLs that must sit next
# to the extension so Python can load them at import time. Copy whatever runtime
# DLLs the target pulls in from imported (Conan) targets; statically-linked
# dependencies contribute nothing and are skipped automatically.
if(WIN32)
    install(FILES $<TARGET_RUNTIME_DLLS:_triangulate> DESTINATION .)

    # TARGET_RUNTIME_DLLS only resolves directly-linked imported targets, so it
    # misses second-order vcpkg deps (Ceres -> CHOLMOD -> openblas/lapack ->
    # gfortran runtime). Ship the whole vcpkg bin alongside the extension so the
    # external-Ceres runtime is self-contained. (CUDA runtime DLLs live in the
    # toolkit and are added to the DLL search path at import time instead.)
    if(EXTERNAL_CERES_PREFIX)
        file(GLOB _external_dlls "${EXTERNAL_CERES_PREFIX}/bin/*.dll")
        install(FILES ${_external_dlls} DESTINATION .)
    endif()
endif()
