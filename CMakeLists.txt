include_guard()

cmake_minimum_required(VERSION 3.28)
project(SystemsOfConservationLaws VERSION 1.0.0 LANGUAGES C CXX)

if (LANGUAGES_USE_CUDA)
	set(_socl_default_cuda ON)
else ()
	set(_socl_default_cuda OFF)
endif ()

option(SOCL_USE_CUDA "Enable CUDA backend via LinearAlgebra / PdeFiniteDifferenceSolver" ${_socl_default_cuda})
option(SOCL_BUILD_VIEWER "Build interactive ImVis ConservationViewer application" ON)

if (SOCL_USE_CUDA)
	set(LANGUAGES_USE_CUDA ON)
	set(LA_USE_CUDA ON CACHE BOOL "" FORCE)
	set(PDE_USE_CUDA ON CACHE BOOL "" FORCE)
	set(IMVIS_USE_CUDA ON CACHE BOOL "" FORCE)
else ()
	set(LA_USE_CUDA OFF CACHE BOOL "" FORCE)
	set(PDE_USE_CUDA OFF CACHE BOOL "" FORCE)
	set(IMVIS_USE_CUDA OFF CACHE BOOL "" FORCE)
endif ()

set(IMVIS_USE_LINEAR_ALGEBRA ON CACHE BOOL "" FORCE)
set(IMVIS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/All.cmake)

add_subdirectory(submodules/LinearAlgebra EXCLUDE_FROM_ALL)
if (SOCL_BUILD_VIEWER)
	add_subdirectory(submodules/imvis EXCLUDE_FROM_ALL)
endif ()
add_subdirectory(submodules/PdeFiniteDifferenceSolver/PdeSolver EXCLUDE_FROM_ALL)

add_library(ConservationLawsLib INTERFACE)
target_include_directories(ConservationLawsLib INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ConservationLawsLib INTERFACE PdeSolver LinearAlgebra)

if (SOCL_USE_CUDA)
	create_cuda_library(
		NAME ConservationLawsCudaKernels
		SOURCES
			ConservationLaws/Kernels/Device/EulerKernels.cu
		DEPENDENCIES
			PUBLIC PdeSolver LinearAlgebra
		PUBLIC_INCLUDE_DIRECTORIES
			${CMAKE_CURRENT_SOURCE_DIR}
	)
	target_compile_definitions(ConservationLawsLib INTERFACE SOCL_USE_CUDA=1)
	target_link_libraries(ConservationLawsLib INTERFACE ConservationLawsCudaKernels)
endif ()

if (SOCL_BUILD_VIEWER AND TARGET ImVis)
	add_subdirectory(apps)
endif ()

if (PROJECT_IS_TOP_LEVEL AND CMAKE_TESTING_ENABLED)
	add_subdirectory(test)
endif ()
