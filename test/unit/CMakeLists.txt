find_package(Threads REQUIRED)
find_package(GTest QUIET)

if (NOT TARGET GTest::gtest_main)
	set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
	set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
	add_subdirectory("${CMAKE_SOURCE_DIR}/submodules/imvis/submodules/googletest" "${CMAKE_BINARY_DIR}/googletest" EXCLUDE_FROM_ALL)
endif ()

create_test(
	NAME ConservationLawsTests
	SOURCES
		BurgersTests.cpp
		Euler1DTests.cpp
		Euler2DTests.cpp
		ConvergenceTests.cpp
	DEPENDENCIES ConservationLawsLib
	SYSTEM_DEPENDENCIES GTest::gtest_main
)
