cmake_minimum_required(VERSION 3.16)
project(LandslideAligner LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs features2d calib3d)

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/app.rc ${CMAKE_CURRENT_BINARY_DIR}/app.rc COPYONLY)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/app.manifest ${CMAKE_CURRENT_BINARY_DIR}/app.manifest COPYONLY)

add_executable(LandslideAligner WIN32
    main_win32.c
    ba_solver.c
    align_core.cpp
    displacement_report.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/app.rc
)

target_include_directories(LandslideAligner PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

target_compile_definitions(LandslideAligner PRIVATE
    UNICODE
    _UNICODE
    WIN32_LEAN_AND_MEAN
    NOMINMAX
)

target_compile_options(LandslideAligner PRIVATE
    -O2
    -ffunction-sections
    -fdata-sections
)

target_link_libraries(LandslideAligner PRIVATE
    ${OpenCV_LIBS}
    comctl32
    comdlg32
    shell32
    ole32
    uuid
    gdi32
    user32
    shlwapi
    m
)

if(MINGW)
    target_link_options(LandslideAligner PRIVATE
        -s
        -Wl,--gc-sections
        -static
        -static-libgcc
        -static-libstdc++
        -mwindows
        -municode
    )
endif()
