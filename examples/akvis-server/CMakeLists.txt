set(TARGET akvis-server)

set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)

option(SD_SERVER_BUILD_FRONTEND "Build server frontend with pnpm" ON)

set(FRONTEND_DIR "${CMAKE_CURRENT_SOURCE_DIR}/frontend")
set(GENERATED_HTML_HEADER "${FRONTEND_DIR}/dist/gen_index_html.h")

set(HAVE_FRONTEND_BUILD OFF)

if(SD_SERVER_BUILD_FRONTEND AND EXISTS "${FRONTEND_DIR}")
    if(WIN32)
        find_program(PNPM_EXECUTABLE NAMES pnpm.cmd pnpm)
    else()
        find_program(PNPM_EXECUTABLE NAMES pnpm)
    endif()

    if(PNPM_EXECUTABLE)
        message(STATUS "Frontend dir found: ${FRONTEND_DIR}")
        message(STATUS "pnpm found: ${PNPM_EXECUTABLE}")

        set(HAVE_FRONTEND_BUILD ON)

        add_custom_target(${TARGET}_frontend_install
            COMMAND "${PNPM_EXECUTABLE}" --ignore-workspace -C "${FRONTEND_DIR}" install
            WORKING_DIRECTORY "${FRONTEND_DIR}"
            COMMENT "Installing frontend dependencies"
            VERBATIM
        )

        add_custom_target(${TARGET}_frontend_build
            COMMAND "${PNPM_EXECUTABLE}" --ignore-workspace -C "${FRONTEND_DIR}" run build
            WORKING_DIRECTORY "${FRONTEND_DIR}"
            COMMENT "Building frontend"
            VERBATIM
        )

        add_custom_target(${TARGET}_frontend_header
            COMMAND "${PNPM_EXECUTABLE}" --ignore-workspace -C "${FRONTEND_DIR}" run build:header
            WORKING_DIRECTORY "${FRONTEND_DIR}"
            COMMENT "Generating gen_index_html.h"
            VERBATIM
        )

        add_dependencies(${TARGET}_frontend_build ${TARGET}_frontend_install)
        add_dependencies(${TARGET}_frontend_header ${TARGET}_frontend_build)

        add_custom_target(${TARGET}_frontend
            DEPENDS ${TARGET}_frontend_header
        )

        set_source_files_properties("${GENERATED_HTML_HEADER}" PROPERTIES GENERATED TRUE)
    else()
        if(EXISTS "${GENERATED_HTML_HEADER}")
            message(STATUS "pnpm not found; using pre-built frontend header detected at ${GENERATED_HTML_HEADER}")
            set(HAVE_FRONTEND_BUILD ON)
            add_custom_target(${TARGET}_frontend)
        else()
            message(WARNING "pnpm not found; frontend build disabled.")
        endif()
    endif()
else()
    message(STATUS "Frontend disabled or directory not found: ${FRONTEND_DIR}")
endif()

add_executable(${TARGET}
    main.cpp
    runtime.cpp
    async_jobs.cpp
    routes_index.cpp
    routes_akvis.cpp
)
if(APPLE)
    sd_set_macos_rpaths(${TARGET})
endif()

if(HAVE_FRONTEND_BUILD)
    add_dependencies(${TARGET} ${TARGET}_frontend)
    target_sources(${TARGET} PRIVATE "${GENERATED_HTML_HEADER}")
    target_include_directories(${TARGET} PRIVATE "${FRONTEND_DIR}/dist")
    target_compile_definitions(${TARGET} PRIVATE HAVE_INDEX_HTML)
    message(STATUS "HAVE_INDEX_HTML enabled")
else()
    message(STATUS "HAVE_INDEX_HTML disabled")
endif()

install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE stable-diffusion ${CMAKE_THREAD_LIBS_INIT})
if(MSVC)
    target_compile_definitions(${TARGET} PRIVATE _SILENCE_CXX20_U8PATH_DEPRECATION_WARNING)
endif()
if(SD_WEBP)
    target_compile_definitions(${TARGET} PRIVATE SD_USE_WEBP)
    target_link_libraries(${TARGET} PRIVATE webp libwebpmux)
endif()
if(SD_WEBM)
    target_compile_definitions(${TARGET} PRIVATE SD_USE_WEBM)
    target_link_libraries(${TARGET} PRIVATE webm)
endif()

# due to httplib; it contains a pragma for MSVC, but other things need explicit flags
if(WIN32 AND NOT MSVC)
    target_link_libraries(${TARGET} PRIVATE ws2_32)
endif()

target_compile_definitions(${TARGET} PRIVATE AKVIS_NO_QT)
target_compile_features(${TARGET} PUBLIC c_std_11 cxx_std_20)
target_include_directories(${TARGET} PRIVATE
    "$ENV{AKVIS_COMMON}"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_SOURCE_DIR}/src"
)
target_sources(${TARGET} PRIVATE
    "$ENV{AKVIS_COMMON}/Kernel/CrashReporter.cpp"
)

if (WIN32)
    if (MSVC)
        target_compile_options(${TARGET} PUBLIC "/Zc:__cplusplus")
    endif()
    target_include_directories(${TARGET} PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
    add_custom_command(
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/svc_msg.h"
            "${CMAKE_CURRENT_BINARY_DIR}/svc_msg.rc"
            "${CMAKE_CURRENT_BINARY_DIR}/MSG00409.bin"
            "${CMAKE_CURRENT_BINARY_DIR}/MSG00419.bin"
        COMMAND mc.exe ARGS "$ENV{AKVIS_COMMON}/WinService/svc_msg.mc"
        MAIN_DEPENDENCY "$ENV{AKVIS_COMMON}/WinService/svc_msg.mc"
        VERBATIM
    )
    target_sources(${TARGET} PRIVATE
        "win32utils.cpp"
        "${CMAKE_CURRENT_BINARY_DIR}/svc_msg.rc"
        "$ENV{AKVIS_COMMON}/WinService/WinService.cpp"
        "$ENV{AKVIS_COMMON}/Kernel/info.cpp"
        version.rc
    )
    string(REPLACE "-" ";" TEMP_VER ${SDCPP_BUILD_VERSION})
    list(LENGTH TEMP_VER temp_len)
    if(len LESS 2)
        set(SDCPP_VERSION_MAJOR 0)
    else()
        list(GET TEMP_VER 1 SDCPP_VERSION_MAJOR)
    endif()
    message(STATUS "SDCPP_VERSION_MAJOR = ${SDCPP_VERSION_MAJOR}")
    set_property(
        SOURCE version.rc
        APPEND PROPERTY COMPILE_DEFINITIONS
        SDCPP_BUILD_COMMIT=${SDCPP_BUILD_COMMIT}
        SDCPP_BUILD_VERSION=${SDCPP_BUILD_VERSION}
        SDCPP_VERSION_MAJOR=${SDCPP_VERSION_MAJOR}
    )
    target_link_libraries(${TARGET} PRIVATE
        Version.lib
    )
endif()

if (APPLE)
    add_custom_command(TARGET akvis-server POST_BUILD
        COMMAND /Developer/sign_code "$<TARGET_FILE:akvis-server>"  --options runtime -i com.akvis.akvis-server
        COMMENT "Signing macOS binary..."
        VERBATIM
    )
endif()
set_target_properties(${TARGET} PROPERTIES INSTALL_RPATH "$ORIGIN:/usr/local/cuda-12/targets/x86_64-linux/lib:/usr/local/cuda/targets/x86_64-linux/lib:")
