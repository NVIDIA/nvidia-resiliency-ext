include_guard(GLOBAL)
cmake_minimum_required(VERSION 3.31)
cmake_policy(SET CMP0167 NEW)
cmake_policy(SET CMP0168 NEW)

include(GenerateExportHeader)
set(BuildEnvCMAKE_LOCATION "${CMAKE_CURRENT_LIST_DIR}")

# Fix for error
#"CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS-NOTFOUND" -format=p1689 -- /usr/bin/c++ -x c++ ...
#/bin/sh: 1: CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS-NOTFOUND: not found
# https://discourse.cmake.org/t/cmake-3-28-cmake-cxx-compiler-clang-scan-deps-notfound-not-found/9244/2
set(CMAKE_CXX_SCAN_FOR_MODULES 0)

if (UNIX AND NOT ANDROID AND NOT EMSCRIPTEN)
    set(LINUX 1)
endif()
if (IS_DIRECTORY ${BuildEnvCMAKE_LOCATION}/../Format.cmake AND NOT SKIP_FORMAT)
    if (NOT TARGET fix-clang-format)
        add_subdirectory(${BuildEnvCMAKE_LOCATION}/../Format.cmake Format.cmake)
    endif()
endif()

macro(DetectVar varName defaultValue)
    if (DEFINED ENV{${varName}})
        set(${varName} $ENV{${varName}})
    endif()
    if (NOT DEFINED ${varName})
        set(${varName} ${defaultValue})
    endif()
endmacro()

macro(_PrintFlags)
    foreach (flagname
            CMAKE_C_FLAGS CMAKE_CXX_FLAGS
            CMAKE_EXE_LINKER_FLAGS CMAKE_SHARED_LINKER_FLAGS CMAKE_MODULE_LINKER_FLAGS
            CMAKE_INTERPROCEDURAL_OPTIMIZATION)
        foreach(variantstr _INIT
                    ""
                    "_DEBUG"
                    "_RELEASE"
                    "_RELWITHDEBINFO"
                    "_MINSIZEREL")
            set(varname ${flagname}${variantstr})
            message(STATUS "${varname}:${${varname}}")
        endforeach()
    endforeach()

    foreach (varname
            CMAKE_SYSTEM_PROCESSOR CMAKE_HOST_SYSTEM CMAKE_SYSTEM_NAME
            CMAKE_CXX_COMPILER_ID CMAKE_C_COMPILER_ID
            CMAKE_CXX_COMPILER CMAKE_C_COMPILER
            CMAKE_CXX_COMPILER_LINKER_ID CMAKE_C_COMPILER_LINKER_ID
            CMAKE_CXX_LINKER CMAKE_C_LINKER
            CMAKE_CXX_COMPILER_AR CMAKE_C_COMPILER_AR
            CMAKE_CXX_COMPILER_RANLIB CMAKE_C_COMPILER_RANLIB)
         message(STATUS "${varname}: ${${varname}}")
    endforeach()
endmacro()

function(_FixFlags name)
    cmake_parse_arguments("" "" "" "VALUE;EXCLUDE;APPEND" ${ARGN})
    if (NOT _VALUE)
        if (NOT ${name})
            set(_VALUE " ")
        else()
            set(_VALUE ${${name}})
        endif()
    endif()

    set(origlist ${_VALUE})

    string(REPLACE " " ";" origlist ${origlist})

    foreach (val ${origlist})
        list(APPEND cflags ${val})
    endforeach()
    foreach(excl ${_EXCLUDE})
        list(FILTER cflags EXCLUDE REGEX ${excl})
    endforeach()

    list(APPEND cflags ${_APPEND})
    list(REMOVE_DUPLICATES cflags)
    list(JOIN cflags " " cflagsstr)
    if (NOT "${_VALUE}" STREQUAL "${cflagsstr}")
        message(STATUS "${name}: \n\t<== ${_VALUE}\n\t==> ${cflagsstr}")
        set(${name} "${cflagsstr}" PARENT_SCOPE)
    endif()
endfunction()

macro(InitClangDIntellisense)
    get_property(clangd_initialized GLOBAL PROPERTY CLANGD_INITIALIZED)
    if (NOT clangd_initialized)
        set(tmpl "CompileFlags:\n\tCompilationDatabase: \"${CMAKE_CURRENT_BINARY_DIR}\"")
        if (MSVC)
            set(tmpl "CompileFlags:\n\tCompilationDatabase: \"${CMAKE_CURRENT_BINARY_DIR}\"\n\tAdd: [\"-std:c++latest\"]")
        endif()
        if (NOT "${PROJECT_SOURCE_DIR}" STREQUAL "" AND IS_DIRECTORY "${PROJECT_SOURCE_DIR}" AND IS_WRITABLE "${PROJECT_SOURCE_DIR}")
            file(GENERATE OUTPUT "${PROJECT_SOURCE_DIR}/.clangd" CONTENT "${tmpl}")
        endif()
    endif()
    set_property(GLOBAL PROPERTY CLANGD_INITIALIZED ON)
endmacro()

macro(EnableStrictCompilation_Platform_Linux)
endmacro()

macro(EnableStrictCompilation_Platform_EMSCRIPTEN)
    _FixFlags(CMAKE_C_FLAGS APPEND -pthread -Wno-limited-postlink-optimizations -sASYNCIFY)
    # string(APPEND CMAKE_LINKER_FLAGS " -Wl,-u,htonl -Wl,-u,htons")
    #TODO https://github.com/emscripten-core/emscripten/issues/16836
    #list(APPEND extraflags -Wl,-u,htonl -Wl,-u,htons )
    set(Threads_FOUND 1)
    # set(CMAKE_EXECUTABLE_SUFFIX ".html")
    set(CMAKE_CXX_COMPILE_OPTIONS_IPO "-flto=full")
    find_program(NODE_JS_EXECUTABLE NAMES nodejs node)
    if(NODE_JS_EXECUTABLE)
        set(CMAKE_CROSSCOMPILING_EMULATOR ${NODE_JS_EXECUTABLE})
    endif()
endmacro()

macro(EnableStrictCompilation_Platform_ANDROID)
    _FixFlags(CMAKE_CXX_LINK_OPTIONS_IPO EXCLUDE "-fuse-ld=gold")
    _FixFlags(CMAKE_C_LINK_OPTIONS_IPO EXCLUDE "-fuse-ld=gold")
    set(CMAKE_CXX_COMPILE_OPTIONS_IPO "-flto=full")
endmacro()

macro(EnableStrictCompilation_Platform_Windows)
    _FixFlags(CMAKE_C_FLAGS APPEND -DWIN32=1 -D_WINDOWS=1 -DWIN32_LEAN_AND_MEAN=1)
    _FixFlags(CMAKE_C_FLAGS APPEND -DNOMINMAX=1)
    if (DEFINED ENV{INCLUDE})
        include_directories(SYSTEM $ENV{INCLUDE})
    endif()
endmacro()

macro(EnableStrictCompilation_Platform_WindowsStore)
endmacro()

macro(EnableStrictCompilation_Compiler_MSVC)
    set(extraflags
        -external:W3 -external:anglebrackets -external:templates-
        -Wall   # Enable all errors
        -WX     # All warnings as errors
        # /await
        -permissive- # strict compilation
        -EHsc   # C++ Exceptions
        -DWIN32
        -D_WINDOWS
        -DNOMINMAX
        -DWIN32_LEAN_AND_MEAN
        -bigobj
        -guard:cf
        -Zc:__cplusplus

        #suppression list
        /wd4426  # optimization flags changed after including header
        /wd4514  # unreferenced inline function has been removed
        /wd4619  # pragma warning: there is no warning number
        /wd4710  # Function not inlined. VS2019 CRT throws this
        /wd4711  # Function selected for automatic inline. VS2019 CRT throws this
        /wd4738  # storing 32-bit float result in memory, possible loss of performance 10.0.19041.0\ucrt\corecrt_math.h(642)
        /wd4820  # bytes padding added after data member in struct
        /wd4866  # compiler may not enforce left-to-right evaluation order in call to []
        /wd4868  # compiler may not enforce left-to-right evaluation order in braced initializer list
        /wd5039  #  pointer or reference to potentially throwing function passed to 'extern "C"' function under -EHc.
        /wd5045  # Spectre mitigation insertion
        # This is the old behavior and GCC and clang suppress it by default
        # without this std::array will have to be initialized with double braces {{...}}
        # which leaks the internal implementation details of std::array
        /wd5246  # the initialization of a subobject should be wrapped in braces
        /wd5264  # const variable is not used

        # Revisit these with newer VS Releases
        # Revisit with later cmake release. This causes cmake autodetect HAVE_STRUCT_TIMESPEC to fail
        # /wd4255  # The compiler did not find an explicit list of arguments to a function. This warning is for the C compiler only.
    )

    set(exclusions "[-/]W[a-zA-Z1-9]+" "[-/]permissive?" "[-/]external:W?" "[-/]external:anglebrackets?" "[-/]external:templates?")
    link_libraries(WindowsApp.lib rpcrt4.lib onecoreuap.lib kernel32.lib)
    _FixFlags(CMAKE_C_FLAGS     EXCLUDE ${exclusions} APPEND ${extraflags})
    _FixFlags(CMAKE_CXX_FLAGS   EXCLUDE ${exclusions} APPEND ${extraflags})
    # /RTCc rejects code that conforms to the standard, it's not supported by the C++ Standard Library
    # RTCc Reports when a value is assigned to a smaller data type and results in a data loss.
    # RTCs Enables stack frame run-time error checking, as follows:
    # RTCu Reports when a variable is used without having been initialized
    _FixFlags(CMAKE_C_FLAGS_DEBUG APPEND /RTCsu)
    if (DEFINED VCPKG_TARGET_TRIPLET AND DEFINED VCPKG_ROOT AND NOT DEFINED VCPKG_CRT_LINKAGE)
        if (EXISTS "${VCPKG_ROOT}/triplets/${VCPKG_TARGET_TRIPLET}.cmake")
            include("${VCPKG_ROOT}/triplets/${VCPKG_TARGET_TRIPLET}.cmake")
        elseif (EXISTS "${VCPKG_ROOT}/triplets/community/${VCPKG_TARGET_TRIPLET}.cmake")
            include("${VCPKG_ROOT}/triplets/community/${VCPKG_TARGET_TRIPLET}.cmake")
        endif()
    endif()
    if (DEFINED VCPKG_CRT_LINKAGE)
        set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>$<$<STREQUAL:${VCPKG_CRT_LINKAGE},dynamic>:DLL>")
    endif()
endmacro()

macro(EnableStrictCompilation_Platform_MINGW)
    # set(CMAKE_C_USE_RESPONSE_FILE_FOR_INCLUDES   OFF)
    # set(CMAKE_CXX_USE_RESPONSE_FILE_FOR_INCLUDES OFF)

    # TODO : stencil : x64-mingw-static fails linking with the error
    # Disable LTO on mingw for now
    # Investigate if no-lto in vcpkg toolchain could be causing this

    # `_ZThn8_N5boost10wrapexceptINS_6system12system_errorEED1Ev' referenced in section `.rdata$_ZTVN5boost10wrapexceptINS_6system12system_errorEEE' of C:\Users\VSSADM~1\AppData\Local\Temp\cc6jZeRp.ltrans0.ltrans.o: defined in discarded section `.gnu.linkonce.t._ZN5boost10wrapexceptINS_6system12system_errorEED1Ev[_ZThn8_N5boost10wrapexceptINS_6system12system_errorEED1Ev]' of CodegenRuntime/CMakeFiles/codegen_runtime_tests.dir/Test_Interfaces.cpp.obj (symbol from plugin)
    # `_ZThn48_N5boost10wrapexceptINS_6system12system_errorEED0Ev' referenced in section `.rdata$_ZTVN5boost10wrapexceptINS_6system12system_errorEEE' of C:\Users\VSSADM~1\AppData\Local\Temp\cc6jZeRp.ltrans0.ltrans.o: defined in discarded section `.gnu.linkonce.t._ZN5boost10wrapexceptINS_6system12system_errorEED0Ev[_ZThn48_N5boost10wrapexceptINS_6system12system_errorEED0Ev]' of CodegenRuntime/CMakeFiles/codegen_runtime_tests.dir/Test_Interfaces.cpp.obj (symbol from plugin)
    # `_ZThn8_N5boost10wrapexceptISt12out_of_rangeED1Ev' referenced in section `.rdata$_ZTVN5boost10wrapexceptISt12out_of_rangeEE' of C:\Users\VSSADM~1\AppData\Local\Temp\cc6jZeRp.ltrans0.ltrans.o: defined in discarded section `.gnu.linkonce.t._ZN5boost10wrapexceptISt12out_of_rangeED1Ev[_ZThn8_N5boost10wrapexceptISt12out_of_rangeED1Ev]' of CodegenRuntime/CMakeFiles/codegen_runtime_tests.dir/Test_Interfaces.cpp.obj (symbol from plugin)
    # `_ZThn24_N5boost10wrapexceptISt12out_of_rangeED0Ev' referenced in section `.rdata$_ZTVN5boost10wrapexceptISt12out_of_rangeEE' of C:\Users\VSSADM~1\AppData\Local\Temp\cc6jZeRp.ltrans0.ltrans.o: defined in discarded section `.gnu.linkonce.t._ZN5boost10wrapexceptISt12out_of_rangeED0Ev[_ZThn24_N5boost10wrapexceptISt12out_of_rangeED0Ev]' of CodegenRuntime/CMakeFiles/codegen_runtime_tests.dir/Test_Interfaces.cpp.obj (symbol from plugin)

    # 2025-06-21 Turning on LTO for release seems to be causing: undefined reference to `wWinMain'
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE OFF)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO OFF)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL OFF)
    _FixFlags(CMAKE_C_FLAGS APPEND -Wa,-mbig-obj)
    #_FixFlags(CMAKE_CXX_FLAGS APPEND -EHsc)  # C++ Exceptions
endmacro()

macro(EnableStrictCompilation_Platform_APPLE)
    if (CMAKE_CXX_COMPILER_LINKER_ID STREQUAL GNU)
        message(WARNING "GNU linked on apple can sometimes cause issues. Consider using CMAKE_LINKER_TYPE=LLD")
    endif()
    #if ("${CMAKE_LINKER_TYPE}" STREQUAL "" AND "${CMAKE_CXX_COMPILER_ID}" MATCHES "Clang")
    #    find_program(LLVM_LD_EXECUTABLE NAMES "ld.lld" "ld64.lld" "lld")
    #    if (LLVM_LD_EXECUTABLE AND EXISTS "${LLVM_LD_EXECUTABLE}")
    #        message(STATUS "Using lld from ${LLVM_LD_EXECUTABLE} as linker")
    #        set(CMAKE_LINKER_TYPE LLD)
    #    endif()
    #endif()
endmacro()

macro(EnableStrictCompilation_Compiler_ClangORGNU)
    set(extraflags
        # -fPIC via cmake CMAKE_POSITION_INDEPENDENT_CODE
        # -fvisibility=hidden Done via cmake CMAKE_CXX_VISIBILITY_PRESET
        -Wall   # Enable all errors
        -Wextra
        -pedantic
        -pedantic-errors
        # Remove unused code
        -ffunction-sections
        -fdata-sections
        -fexceptions
    )
    set(extracxxflags
        # -std=c++20 via CMAKE_CXX_STANDARD
        # -fvisibility-inlines-hidden via CMAKE_VISIBILITY_INLINES_HIDDEN
    )

    if (CMAKE_CXX_COMPILER_LINKER_ID STREQUAL GNU)
    endif()

    list(APPEND extracxxflags
        #suppression list
        -Wno-ctad-maybe-unsupported
        -Wno-padded # Dont care about auto padding
        -Wno-nrvo # clang-21
    )
    if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "AppleClang" AND NOT CMAKE_CROSSCOMPILING)
        # AppleClang automatically adds /usr/local/include if an explicit sdk path isnt provided
        # including /usr/local/include triggers a Wpoison-include-directories with clang
        execute_process(COMMAND_ERROR_IS_FATAL ANY COMMAND xcrun --show-sdk-path OUTPUT_VARIABLE MACOS_SDK_PATH OUTPUT_STRIP_TRAILING_WHITESPACE)
        list(APPEND extraflags --sysroot="${MACOS_SDK_PATH}")
    endif()

    set(exclusions "[-/]W[a-zA-Z1-9]+")
    _FixFlags(CMAKE_C_FLAGS     EXCLUDE ${exclusions} APPEND ${extraflags})
    _FixFlags(CMAKE_CXX_FLAGS   EXCLUDE ${exclusions} APPEND ${extraflags} ${extracxxflags})
    _FixFlags(CMAKE_CXX_FLAGS_RELEASE EXCLUDE "-O[^3]+" APPEND "-O3")
    _FixFlags(CMAKE_CXX_FLAGS_RELWITHDEBINFO EXCLUDE "-O[^3]+" APPEND "-O3")
    _FixFlags(CMAKE_C_FLAGS_RELEASE EXCLUDE "-O[^3]+" APPEND "-O3")
    _FixFlags(CMAKE_C_FLAGS_RELWITHDEBINFO EXCLUDE "-O[^3]+" APPEND "-O3")
endmacro()

macro(EnableStrictCompilation_Compiler_Clang)
    EnableStrictCompilation_Compiler_ClangORGNU()
    _FixFlags(CMAKE_C_FLAGS APPEND
        -fcxx-exceptions
        -Weverything
        -Wno-weak-vtables # Virtual Classes will actually be virtual
        -Wno-return-std-move-in-c++11 # Rely on guaranteed copy ellisioning
        -Wno-c++98-c++11-c++14-c++17-compat
        -Wno-documentation-unknown-command
        -Wno-covered-switch-default
        -Wno-documentation
        -Wno-unknown-warning-option
        -Wno-unknown-warning
        -Wno-unknown-argument
        -Wno-c99-extensions
        -Wno-c2y-extensions
        -Wno-unused-command-line-argument
        -Wno-c++98-compat # Dont care about c++98 compatibility
        -Wno-c++20-compat
        -Wno-c++20-extensions
        -Wno-c++23-extensions
        -Wno-c++98-compat-pedantic
        -Wno-reserved-identifier # Allow names starting with underscore
        -Wno-reserved-id-macro
        -Wno-unsafe-buffer-usage
        -Wno-disabled-macro-expansion # fmt::print(stderr, ...)
        -Wno-nrvo # clang-21
        -Wno-thread-safety-negative # clang-21
        -Wno-shadow-header # clang-22
        -Wno-lifetime-safety-invalidation # clang-23 https://github.com/llvm/llvm-project/issues/222537
    )
endmacro()

macro(EnableStrictCompilation_Compiler_AppleClang)
    EnableStrictCompilation_Compiler_Clang()
endmacro()

macro(EnableStrictCompilation_Compiler_GNU)
    EnableStrictCompilation_Compiler_ClangORGNU()
    _FixFlags(CMAKE_CXX_FLAGS APPEND -Wno-error=stringop-overflow)
endmacro()

macro(EnableStrictCompilation_Linker_ClangORGNU)
    string(APPEND linker_flags " -Wl,--gc-sections") # Remove unused code sections
    string(APPEND linker_flags " -Wno-error") # GCC LTO can sometimes show warnings
    if (NOT EMSCRIPTEN) # TODO Find a better way to do this
        string(APPEND linker_flags " -Wl,--exclude-libs,ALL") # Exclude all static libs from symbol table
    endif()
    string(APPEND linker_flags " -Wl,--no-whole-archive") # Disable whole archive by

    string(APPEND shlib_linker_flags " -Wl,--no-undefined") # No undefined symbols in shared libraries. aka -Wl,-z,defs
    string(APPEND shlib_linker_flags " -Wl,-no-allow-shlib-undefined") # No undefined symbols in shared libraries
    string(APPEND shlib_linker_flags " -Wl,--as-needed")
    # string(APPEND shlib_linker_flags "-Wl,--unresolved-symbols=ignore-in-shared-libs") # Ignore undefined symbols in shared libs when linking executables
    # string(APPEND shlib_linker_flags " -Wl,--copy-dt-needed-entries") # Copy transitive dependencies of shared libraries. We dont want this
    string(APPEND CMAKE_SHARED_LINKER_FLAGS " ${linker_flags} ${shlib_linker_flags}")
    string(APPEND CMAKE_MODULE_LINKER_FLAGS " ${linker_flags} ${shlib_linker_flags}")
    string(APPEND CMAKE_EXE_LINKER_FLAGS " ${linker_flags}")
endmacro()

macro(EnableStrictCompilation_Linker_LLD)
    EnableStrictCompilation_Linker_ClangORGNU()
endmacro()

macro(EnableStrictCompilation_Linker_GNU)
    EnableStrictCompilation_Linker_ClangORGNU()
endmacro()

macro(EnableStrictCompilation_Linker_AppleClang)
    string(APPEND linker_flags "-Wl,-dead_strip,-dead_strip_dylibs") # Remove unused code sections
    #string(APPEND shlib_linker_flags " -Wl,--no-undefined") # No undefined symbols in shared libraries. aka -Wl,-z,defs
    #string(APPEND shlib_linker_flags " -Wl,-no-allow-shlib-undefined") # No undefined symbols in shared libraries
    #string(APPEND shlib_linker_flags " -Wl,--as-needed")
    #string(APPEND shlib_linker_flags "-Wl,--unresolved-symbols=ignore-in-shared-libs") # Ignore undefined symbols in shared libs when linking executables
    #string(APPEND shlib_linker_flags " -Wl,--copy-dt-needed-entries") # Copy transitive dependencies of shared libraries. We dont want this
    string(APPEND CMAKE_SHARED_LINKER_FLAGS " ${linker_flags} ${shlib_linker_flags}")
    string(APPEND CMAKE_MODULE_LINKER_FLAGS " ${linker_flags} ${shlib_linker_flags}")
    string(APPEND CMAKE_EXE_LINKER_FLAGS " ${linker_flags}")
endmacro()

macro(EnableStrictCompilation_Linker_MSVC)
endmacro()

macro(EnableStrictCompilationDelegate_ what value)
    if (NOT "${value}" STREQUAL "")
        if (COMMAND EnableStrictCompilation_${what}_${value})
            cmake_language(CALL EnableStrictCompilation_${what}_${value})
        else()
            message(FATAL_ERROR "EnableStrictCompilation_${what}_${value} not found")
        endif()
    endif()
endmacro()

macro(EnableStrictCompilation)
    set(CMAKE_CXX_VISIBILITY_PRESET hidden)
    set(CMAKE_C_VISIBILITY_PRESET hidden)
    set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
    set(CMAKE_LINK_WHAT_YOU_USE OFF) # Turning it on passes -Wl-no-as-needed which will link all libraries on the cli
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)

    # We directly enable flto=full on android
    # using this causes build failures
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO ON)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL ON)

    if (CMAKE_CXX_COMPILER_LOADED)
        find_package(Threads)
    endif()
    set(Platform "${CMAKE_SYSTEM_NAME}")
    if (MINGW)
        set(Platform "MINGW")
    endif()
    if (APPLE)
        set(Platform "APPLE")
    endif()
    if (EMSCRIPTEN)
        set(Platform "EMSCRIPTEN")
    endif()

    file(TIMESTAMP "${BuildEnvCMAKE_LOCATION}/BuildEnv.cmake" filetime)
    if ((NOT DEFINED STRICT_COMPILATION_MODE) OR (NOT "${STRICT_COMPILATION_MODE}" STREQUAL "${filetime}"))
        EnableStrictCompilationDelegate_(Platform "${Platform}")
        EnableStrictCompilationDelegate_(Compiler "${CMAKE_CXX_COMPILER_ID}")
        EnableStrictCompilationDelegate_(Linker "${CMAKE_CXX_COMPILER_LINKER_ID}")
        _FixFlags(CMAKE_CXX_FLAGS APPEND ${CMAKE_C_FLAGS})
        _PrintFlags()
    endif()
    set(STRICT_COMPILATION_MODE "${filetime}")
endmacro()

function(EnableDeveloperMode)
    if (EMSCRIPTEN)
        return()
    endif()
    _FixFlags(CMAKE_C_FLAGS APPEND -Werror)
    _FixFlags(CMAKE_CXX_FLAGS APPEND -Werror)
endfunction()

function(InitClangTidy)
    if (CMAKE_CROSSCOMPILING OR NOT "${CMAKE_CXX_COMPILER_ID}" MATCHES Clang)
        return()
    endif()
    DetectVar(CLANG_TIDY_MODE "DISABLED")
    if (NOT DEFINED CLANG_TIDY_EXECUTABLE)
        find_program(CLANG_TIDY_EXECUTABLE NAMES "clang-tidy")
    endif()
    if("${CLANG_TIDY_EXECUTABLE}" STREQUAL "CLANG_TIDY_EXECUTABLE-NOTFOUND")
        return()
    endif()
    if ("${CLANG_TIDY_MODE}" STREQUAL "FIX")
        set(CMAKE_CXX_CLANG_TIDY ${CLANG_TIDY_EXECUTABLE} -fix)
    elseif("${CLANG_TIDY_MODE}" STREQUAL "AGGRESSIVE-FIX")
        set(CMAKE_CXX_CLANG_TIDY ${CLANG_TIDY_EXECUTABLE} -fix -fix-errors -fix-notes)
    elseif("${CLANG_TIDY_MODE}" STREQUAL "CHECK")
        set(CMAKE_CXX_CLANG_TIDY ${CLANG_TIDY_EXECUTABLE})
    elseif("${CLANG_TIDY_MODE}" STREQUAL "DISABLED")
        unset(CMAKE_CXX_CLANG_TIDY CACHE)
    else()
        message(FATAL_ERROR "Unknown CLANG_TIDY_MODE=${CLANG_TIDY_MODE}. Only CHECK FIX, AGGRESSIVE-FIX, DISABLED supported")
    endif()
endfunction()

macro (SupressWarningForFile f)
    message(STATUS "Suppressing Warnings for ${f}")
    if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "MSVC")
        set_source_files_properties("${f}" PROPERTIES COMPILE_FLAGS "/W3")
    elseif((${CMAKE_CXX_COMPILER_ID} MATCHES Clang) OR (${CMAKE_CXX_COMPILER_ID} STREQUAL GNU))
        set_source_files_properties("${f}" PROPERTIES COMPILE_FLAGS "-Wno-error -w")
    else()
        message(FATAL_ERROR "Unknown compiler : ${CMAKE_CXX_COMPILER_ID}")
    endif()
endmacro()

macro (SupressLintingForTarget targetName)
    if (TARGET ${targetName})
        set_target_properties(${targetName} PROPERTIES
            C_CLANG_TIDY ""
            CXX_CLANG_TIDY ""
        )
    endif()
endmacro()

macro (SupressWarningForTarget targetName)
    if (TARGET ${targetName})
        get_target_property(tgttype ${targetName} TYPE)
        if (NOT "${tgttype}" STREQUAL INTERFACE_LIBRARY)
            message(STATUS "Suppressing Warnings for ${targetName}::${tgttype}")
            if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "MSVC")
                target_compile_options(${targetName} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-external:W0 -W0 -WX->)
                target_compile_options(${targetName} PRIVATE $<$<COMPILE_LANGUAGE:C>:-external:W0 -W0 -WX- >)
            elseif((${CMAKE_CXX_COMPILER_ID} MATCHES Clang) OR (${CMAKE_CXX_COMPILER_ID} STREQUAL GNU))
                target_compile_options(${targetName} PRIVATE -Wno-error -w)
            else()
                message(FATAL_ERROR "Unknown compiler : ${CMAKE_CXX_COMPILER_ID}")
            endif()
        endif()
    endif()
endmacro()

function(init_submodule path)
    cmake_parse_arguments("" "" "SUBMODULE_DIRECTORY" "" ${ARGN})
    set(srcdir "${CMAKE_CURRENT_SOURCE_DIR}")
    if (DEFINED _SUBMODULE_DIRECTORY)
        set(srcdir "${_SUBMODULE_DIRECTORY}")
    elseif (DEFINED INIT_SUBMODULE_DIRECTORY)
        set(srcdir "${INIT_SUBMODULE_DIRECTORY}")
    endif()
    if ((IS_DIRECTORY "${srcdir}/${path}"))
        file(GLOB files "${srcdir}/${path}/*")
        if (NOT "${files}" STREQUAL "")
            return()
        endif()
    endif()
    find_package(Git QUIET REQUIRED)
    message(STATUS "Submodule Update: ${srcdir}/${path}")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" submodule update --init --recursive --single-branch "${path}"
        WORKING_DIRECTORY "${srcdir}"
        COMMAND_ERROR_IS_FATAL ANY
    )
endfunction()
