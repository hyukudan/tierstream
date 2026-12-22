cmake_minimum_required(VERSION 3.20)
project(tierstream VERSION 0.2.0 LANGUAGES C CXX)

# Options. The strix-stream names (SS_*) still work for one release: a given SS_X seeds TS_X's default.
foreach(opt CUDA HIP TESTS MUTATION_NO_SRC_WAIT)
  if(DEFINED SS_${opt} AND NOT DEFINED TS_${opt})
    message(STATUS "tierstream: SS_${opt}=${SS_${opt}} -> TS_${opt} (the SS_* option names are kept for one release)")
    set(TS_${opt} ${SS_${opt}} CACHE BOOL "")
  endif()
endforeach()
option(TS_CUDA "Build the CUDA backend" OFF)
option(TS_HIP "Build the HIP backend (Strix Halo, unified memory)" OFF)
option(TS_TESTS "Build the tests" ON)
option(TS_RENAME_GATES "Also build and run the pre-rename (4dc53b0) C++ tests unchanged (needs git)" OFF)
option(TS_ADAPTIVE "Build the adaptive memory plan (usage table, tier solver; include/tierstream/ts_adapt.h, ts-adapt)" ON)
option(TS_MUTATION_NO_SRC_WAIT "Test-only mutation: drop the exclusive same-forward source wait (must fail the CUDA test)" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/W4> $<$<COMPILE_LANGUAGE:C,CXX>:/WX>
                      $<$<COMPILE_LANGUAGE:C,CXX>:/EHsc> $<$<COMPILE_LANGUAGE:C,CXX>:/wd4324>
                      $<$<COMPILE_LANGUAGE:CXX>:/permissive->)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-Wall> $<$<COMPILE_LANGUAGE:C,CXX>:-Wextra>
                      $<$<COMPILE_LANGUAGE:C,CXX>:-Werror> $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-missing-field-initializers>)
endif()

find_package(Threads REQUIRED)

add_library(tierstream STATIC
  src/json.cpp
  src/toml.cpp
  src/xxh64.cpp
  src/sha256.cpp
  src/desc.cpp
  src/plan.cpp
  src/budget.cpp
  src/devprof.cpp
  src/devprof_class.cpp
  src/devprof_plan.cpp
  src/devprof_linux.cpp
  src/devprof_hip.cpp
  src/devprof_cuda.cpp
  src/recipe.cpp
  src/recipe_resolve.cpp
  src/recipe_run.cpp
  src/components.cpp
  src/place.cpp
  src/placement_io.cpp
  src/solve.cpp
  src/resident_set.cpp
  src/file_reader.cpp
  src/raw_file.cpp
  src/stripe_manifest.cpp
  src/mfile.cpp
  src/pack.cpp
  src/pack_capi.cpp
  src/backend_cpu.cpp
  src/dg_core.cpp
  src/dg_lease.cpp
  src/dg_prior.cpp
  src/dg_score.cpp
  src/dg_service.cpp
  src/dg_load.cpp
  src/dg_layout.cpp
  src/dg_ctx.cpp
  src/stream_ctx.cpp
  src/capi.cpp
  src/ts_api.cpp
  src/adapt_usage.cpp)
target_include_directories(tierstream PUBLIC include PRIVATE src)
target_link_libraries(tierstream PUBLIC Threads::Threads)
option(STRIX_TS_IO_URING "Use liburing for Linux direct reads when available" ON)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND STRIX_TS_IO_URING)
  find_path(URING_INCLUDE_DIR liburing.h)
  find_library(URING_LIBRARY uring)
  if(URING_INCLUDE_DIR AND URING_LIBRARY)
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_INCLUDES "${URING_INCLUDE_DIR}")
    set(CMAKE_REQUIRED_LIBRARIES "${URING_LIBRARY}")
    check_cxx_source_compiles("#include <liburing.h>
      int main() {
        io_uring ring{};
        io_uring_sqe sqe{};
        io_uring_prep_read(&sqe, 0, nullptr, 0, 0);
        return io_uring_queue_init(16, &ring, 0);
      }" STRIX_TS_HAVE_IO_URING)
    cmake_pop_check_state()
    if(STRIX_TS_HAVE_IO_URING)
      target_compile_definitions(tierstream PRIVATE STRIX_TS_HAVE_IO_URING=1)
      target_include_directories(tierstream PRIVATE "${URING_INCLUDE_DIR}")
      target_link_libraries(tierstream PRIVATE "${URING_LIBRARY}")
      set(ts_uring_link "${URING_LIBRARY}")  # also needed by consumers linking the archive by path
    endif()
  endif()
endif()
target_link_libraries(tierstream PUBLIC ${CMAKE_DL_LIBS})  # device profiles load HIP / CUDA / NVML at run time
if(WIN32)
  target_link_libraries(tierstream PUBLIC avrt winmm bcrypt)  # service thread boost and incremental SHA-256
endif()
# One release of the rename: the old CMake target name, and the old archive file next to the new one (engine build
# scripts link strix_stream.lib / libstrix_stream.a by path).
add_library(strix_stream ALIAS tierstream)
# The copy is a step of the library's own build, so every build of tierstream (targeted or not, any configuration)
# refreshes it, in the directory of that configuration's archive.
# Computed as CMake places the archive (BYPRODUCTS cannot name the target's own $<TARGET_FILE_DIR>): the target's
# ARCHIVE_OUTPUT_DIRECTORY_<CONFIG> as given, else ARCHIVE_OUTPUT_DIRECTORY (+ /<CONFIG> under a multi-config
# generator unless it holds a generator expression), else the binary directory (+ /<CONFIG> likewise). Both
# properties are initialized from the CMAKE_* variables when the target is created. CTest ts-old-archive-location
# checks the result against $<TARGET_FILE_DIR:tierstream>.
# A relative directory is read against the binary directory, as CMake does. When the directory holds a generator
# expression its absoluteness is only known once evaluated, so it is decided by $<PATH:IS_ABSOLUTE> (CMake 3.24+).
function(ts_absolute_dir out d)
  string(GENEX_STRIP "${d}" plain)
  if(plain STREQUAL d)
    if(NOT IS_ABSOLUTE "${d}")
      set(d ${CMAKE_CURRENT_BINARY_DIR}/${d})
    endif()
  elseif(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(d "$<IF:$<PATH:IS_ABSOLUTE,${d}>,${d},${CMAKE_CURRENT_BINARY_DIR}/${d}>")
  else()
    message(FATAL_ERROR "tierstream: an archive output directory with a generator expression needs CMake 3.24+ "
                        "(the strix_stream archive copy must know where the archive is)")
  endif()
  set(${out} "${d}" PARENT_SCOPE)
endfunction()
get_property(ts_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(ts_multi_config)
  set(ts_configs ${CMAKE_CONFIGURATION_TYPES})
else()
  set(ts_configs ${CMAKE_BUILD_TYPE})
endif()
get_target_property(ts_generic_dir tierstream ARCHIVE_OUTPUT_DIRECTORY)
set(ts_archive_dir "")
foreach(cfg ${ts_configs})
  string(TOUPPER ${cfg} ucfg)
  get_target_property(d tierstream ARCHIVE_OUTPUT_DIRECTORY_${ucfg})
  if(NOT d)
    if(ts_generic_dir)
      set(d ${ts_generic_dir})
    else()
      set(d ${CMAKE_CURRENT_BINARY_DIR})
    endif()
    string(GENEX_STRIP "${d}" d_plain)
    if(ts_multi_config AND d_plain STREQUAL d)
      string(APPEND d "/${cfg}")
    endif()
  endif()
  ts_absolute_dir(d "${d}")
  if(ts_multi_config)
    string(APPEND ts_archive_dir "$<$<CONFIG:${cfg}>:${d}>")
  else()
    set(ts_archive_dir ${d})
  endif()
endforeach()
if(ts_archive_dir STREQUAL "")  # single-config with no CMAKE_BUILD_TYPE
  if(ts_generic_dir)
    set(ts_archive_dir ${ts_generic_dir})
  else()
    set(ts_archive_dir ${CMAKE_CURRENT_BINARY_DIR})
  endif()
  ts_absolute_dir(ts_archive_dir "${ts_archive_dir}")
endif()
set(TS_OLD_ARCHIVE ${ts_archive_dir}/${CMAKE_STATIC_LIBRARY_PREFIX}strix_stream${CMAKE_STATIC_LIBRARY_SUFFIX})
add_custom_command(TARGET tierstream POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:tierstream> ${TS_OLD_ARCHIVE}
  BYPRODUCTS ${TS_OLD_ARCHIVE}
  COMMENT "tierstream: the strix_stream archive name (kept for one release)")

if(TS_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89 120)  # RTX 4090, RTX PRO 6000
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  find_package(CUDAToolkit REQUIRED)
  target_sources(tierstream PRIVATE src/backend_cuda.cpp src/dg_kernels.cu)
  # the target exists before CUDA is enabled: its CUDA_ARCHITECTURES was not initialized from the variable
  set_target_properties(tierstream PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  target_compile_definitions(tierstream PRIVATE SS_WITH_CUDA=1)
  if(TS_MUTATION_NO_SRC_WAIT)
    target_compile_definitions(tierstream PRIVATE SS_MUTATION_NO_SRC_WAIT=1)
  endif()
  target_link_libraries(tierstream PUBLIC CUDA::cudart CUDA::cuda_driver)  # cuStreamWriteValue32 (device-gated)
endif()

if(TS_HIP)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx1151)  # Strix Halo
  endif()
  enable_language(HIP)
  find_package(hip REQUIRED)
  set(CMAKE_HIP_STANDARD 17)
  set_target_properties(tierstream PROPERTIES HIP_STANDARD 17 HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}")
  target_sources(tierstream PRIVATE src/backend_hip.cpp src/dg_ctx_hip.cpp src/dg_kernels.hip)
  target_compile_definitions(tierstream PRIVATE SS_WITH_HIP=1)
  target_link_libraries(tierstream PUBLIC hip::host)
endif()

# Adaptive memory plan (additive: nothing runs unless called; the usage hook in the context is off until attached).
if(TS_ADAPTIVE)
  target_sources(tierstream PRIVATE src/adapt_sim.cpp src/adapt_solve.cpp src/adapt_capi.cpp)
  add_executable(ts-adapt tools/ts_adapt.cpp)
  target_include_directories(ts-adapt PRIVATE src)
  target_link_libraries(ts-adapt PRIVATE tierstream)
endif()

# Tools: the new names, and the old ones (same sources, each printing its own name) for one release.
foreach(name ts-plan ss-plan)
  add_executable(${name} tools/ts_plan.cpp)
  target_compile_definitions(${name} PRIVATE TS_TOOL_NAME="${name}")
  target_link_libraries(${name} PRIVATE tierstream)
endforeach()
foreach(name ts-recipe ss-recipe)
  add_executable(${name} tools/ts_recipe.cpp)
  target_compile_definitions(${name} PRIVATE TS_TOOL_NAME="${name}")
  target_include_directories(${name} PRIVATE src)
  target_link_libraries(${name} PRIVATE tierstream)
endforeach()

add_executable(ts-devprof tools/ts_devprof.cpp)
target_link_libraries(ts-devprof PRIVATE tierstream)
add_executable(ts-pack tools/ts_pack.cpp)
target_include_directories(ts-pack PRIVATE src)
target_link_libraries(ts-pack PRIVATE tierstream)

add_executable(ts-stripe tools/ts_stripe.cpp)
target_include_directories(ts-stripe PRIVATE src)
target_link_libraries(ts-stripe PRIVATE tierstream)

# Read microbenchmark (NVMe -> host through ss_mfile); the CUDA build adds ts-vram-bench (-> pinned -> device) from
# the same source.
add_executable(ts-read-bench tools/ts_vram_bench.cpp)
target_compile_definitions(ts-read-bench PRIVATE TS_TOOL_NAME="ts-read-bench")
target_include_directories(ts-read-bench PRIVATE src)
target_link_libraries(ts-read-bench PRIVATE tierstream)
if(TS_CUDA)
  add_executable(ts-vram-bench tools/ts_vram_bench.cpp)
  target_compile_definitions(ts-vram-bench PRIVATE TS_TOOL_NAME="ts-vram-bench" TS_VRAM_CUDA=1)
  target_include_directories(ts-vram-bench PRIVATE src)
  target_link_libraries(ts-vram-bench PRIVATE tierstream CUDA::cudart)
endif()

if(TS_TESTS)
  enable_testing()
  add_executable(ts-bench-dg-scored tests/bench_dg_scored.cpp)
  target_include_directories(ts-bench-dg-scored PRIVATE src)
  target_link_libraries(ts-bench-dg-scored PRIVATE tierstream)
  add_executable(ts-test-stripe tests/test_ts_stripe.cpp)
  target_include_directories(ts-test-stripe PRIVATE src)
  target_link_libraries(ts-test-stripe PRIVATE tierstream)
  add_test(NAME stripe-tool COMMAND ts-test-stripe ${CMAKE_CURRENT_BINARY_DIR}/stripe-tool-test $<TARGET_FILE:ts-stripe>)
  set_tests_properties(stripe-tool PROPERTIES TIMEOUT 30)
  add_executable(ts-test-read-bench tests/test_read_bench.cpp)
  target_include_directories(ts-test-read-bench PRIVATE src)
  target_link_libraries(ts-test-read-bench PRIVATE tierstream)
  add_test(NAME read-bench COMMAND ts-test-read-bench $<TARGET_FILE:ts-read-bench>)
  set_tests_properties(read-bench PROPERTIES TIMEOUT 60)
  if(TS_ADAPTIVE)
    add_executable(ts-test-adapt tests/test_adapt.cpp)
    target_include_directories(ts-test-adapt PRIVATE src)
    target_link_libraries(ts-test-adapt PRIVATE tierstream)
    add_test(NAME adapt COMMAND ts-test-adapt WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
  foreach(t moe-tiers residency-seed core runtime recipe exclusive readahead snapshot mfile source-file strix-ep2 nemochonk-recipe place)
    string(REPLACE "-" "_" f ${t})
    add_executable(ts-test-${t} tests/test_${f}.cpp)
    target_include_directories(ts-test-${t} PRIVATE src)
    target_link_libraries(ts-test-${t} PRIVATE tierstream)
  endforeach()
  add_test(NAME moe-tiers COMMAND ts-test-moe-tiers)
  add_test(NAME residency-seed COMMAND ts-test-residency-seed)
  add_test(NAME hotpin-exclusive-refill COMMAND ts-test-dg dg_hotpin_exclusive_refill)
  add_test(NAME fixed-residents COMMAND ts-test-dg dg_fixed_residents)
  add_test(NAME nemochonk-recipe COMMAND ts-test-nemochonk-recipe)
  add_test(NAME strix-ep2 COMMAND ts-test-strix-ep2)
  add_test(NAME core COMMAND ts-test-core)
  add_test(NAME runtime COMMAND ts-test-runtime)
  add_test(NAME recipe COMMAND ts-test-recipe WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME exclusive COMMAND ts-test-exclusive)
  add_test(NAME readahead COMMAND ts-test-readahead)
  add_test(NAME snapshot COMMAND ts-test-snapshot)
  add_test(NAME mfile COMMAND ts-test-mfile)
  add_test(NAME source-file COMMAND ts-test-source-file)
  set_tests_properties(source-file PROPERTIES TIMEOUT 30)
  add_executable(ts-test-pack tests/test_pack.cpp)
  target_include_directories(ts-test-pack PRIVATE src)
  target_link_libraries(ts-test-pack PRIVATE tierstream)
  add_test(NAME pack COMMAND ts-test-pack ${CMAKE_CURRENT_BINARY_DIR}/pack-test $<TARGET_FILE:ts-pack>
           $<TARGET_FILE:ts-stripe>)
  set_tests_properties(pack PROPERTIES TIMEOUT 120)
  add_test(NAME ordered_gateup_spans COMMAND ts-test-dg-load ordered_gateup_spans)
  add_test(NAME spec_deferred_admit COMMAND ts-test-dg spec_deferred_admit)
  add_test(NAME dg-matrix-prefix COMMAND ts-test-dg-load dg_matrix_prefix_generation_and_fences)
  add_test(NAME dg-running-promotion COMMAND ts-test-dg-load dg_running_promotion_keeps_cursor)
  add_test(NAME dg-fragment-priority COMMAND ts-test-dg-load dg_isolated_fragment_priority_and_accounting)
  foreach(t dg dg-service dg-open dg-load budget devprof devprof-linux devprof-cuda)
    string(REPLACE "-" "_" f ${t})
    add_executable(ts-test-${t} tests/test_${f}.cpp)
    target_include_directories(ts-test-${t} PRIVATE src)
    target_link_libraries(ts-test-${t} PRIVATE tierstream)
    add_test(NAME ${t} COMMAND ts-test-${t})
  endforeach()

  add_test(NAME dg_prune_landings_test COMMAND ts-test-dg dg_prune_landings_test)
  add_test(NAME dg_shadow_probe_pipeline_test COMMAND ts-test-dg-service dg_shadow_probe_pipeline_test)
  set_tests_properties(devprof PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})  # reads profiles/*.json
  add_test(NAME devprof-tool COMMAND ts-devprof --root ${CMAKE_CURRENT_SOURCE_DIR}/profiles --no-runtime --no-env
                                     --no-cache --budget)
  set_tests_properties(devprof-tool PROPERTIES WILL_FAIL ON)  # no device under that root: refused, rc 1
  add_test(NAME devprof-tool-usage COMMAND ts-devprof --bogus)
  set_tests_properties(devprof-tool-usage PROPERTIES PASS_REGULAR_EXPRESSION "unknown argument --bogus")
  add_test(NAME place COMMAND ts-test-place WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(ts-test-capi tests/test_capi.c)
  target_link_libraries(ts-test-capi PRIVATE tierstream)
  set_target_properties(ts-test-capi PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME capi COMMAND ts-test-capi)

  # The rename's compatibility gates.
  # (1) the new header: both inclusion orders, member names, token pasting, C++ type identity, every ts_ wrapper
  add_executable(ts-test-names-c tests/test_ts_names.c)
  target_link_libraries(ts-test-names-c PRIVATE tierstream)
  set_target_properties(ts-test-names-c PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME ts-names-c COMMAND ts-test-names-c)
  add_executable(ts-test-names-cpp tests/test_ts_names.cpp)
  target_include_directories(ts-test-names-cpp PRIVATE tests)
  target_link_libraries(ts-test-names-cpp PRIVATE tierstream)
  add_test(NAME ts-names-cpp COMMAND ts-test-names-cpp)
  # (2) an unchanged pre-rename C test (the old header only) linked by FILE PATH against the old archive name
  add_executable(ts-test-old-abi tests/test_capi.c)
  add_dependencies(ts-test-old-abi tierstream)
  target_include_directories(ts-test-old-abi PRIVATE include)
  set(ts_old_abi_deps Threads::Threads ${ts_uring_link})  # what an engine linking the file links itself
  if(WIN32)
    list(APPEND ts_old_abi_deps avrt winmm bcrypt)
  endif()
  if(TS_CUDA)
    list(APPEND ts_old_abi_deps CUDA::cudart CUDA::cuda_driver)
  endif()
  if(TS_HIP)
    list(APPEND ts_old_abi_deps hip::host)
  endif()
  # by full path, in the directory the library really is in (never a bare name, which a linker reads as -l)
  target_link_libraries(ts-test-old-abi PRIVATE
    $<TARGET_FILE_DIR:tierstream>/${CMAKE_STATIC_LIBRARY_PREFIX}strix_stream${CMAKE_STATIC_LIBRARY_SUFFIX}
    ${ts_old_abi_deps})
  set_target_properties(ts-test-old-abi PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME ts-old-abi COMMAND ts-test-old-abi)
  # the copy is where the library really is, and identical to it
  add_test(NAME ts-old-archive-location
           COMMAND ${CMAKE_COMMAND} -E compare_files $<TARGET_FILE:tierstream>
                   $<TARGET_FILE_DIR:tierstream>/${CMAKE_STATIC_LIBRARY_PREFIX}strix_stream${CMAKE_STATIC_LIBRARY_SUFFIX})
  # (3) ts.h is generated from ss.h: regenerate and compare
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_FOUND)
    add_test(NAME stripe-ranges-v3 COMMAND ${Python3_EXECUTABLE}
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stripe_ranges_v3.py $<TARGET_FILE:ts-test-stripe>)
    add_test(NAME ts-header-generated
             COMMAND ${Python3_EXECUTABLE} tools/gen_ts_header.py --check
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME ts-old-symbols
             COMMAND ${Python3_EXECUTABLE} tools/check_old_symbols.py $<TARGET_FILE:tierstream>
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
  # (4) the old tool names keep their exact error prefix (hyperloom strips "ss-recipe: ")
  add_test(NAME ts-prefix-ss-recipe COMMAND ss-recipe validate no-such-file.toml)
  set_tests_properties(ts-prefix-ss-recipe PROPERTIES PASS_REGULAR_EXPRESSION "^ss-recipe: recipe: cannot open recipe no-such-file.toml")
  add_test(NAME ts-prefix-ss-recipe-usage COMMAND ss-recipe)
  set_tests_properties(ts-prefix-ss-recipe-usage PROPERTIES PASS_REGULAR_EXPRESSION "^ss-recipe: ")
  # ss-plan prints what strix-stream's ss-plan printed (no prefix; checked against a reference
  # comparison); ts-plan prefixes every diagnostic.
  add_test(NAME ts-prefix-ss-plan COMMAND ss-plan)
  set_tests_properties(ts-prefix-ss-plan PROPERTIES PASS_REGULAR_EXPRESSION "^usage: ss-plan ")
  add_test(NAME ts-prefix-ss-plan-open COMMAND ss-plan no-such-file.json --device-gib 1)
  set_tests_properties(ts-prefix-ss-plan-open PROPERTIES PASS_REGULAR_EXPRESSION "^descriptor: ")
  add_test(NAME ts-prefix-ts-plan COMMAND ts-plan)
  set_tests_properties(ts-prefix-ts-plan PROPERTIES PASS_REGULAR_EXPRESSION "^ts-plan: usage: ts-plan ")
  add_test(NAME ts-prefix-ts-plan-arg COMMAND ts-plan d.json --bogus)
  set_tests_properties(ts-prefix-ts-plan-arg PROPERTIES PASS_REGULAR_EXPRESSION "^ts-plan: unknown argument --bogus")
  add_test(NAME ts-prefix-ts-plan-value COMMAND ts-plan d.json --ring)
  set_tests_properties(ts-prefix-ts-plan-value PROPERTIES PASS_REGULAR_EXPRESSION "^ts-plan: --ring needs a value")
  add_test(NAME ts-prefix-ts-plan-open COMMAND ts-plan no-such-file.json --device-gib 1)
  set_tests_properties(ts-prefix-ts-plan-open PROPERTIES PASS_REGULAR_EXPRESSION "^ts-plan: descriptor: ")
  add_test(NAME ts-prefix-ts-recipe COMMAND ts-recipe validate no-such-file.toml)
  set_tests_properties(ts-prefix-ts-recipe PROPERTIES PASS_REGULAR_EXPRESSION "^ts-recipe: recipe: cannot open recipe no-such-file.toml")
  # (5) the ss:: bridge for translation units built against src/ (minimax/rtx-prefill-ss calls ss::xxh64)
  add_executable(ts-test-ss-bridge tests/test_ss_bridge.cpp)
  target_include_directories(ts-test-ss-bridge PRIVATE src)
  target_link_libraries(ts-test-ss-bridge PRIVATE tierstream)
  add_test(NAME ts-ss-bridge COMMAND ts-test-ss-bridge)

  # Shipped example recipes: each must validate; each structural negative fixture must be refused. The six
  # citation-only fixtures (x-* keys, which the core never reads) are checked by recipes/examples/validate_v1.py.
  file(GLOB ts_example_recipes RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
       recipes/examples/*.toml recipes/examples/pending/*.toml)
  foreach(r ${ts_example_recipes})
    add_test(NAME "example:${r}" COMMAND ts-recipe validate ${r} WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endforeach()
  if(Python3_FOUND)
    add_test(NAME placement-io-cli
             COMMAND ${Python3_EXECUTABLE} -I tests/test_placement_io_cli.py $<TARGET_FILE:ts-recipe> ${CMAKE_CURRENT_SOURCE_DIR}
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME place-cli-round-trip
             COMMAND ${Python3_EXECUTABLE} -I tests/test_place_cli.py $<TARGET_FILE:ts-recipe> ${CMAKE_CURRENT_SOURCE_DIR}
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
  # ts-recipe place on the contract's §2.5 recipe (placement-v1 out), and its PRO-only refusal (exit 1, units short).
  add_test(NAME place-cli COMMAND ts-recipe place tests/data/placement/cli-recipe.toml --route decode_rtx
           --probe tests/data/placement/cli-probe.json --components tests/data/placement/cli-components.json
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(place-cli PROPERTIES PASS_REGULAR_EXPRESSION "\"placement_sha256\":\"[0-9a-f]+\"")
  add_test(NAME place-cli-refusal COMMAND ts-recipe place tests/data/placement/cli-recipe.toml --route decode_rtx
           --probe tests/data/placement/cli-probe.json --components tests/data/placement/cli-components.json
           --set routes.decode_rtx.assist.aux.device_gib=0 --set "routes.decode_rtx.components.drafter.device=\"auto\""
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(place-cli-refusal PROPERTIES WILL_FAIL TRUE)
  set(ts_citation_only bad-bad-quote bad-dangling-cite bad-empty-evidence-list bad-layers-uncited
      bad-uncited-idle-preload bad-uncited-threshold)
  file(GLOB ts_bad_recipes RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} recipes/examples/tests/bad-*.toml)
  foreach(r ${ts_bad_recipes})
    get_filename_component(n ${r} NAME_WE)
    if(NOT n IN_LIST ts_citation_only)
      add_test(NAME "refuse:${n}" COMMAND ts-recipe validate ${r} WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set_tests_properties("refuse:${n}" PROPERTIES WILL_FAIL TRUE)
    endif()
  endforeach()

  # (6) opt-in: strix-stream's own C++ tests at the last pre-rename commit, built UNCHANGED (taken with git show)
  # against the renamed library, their ss:: names resolved through the xxh64.hpp bridge (force-included).
  if(TS_RENAME_GATES)
    find_package(Git REQUIRED)
    set(ts_base 4dc53b0)
    set(ts_old_dir ${CMAKE_CURRENT_BINARY_DIR}/rename-base-tests)
    file(MAKE_DIRECTORY ${ts_old_dir})
    foreach(f check.hpp fixture.hpp test_core.cpp test_runtime.cpp test_recipe.cpp test_exclusive.cpp
              test_readahead.cpp test_snapshot.cpp)
      execute_process(COMMAND ${GIT_EXECUTABLE} show ${ts_base}:tests/${f}
                      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} OUTPUT_FILE ${ts_old_dir}/${f}
                      RESULT_VARIABLE ts_git_rc)
      if(NOT ts_git_rc EQUAL 0)
        message(FATAL_ERROR "TS_RENAME_GATES: git show ${ts_base}:tests/${f} failed")
      endif()
    endforeach()
    # Intended behaviour changes since 4dc53b0, applied to the extracted tests as exact replacements (each must match):
    # (a) a miss admitted into a persistent slot lands its read-ahead entry instead of reading the file again;
    # (b) ss_snapshot_info grew by an appended field (a sized struct): the v1 prefix is checked instead of the size.
    function(ts_base_edit ef eold enew)
      file(READ ${ts_old_dir}/${ef} etext)
      string(FIND "${etext}" "${eold}" epos)
      if(epos EQUAL -1)
        message(FATAL_ERROR "TS_RENAME_GATES: the expected 4dc53b0 text was not found in ${ef}")
      endif()
      string(REPLACE "${eold}" "${enew}" etext "${etext}")
      file(WRITE ${ts_old_dir}/${ef} "${etext}")
    endfunction()
    ts_base_edit(test_readahead.cpp
                 "CHECK_EQ(stat_u64(s, \"landed\"), uint64_t(0));\n  CHECK_EQ(stat_u64(s, \"unused\"), uint64_t(2));"
                 "CHECK_EQ(stat_u64(s, \"landed\"), uint64_t(2));\n  CHECK_EQ(stat_u64(s, \"unused\"), uint64_t(0));")
    ts_base_edit(test_snapshot.cpp "static_assert(sizeof(ss_snapshot_info) == 160, \"v1 size\");"
                 "static_assert(offsetof(ss_snapshot_info, exclusive_discards) == 160, \"v1 size\");")
    ts_base_edit(test_snapshot.cpp "const uint32_t wrote = size < 160 ? size : 160;"
                 "const uint32_t wrote = size < sizeof(ss_snapshot_info) ? size : uint32_t(sizeof(ss_snapshot_info));")
    foreach(t core runtime recipe exclusive readahead snapshot)
      add_executable(ts-test-base-${t} ${ts_old_dir}/test_${t}.cpp)
      target_include_directories(ts-test-base-${t} PRIVATE src)
      target_compile_options(ts-test-base-${t} PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/FIxxh64.hpp,-includexxh64.hpp>)
      target_link_libraries(ts-test-base-${t} PRIVATE tierstream)
      add_test(NAME base-${t} COMMAND ts-test-base-${t} WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    endforeach()
  endif()

  if(TS_CUDA)
    foreach(name ts-probe-order ss-probe-order)
      add_executable(${name} tests/probe_order.cu)
    endforeach()
    add_executable(ts-test-dg-cuda tests/test_dg_cuda.cu)
    target_include_directories(ts-test-dg-cuda PRIVATE src tests)
    target_link_libraries(ts-test-dg-cuda PRIVATE tierstream CUDA::cudart)
    add_test(NAME dg_shadow_file_misses COMMAND ts-test-dg-cuda --only dg_shadow_file_misses)
    add_test(NAME dg_arena_borrow_test COMMAND ts-test-dg-cuda --only dg_arena_borrow_test)
    add_test(NAME dg-prefetch-landings-cuda COMMAND ts-test-dg-cuda --only dg_cuda_prefetch_landings)
    add_test(NAME dg-load-cuda COMMAND ts-test-dg-cuda --only dg_cuda_load_serial_pipeline)
    add_executable(ts-test-device tests/test_ts_device.cu)  # ts_dg_slot == ss_dg_slot in a kernel (GPU run)
    target_link_libraries(ts-test-device PRIVATE tierstream CUDA::cudart)
    if(TS_ADAPTIVE)
      add_executable(ts-bench-adapt tools/ts_bench_adapt.cu)
      target_include_directories(ts-bench-adapt PRIVATE src)
      target_link_libraries(ts-bench-adapt PRIVATE tierstream CUDA::cudart)
    endif()
    add_executable(ts-test-cuda tests/test_cuda.cu)
    target_include_directories(ts-test-cuda PRIVATE src)
    target_link_libraries(ts-test-cuda PRIVATE tierstream CUDA::cudart)
  endif()
  if(TS_HIP)
    target_compile_definitions(ts-test-dg-open PRIVATE TS_TEST_HAS_HIP=1)
    add_executable(ts-test-hip tests/test_hip.hip)
    target_include_directories(ts-test-hip PRIVATE src tests)
    target_link_libraries(ts-test-hip PRIVATE tierstream)
  endif()
endif()
