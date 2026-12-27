# 生成 build_info.hpp。源码来自 git archive 时没有 .git，提交号由 export-subst 写进
# tools/archive_sha.txt；普通 checkout 里该文件仍是占位符，改用 git 查询。
file(STRINGS ${CMAKE_CURRENT_LIST_DIR}/archive_sha.txt sha LIMIT_COUNT 1)
set(dirty "unknown")
if(sha MATCHES "^[0-9a-f]+$")
  set(dirty "false")
else()
  execute_process(COMMAND git -c safe.directory=* -C ${SRC} rev-parse HEAD
    OUTPUT_VARIABLE sha OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE rc)
  if(rc EQUAL 0)
    execute_process(COMMAND git -c safe.directory=* -C ${SRC} status --porcelain -- .
      OUTPUT_VARIABLE st ERROR_QUIET)
    if(st STREQUAL "")
      set(dirty "false")
    else()
      set(dirty "true")
    endif()
  else()
    set(sha "unknown")
  endif()
endif()
string(STRIP "${FLAGS}" FLAGS)
file(CONFIGURE OUTPUT ${OUT} @ONLY CONTENT [[#pragma once
#define BUILD_GIT_SHA "@sha@"
#define BUILD_GIT_DIRTY "@dirty@"
#define BUILD_CUDA_FLAGS "@FLAGS@"
#define BUILD_NVCC_VERSION "@NVCC@"
#define BUILD_TYPE "@BUILD@"
]])

# nvcc 会在构建时读取这两个环境变量，所以这里再查一次。
include(${CMAKE_CURRENT_LIST_DIR}/../cmake/forbid_fast_math.cmake)
forbid_fast_math("${FLAGS} $ENV{NVCC_APPEND_FLAGS} $ENV{NVCC_PREPEND_FLAGS}")
