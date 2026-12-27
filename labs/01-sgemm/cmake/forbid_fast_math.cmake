# 本实验禁止放宽浮点语义的编译选项。配置时与每次构建时各检查一次。
# 脚本模式: cmake -DCHECK_FLAGS="-O3 --use_fast_math" -P cmake/forbid_fast_math.cmake
function(forbid_fast_math flags)
  string(TOLOWER "${flags}" f)
  string(REPLACE "_" "-" f "${f}")
  if(f MATCHES "fast-math|-ofast|unsafe-math|-ftz[ =]*(true|1)|prec-(div|sqrt)[ =]*(false|0)")
    message(FATAL_ERROR "本实验禁止 fast math 或放宽精度的编译选项：${CMAKE_MATCH_0}")
  endif()
endfunction()
if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
  forbid_fast_math("${CHECK_FLAGS}")
endif()
