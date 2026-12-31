include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")

# Check the installed layout independently of the compiler's legacy
# source-tree fallback, which can mask missing headers in shallow builds.
foreach(header IN ITEMS stddef.h cpp/numeric cpp/algorithm win64/stdio.h)
  file(SHA256 "${src}/../include/${header}" expected)
  file(SHA256 "gpucc-include/${header}" staged)
  if(NOT expected STREQUAL staged)
    message(FATAL_ERROR "Stale compiler header: ${header}")
  endif()
endforeach()

# Exercise one resident context with four independent sets of flags.
file(WRITE seq_input.c "int main(void){return VALUE;}\n")
set(job1 -c -DVALUE=42 seq_input.c)
set(job2 -c "${src}/cpp_ranges.cpp")
set(job3 --device-only -arch=sm_86 "${src}/ptx_kernels.cu")
set(job4 --device-entry=reverse_blocks -arch=sm_120 "${src}/ptx_kernels.cu")
run(0 "${compiler}" ${job1} -o seq1.obj --next ${job2} -o seq2.obj
      --next ${job3} -o seq3.ptx --next ${job4} -o seq4.ptx
      --next -c -DVALUE=17 seq_input.c -o seq5.obj)
foreach(i RANGE 1 4)
  if(i LESS 3)
    set(ext obj)
  else()
    set(ext ptx)
  endif()
  run(0 "${compiler}" ${job${i}} -o seq_ref.${ext})
  run(0 "${CMAKE_COMMAND}" -E compare_files "seq${i}.${ext}" "seq_ref.${ext}")
endforeach()
foreach(i IN ITEMS 1 5)
  run(0 link /nologo /subsystem:console /defaultlib:libcmt seq${i}.obj)
endforeach()
run(42 ./seq1.exe)
run(17 ./seq5.exe)

if(WIN32)
  # A matching VFS may be reused across backend modes, never across defines.
  run(0 "${CMAKE_COMMAND}" -E env GPUCC_TRACE=1 "${compiler}"
      ${job1} -o cache1.obj --next ${job1} -o cache2.obj
      --next -c -DVALUE=17 seq_input.c -o cache3.obj
      --next ${job2} -o cache4.obj --next ${job2} -o cache5.obj
      --next ${job3} -o cache6.ptx --next ${job3} -o cache7.ptx)
  string(REGEX MATCHALL "identical upload, reusing GPU VFS" hits "${log}")
  list(LENGTH hits count)
  if(NOT count EQUAL 3)
    message(FATAL_ERROR "Expected three exact VFS hits, got ${count}: ${log}")
  endif()
  run(0 "${CMAKE_COMMAND}" -E compare_files cache2.obj seq1.obj)
  run(0 "${CMAKE_COMMAND}" -E compare_files cache3.obj seq5.obj)
  run(0 "${CMAKE_COMMAND}" -E compare_files cache5.obj seq2.obj)
  run(0 "${CMAKE_COMMAND}" -E compare_files cache7.ptx seq3.ptx)
endif()

# Never widen the set of devices exposed by the test runner.
run(0 "${CMAKE_COMMAND}" -E env GPUCC_DEVICE_POLICY=headroom --
      "${compiler}" ${job1} -o policy.obj --next ${job2} -o policy_cpp.obj
      --next ${job3} -o policy.ptx)
if(DEFINED ENV{CUDA_VISIBLE_DEVICES})
  if(log MATCHES "selected compiler GPU")
    message(FATAL_ERROR "device policy overrode explicit visibility")
  endif()
else()
  if(NOT log MATCHES "selected compiler GPU [0-9]+")
    message(FATAL_ERROR "device selection missing: ${log}")
  endif()
endif()
run(0 "${CMAKE_COMMAND}" -E compare_files policy.obj seq1.obj)
run(0 "${CMAKE_COMMAND}" -E compare_files policy_cpp.obj seq2.obj)
run(0 "${CMAKE_COMMAND}" -E compare_files policy.ptx seq3.ptx)
run(0 "${CMAKE_COMMAND}" -E env GPUCC_DEVICE_POLICY=headroom --
      "${compiler}" ${job2} -o policy_single.obj)
run(0 "${CMAKE_COMMAND}" -E compare_files policy_single.obj seq2.obj)

file(WRITE seq_guard.ptx "preserve")
run(1 "${compiler}" ${job3} -o seq_guard.ptx --next)
run(1 "${compiler}" --device-entry=absent "${src}/ptx_kernels.cu" -o seq_fail.ptx
      --next ${job4} -o seq_guard.ptx)
file(READ seq_guard.ptx guard)
if(NOT guard STREQUAL "preserve")
  message(FATAL_ERROR "invalid or failed sequence overwrote a later output")
endif()

# The stride (257 with LF or 263 with CRLF) is coprime to 8 and 256.
# Slide every delimiter through all alignments, including a directive
# inside a block comment and a second '#' inside a replacement string.
set(prefix "")
foreach(i RANGE 0 255)
  set(block "/*\n#define WRONG 1\n*/\n  #define SLOT${i} ${i}\n#define TAG${i} \"#\"\n")
  string(LENGTH "${block}" size)
  math(EXPR pad "256-${size}")
  string(REPEAT " " ${pad} spaces)
  string(APPEND prefix "${block}${spaces}\n")
endforeach()
string(APPEND prefix "#ifdef WRONG\n#error comment parsed as a directive\n#endif\n")
set(sum "0")
foreach(i RANGE 0 255)
  string(APPEND sum "+SLOT${i}")
endforeach()
file(WRITE seq_directives.c "${prefix}int main(void){return (${sum})==32640 ? 42 : 1;}\n")
run(0 "${compiler}" -c seq_directives.c -o seq_directives.obj)
run(0 link /nologo /subsystem:console /defaultlib:libcmt seq_directives.obj)
run(42 ./seq_directives.exe)

# More definitions than GPU lanes. Atomic macro-pool allocation must not
# change which redefinition wins or leak values between resident jobs.
set(defs -DVALUE=1)
foreach(i RANGE 0 383)
  list(APPEND defs "-DP${i}=${i}")
endforeach()
file(WRITE seq_predefs.c
  "#if P127 != 127 || P128 != 128 || P255 != 255 || P383 != 383\n#error lost a predefined macro\n#endif\n"
  "int main(void){return INC(VALUE)+P1-P0;}\n")
run(0 "${compiler}" -c ${defs} "-DINC(x)=((x)+1)" -DVALUE=40 seq_predefs.c -o seq_many.obj
  --next -c ${defs} "-DINC(x)=((x)+1)" -DVALUE=15 seq_predefs.c -o seq_changed.obj)
foreach(name IN ITEMS seq_many seq_changed)
  run(0 link /nologo /subsystem:console /defaultlib:libcmt ${name}.obj)
endforeach()
run(42 ./seq_many.exe)
run(17 ./seq_changed.exe)

set(overflow)
foreach(i RANGE 1 2049)
  list(APPEND overflow -DX)
endforeach()
file(WRITE seq_excess.obj "preserve")
run(1 "${compiler}" -c ${overflow} seq_input.c -o seq_excess.obj)
file(READ seq_excess.obj guard)
if(NOT log MATCHES "too many predefined macro lines" OR NOT guard STREQUAL "preserve")
  message(FATAL_ERROR "predefinition overflow was not rejected before writing output")
endif()

# A long function-like macro is classified heavy. Every invocation ending
# in a semicolon can split the gap, including the ninth piece and beyond.
string(REPEAT " " 400 pad)
set(gaps "#define HEAVY(x) ((x)${pad}+1)\n__global__ void gap_test(int* out) {\n")
set(plain "__global__ void gap_test(int* out) {\n")
foreach(n IN ITEMS 1 7 8 9 32)
  string(APPEND gaps "#if 1\n")
  foreach(i RANGE 1 ${n})
    string(APPEND gaps "out[${i}]=HEAVY(${n});\n")
    string(APPEND plain "out[${i}]=((${n})+1);\n")
  endforeach()
  string(APPEND gaps "#endif\n")
endforeach()
file(WRITE gap_macros.cu "${gaps}}\n")
file(WRITE gap_plain.cu "${plain}}\n")
# Force the bounded cache off without changing the generated tokens.
string(REPEAT "#if 1\n#endif\n" 32800 gap_prefix)
file(WRITE gap_large.cu "${gap_prefix}${gaps}}\n")
run(0 "${compiler}" gap_macros.cu -o gap_macros.ptx --next gap_large.cu -o gap_large.ptx
      --next gap_plain.cu -o gap_plain.ptx)
run(0 "${CMAKE_COMMAND}" -E compare_files gap_large.ptx gap_plain.ptx)
run(0 "${CMAKE_COMMAND}" -E compare_files gap_macros.ptx gap_plain.ptx)

# Keep intervals byte-exact on both LF and CRLF hosts. Compare the same
# tokens across the small input and adaptive tile thresholds.
file(WRITE gap_newline.txt "\n")
file(SIZE gap_newline.txt newline_bytes)
set(staged "#define SUM(a,b) ((a)+(b))\n__global__ void boundaries(int *out){\n")
set(reference "__global__ void boundaries(int *out){\n")
foreach(bytes IN ITEMS 1023 1024 1025 4095 4096 4097)
  string(REPEAT " " 120 indent)
  set(body "${indent}out[1]=SUM(1,2); /* ) #endif */ out[0]=SUM(${bytes},3);")
  string(LENGTH "${body}" used)
  math(EXPR remaining "${bytes}-${used}-${newline_bytes}")
  string(REPEAT " " ${remaining} padding)
  string(APPEND staged "#if 1\n${body}${padding}\n#endif\n")
  string(APPEND reference "out[1]=((1)+(2)); out[0]=((${bytes})+(3));\n")
endforeach()
file(WRITE gap_staged.cu "${staged}}\n")
string(REPEAT "/* padding */\n" 2500 tile_prefix)
file(WRITE gap_tiled.cu "${tile_prefix}${staged}}\n")
file(WRITE gap_reference.cu "${reference}}\n")
run(0 "${compiler}" gap_staged.cu -o gap_staged.ptx --next gap_reference.cu -o gap_reference.ptx
    --next gap_tiled.cu -o gap_tiled.ptx)
run(0 "${CMAKE_COMMAND}" -E compare_files gap_staged.ptx gap_reference.ptx)
run(0 "${CMAKE_COMMAND}" -E compare_files gap_tiled.ptx gap_reference.ptx)

# Five copies of the range fixture exceed the speculative parser budget.
# The ordered path must give each TU the same object as the single-file run.
file(MAKE_DIRECTORY range_batch)
set(range_files "")
foreach(i RANGE 1 5)
  configure_file("${src}/cpp_ranges.cpp" "range_batch/range${i}.cpp" COPYONLY)
  list(APPEND range_files "range_batch/range${i}.cpp")
endforeach()
run(0 "${CMAKE_COMMAND}" -E env GPUCC_TRACE=1 "${compiler}" -c "-I${src}" ${range_files} --outdir range_batch)
if(NOT log MATCHES "template workers=0 reused=0")
  message(FATAL_ERROR "expected ordered template fallback for large wave: ${log}")
endif()
foreach(i RANGE 1 5)
  run(0 "${CMAKE_COMMAND}" -E compare_files seq2.obj "range_batch/range${i}.obj")
endforeach()
