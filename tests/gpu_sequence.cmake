include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")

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
