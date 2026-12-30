include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")
set(body [=[
void from_c(float x,float y,float z,float* out){
    out[0]=x+y; out[1]=x-y; out[2]=x*y; out[3]=x/y; out[4]=z+x*y;
}
void from_c64(double x,double y,double z,double* out){
    out[0]=x+y; out[1]=x-y; out[2]=x*y; out[3]=x/y; out[4]=z+x*y;
}
]=])
file(WRITE fp_host.c "${body}")
string(REPLACE "void from_c" "extern \"C\" void from_cpp" cpp "${body}")
file(WRITE fp_host.cpp "${cpp}")
run(0 "${compiler}" -c fp_host.c -o fp_c.obj --next -c fp_host.cpp -o fp_cpp.obj)
run(0 cl /nologo /O2 /fp:strict /c /Dfrom_c=ref_c /Dfrom_c64=ref_c64 fp_host.c /Fofp_native_c.obj)
run(0 cl /nologo /O2 /fp:strict /std:c++17 /c /Dfrom_cpp=ref_cpp /Dfrom_cpp64=ref_cpp64 fp_host.cpp /Fofp_native_cpp.obj)
run(0 cl /nologo /O2 /fp:strict /std:c++17 "${src}/fp_host_driver.cpp"
    fp_c.obj fp_cpp.obj fp_native_c.obj fp_native_cpp.obj /Fefp_host.exe)
run(0 ./fp_host.exe)
message(STATUS "${log}")
