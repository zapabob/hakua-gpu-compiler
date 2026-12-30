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
# Use fixed IEEE bit patterns in the driver so host literal parsing cannot
# mask an error shared by the compiler and the reference.
set(constants [=[
void literals_c(float* f,double* d) {
    f[0]=1.000000059604644775390625f;
    f[1]=1.000000059604644775390626f;
    f[2]=1.401298464324817e-45f;
    f[3]=3.4028234663852886e38f;
    f[4]=0x1.0000010000000001p0F;
    f[5]=0.1f;
    f[6]=1.0e10f;
    f[7]=0x1p-150f;
    f[8]=0x1.000001p-150f;
    d[0]=4.9406564584124654e-324;
    d[1]=2.2250738585072014e-308;
    d[2]=1.7976931348623157e308;
    d[3]=1.00000000000000011102230246251565404236316680908203125;
    d[4]=1.00000000000000011102230246251565404236316680908203126;
    d[5]=0x1.000000000000180000p0;
    d[6]=1.0e-22;
    d[7]=1.0e22;
    d[8]=0x1p-1075;
    d[9]=0x1.000001p-1075;
}
]=])
file(WRITE constants.c "${constants}")
string(REPLACE "void literals_c" "extern \"C\" void literals_cpp" cpp_constants "${constants}")
file(WRITE constants.cpp "${cpp_constants}")
run(0 "${compiler}" -c constants.c -o constants_c.obj --next -c constants.cpp -o constants_cpp.obj)
foreach(suffix IN ITEMS c cpp)
  file(WRITE malformed.${suffix} "double bad(){return 1.0e+;}")
  run(1 "${compiler}" -c malformed.${suffix} -o malformed.obj)
  if(NOT log MATCHES "invalid floating literal")
    message(FATAL_ERROR "bad floating literal was not diagnosed: ${log}")
  endif()
endforeach()
run(0 cl /nologo /O2 /fp:strict /c /Dfrom_c=ref_c /Dfrom_c64=ref_c64 fp_host.c /Fofp_native_c.obj)
run(0 cl /nologo /O2 /fp:strict /std:c++17 /c /Dfrom_cpp=ref_cpp /Dfrom_cpp64=ref_cpp64 fp_host.cpp /Fofp_native_cpp.obj)
run(0 cl /nologo /O2 /fp:strict /std:c++17 "${src}/fp_host_driver.cpp"
    fp_c.obj fp_cpp.obj constants_c.obj constants_cpp.obj fp_native_c.obj fp_native_cpp.obj /Fefp_host.exe)
run(0 ./fp_host.exe)
message(STATUS "${log}")
