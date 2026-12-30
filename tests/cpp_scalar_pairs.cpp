// Every scalar pair participates in both argument and result conversions.
template<class T, typename U>
U blend(T a, U b) {
    U value=static_cast<U>(a);
    for (int i=0;i<3;++i) value=value+b;
    return value;
}

template<typename T, class U>
T offset(T a, U b) {
    return a+static_cast<T>(b);
}

extern "C" void scalar_pairs(int n, double* out) {
    out[0]=blend<int,int>(static_cast<int>(n+0.5),static_cast<int>(1.25));
    out[1]=offset<int,int>(static_cast<int>(1.75),static_cast<int>(n+0.5));
    out[2]=blend<int,unsigned>(static_cast<int>(n+0.5),static_cast<unsigned>(2.25));
    out[3]=offset<int,unsigned>(static_cast<int>(2.75),static_cast<unsigned>(n+0.5));
    out[4]=blend<int,float>(static_cast<int>(n+0.5),static_cast<float>(3.25));
    out[5]=offset<int,float>(static_cast<int>(3.75),static_cast<float>(n+0.5));
    out[6]=blend<int,double>(static_cast<int>(n+0.5),static_cast<double>(4.25));
    out[7]=offset<int,double>(static_cast<int>(4.75),static_cast<double>(n+0.5));
    out[8]=blend<unsigned,int>(static_cast<unsigned>(n+0.5),static_cast<int>(5.25));
    out[9]=offset<unsigned,int>(static_cast<unsigned>(5.75),static_cast<int>(n+0.5));
    out[10]=blend<unsigned,unsigned>(static_cast<unsigned>(n+0.5),static_cast<unsigned>(6.25));
    out[11]=offset<unsigned,unsigned>(static_cast<unsigned>(6.75),static_cast<unsigned>(n+0.5));
    out[12]=blend<unsigned,float>(static_cast<unsigned>(n+0.5),static_cast<float>(7.25));
    out[13]=offset<unsigned,float>(static_cast<unsigned>(7.75),static_cast<float>(n+0.5));
    out[14]=blend<unsigned,double>(static_cast<unsigned>(n+0.5),static_cast<double>(8.25));
    out[15]=offset<unsigned,double>(static_cast<unsigned>(8.75),static_cast<double>(n+0.5));
    out[16]=blend<float,int>(static_cast<float>(n+0.5),static_cast<int>(9.25));
    out[17]=offset<float,int>(static_cast<float>(9.75),static_cast<int>(n+0.5));
    out[18]=blend<float,unsigned>(static_cast<float>(n+0.5),static_cast<unsigned>(10.25));
    out[19]=offset<float,unsigned>(static_cast<float>(10.75),static_cast<unsigned>(n+0.5));
    out[20]=blend<float,float>(static_cast<float>(n+0.5),static_cast<float>(11.25));
    out[21]=offset<float,float>(static_cast<float>(11.75),static_cast<float>(n+0.5));
    out[22]=blend<float,double>(static_cast<float>(n+0.5),static_cast<double>(12.25));
    out[23]=offset<float,double>(static_cast<float>(12.75),static_cast<double>(n+0.5));
    out[24]=blend<double,int>(static_cast<double>(n+0.5),static_cast<int>(13.25));
    out[25]=offset<double,int>(static_cast<double>(13.75),static_cast<int>(n+0.5));
    out[26]=blend<double,unsigned>(static_cast<double>(n+0.5),static_cast<unsigned>(14.25));
    out[27]=offset<double,unsigned>(static_cast<double>(14.75),static_cast<unsigned>(n+0.5));
    out[28]=blend<double,float>(static_cast<double>(n+0.5),static_cast<float>(15.25));
    out[29]=offset<double,float>(static_cast<double>(15.75),static_cast<float>(n+0.5));
    out[30]=blend<double,double>(static_cast<double>(n+0.5),static_cast<double>(16.25));
    out[31]=offset<double,double>(static_cast<double>(16.75),static_cast<double>(n+0.5));
}
