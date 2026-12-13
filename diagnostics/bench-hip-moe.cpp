// gfx1150 diagnostic, not a runtime backend. See bench-hip-moe for the input layout.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#define CHECK(expr) do { hipError_t err_=(expr); if (err_!=hipSuccess) { std::fprintf(stderr,"%s: %s\n",#expr,hipGetErrorString(err_)); std::exit(1); } } while(0)
using U=unsigned;
constexpr int Shared=272*1024;
struct Block { U code[8]; float scale, bias; };

// Four Q4_K/Q5_K GGUF blocks form a tile, with one 32-value group per lane.
template<int F> __device__ __forceinline__ Block load(const U *w,int idx) {
    Block b;
    int lane=idx%32;
    const U *tile=w+(idx/32)*(F==40 ? 272 : F==44 ? 144 : 176);
    if constexpr (F==40) {
        b.scale=__half2float(reinterpret_cast<const __half *>(tile+256)[lane]);
        b.bias=0;
        #pragma unroll
        for (int j=0;j<8;j++) b.code[j]=tile[32*j+lane];
    } else {
        const U *meta=tile+(F==44 ? 128 : 160)+4*(lane/8);
        const auto *bytes=reinterpret_cast<const unsigned char *>(meta);
        int g=lane%8, s=bytes[4+g], m=bytes[8+g];
        if (g<4) { s&=63; m&=63; }
        else {
            int extra=m;
            m=(extra>>4)|((s>>6)<<4);
            s=(extra&15)|((bytes[g]>>6)<<4);
        }
        const auto *f=reinterpret_cast<const __half *>(meta);
        b.scale=__half2float(__float2half_rn(__half2float(f[0])*s));
        b.bias=__half2float(__float2half_rn(__half2float(f[1])*(-m)));
        #pragma unroll
        for (int j=0;j<8;j++) {
            U v=(tile[32*(j/2)+lane]>>(4*(j%2)))&0x0f0f0f0fu;
            if constexpr (F==45) v|=((tile[128+lane]>>j)&0x01010101u)<<4;
            b.code[j]=v;
        }
    }
    return b;
}

// Match RADV's contraction order: scale*integer_dot + bias*sum, then
// fuse the second 32-element group's contribution into the first one.
template<int F> __device__ __forceinline__ float dot(const Block &b,const U *q,float acc=0) {
    int sum=0;
    #pragma unroll
    for (int j=0;j<8;j++) sum=__builtin_amdgcn_sudot4(true,b.code[j],true,q[1+j],sum,false);
    float scale=__uint_as_float(q[0]);
    if constexpr (F==40) return fmaf(scale*b.scale,float(sum),acc);
    float value=fmaf(b.scale,float(sum),b.bias*float(int(q[9])));
    return fmaf(scale,value,acc);
}

template<int F> __device__ __forceinline__ void project(const U *gate,const U *up,const U *qx,
                                                        float *act,U mask,int chunk,int j,int lane) {
    int idx=(chunk*32+j)*64+lane;
    auto g0=load<F>(gate,idx), g1=load<F>(gate,idx+32);
    auto u0=load<F>(up,idx), u1=load<F>(up,idx+32);
    while (mask) {
        int t=(__ffs(mask)-1)/4;
        const U *q=qx+640*t+10*lane;
        float g=dot<F>(g1,q+320,dot<F>(g0,q));
        float u=dot<F>(u1,q+320,dot<F>(u0,q));
        #pragma unroll
        for (int s=1;s<32;s*=2) {
            g+=__shfl_xor(g,s,32);
            u+=__shfl_xor(u,s,32);
        }
        if (!lane) {
            float e=__builtin_amdgcn_exp2f(-g*1.4426950408889634f);
            act[32*t+j]=(g*__builtin_amdgcn_rcpf(1.0f+e))*u;
        }
        mask&=~(15u<<(4*t));
    }
}

template<int F,int Threads> __global__ void gate_up(const U *w,U *out,int count,int width) {
    constexpr int stride=F==44 ? 144*1024 : 176*1024;
    int owner=blockIdx.y, slot=blockIdx.x/16, chunk=blockIdx.x%16;
    const U *shared=w+2*stride*count, *plan=shared+2*Shared, *ids=plan+257*width, *qx=ids+8*width;
    U mask=plan[257*owner+slot];
    if (!mask) return;
    __shared__ float act[256];
    int thread=threadIdx.x, lane=thread%32, t=thread/32;
    for (int j=t;j<32;j+=Threads/32) {
        if (slot==8) project<40>(shared,shared+Shared,qx,act,mask,chunk,j,lane);
        else {
            const U *gate=w+ids[8*owner+slot]*stride;
            project<F>(gate,gate+stride*count,qx,act,mask,chunk,j,lane);
        }
    }
    __syncthreads();
    if (thread>=256) return;
    int digit=(mask>>(4*t))&15;
    if (!digit) return;
    float v=act[thread], peak=fabsf(v);
    #pragma unroll
    for (int s=1;s<32;s*=2) peak=fmaxf(peak,__shfl_xor(peak,s,32));
    float scale=peak*(1.0f/127.0f);
    int code=scale==0 ? 0 : __float2int_rn(v*__builtin_amdgcn_rcpf(scale)), total=code;
    #pragma unroll
    for (int s=1;s<32;s*=2) total+=__shfl_xor(total,s,32);
    U b=U(code)&255, packed=b|(__shfl_xor(b,1,32)<<8)|(__shfl_xor(b,2,32)<<16)|(__shfl_xor(b,3,32)<<24);
    U *dst=out+((9*t+digit-1)*16+chunk)*10;
    if (!lane) { dst[0]=__float_as_uint(scale); dst[9]=U(total); }
    if (lane%4==0) dst[1+lane/4]=packed;
}

int main(int argc,char **argv) {
    if (argc!=6) return 2;
    int layer=std::atoi(argv[2]),fmt=std::atoi(argv[3]),m=std::atoi(argv[4]),n=std::atoi(argv[5]);
    if ((fmt!=44 && fmt!=45) || (m!=2 && m!=4 && m!=8) || n<8 || n>8*m) return 2;
    int words=2*((fmt==44 ? 144 : 176)*1024*n+Shared), inputs=words+905*m;
    std::vector<U> data(inputs),ref(1440*m),out(ref.size());
    std::ifstream in(argv[1],std::ios::binary);
    if (!in.read(reinterpret_cast<char *>(data.data()),inputs*4) ||
        !in.read(reinterpret_cast<char *>(ref.data()),ref.size()*4)) return 2;
    // Every token/slot must be written exactly once, with a valid predecessor.
    int seen[8][9]={};
    for (int i=0;i<m;i++) for (int j=0;j<9;j++) {
        if (j<8 && data[words+257*m+8*i+j]>=U(n)) return 2;
        U mask=data[words+257*i+j];
        for (int t=0;t<8;t++) {
            U digit=(mask>>(4*t))&15;
            if (digit && (t>=m || digit>9 || seen[t][digit-1]++)) return 2;
        }
    }
    for (int i=0;i<m;i++) for (int j=0;j<9;j++) if (seen[i][j]!=1) return 2;
    U *w,*y;
    CHECK(hipMalloc(&w,inputs*4)); CHECK(hipMalloc(&y,ref.size()*4));
    CHECK(hipMemcpy(w,data.data(),inputs*4,hipMemcpyHostToDevice));
    hipEvent_t start,stop;
    CHECK(hipEventCreate(&start)); CHECK(hipEventCreate(&stop));
    for (int threads : {512,256}) {
        std::vector<float> times;
        for (int i=-5;i<21;i++) {
            CHECK(hipEventRecord(start));
            dim3 grid(144,m);
            if (fmt==44) {
                if (threads==256) gate_up<44,256><<<grid,256>>>(w,y,n,m);
                else gate_up<44,512><<<grid,512>>>(w,y,n,m);
            } else {
                if (threads==256) gate_up<45,256><<<grid,256>>>(w,y,n,m);
                else gate_up<45,512><<<grid,512>>>(w,y,n,m);
            }
            CHECK(hipGetLastError()); CHECK(hipEventRecord(stop)); CHECK(hipEventSynchronize(stop));
            float ms; CHECK(hipEventElapsedTime(&ms,start,stop));
            if (i>=0) times.push_back(ms);
        }
        std::sort(times.begin(),times.end());
        CHECK(hipMemcpy(out.data(),y,out.size()*4,hipMemcpyDeviceToHost));
        int scales=0,codes=0,sums=0;
        double maxerr=0;
        for (size_t i=0;i<out.size();i+=10) {
            float a,b;
            std::memcpy(&a,&ref[i],4); std::memcpy(&b,&out[i],4);
            if (!std::isfinite(a) || !std::isfinite(b)) return 1;
            scales+=out[i]!=ref[i]; sums+=out[i+9]!=ref[i+9];
            for (int j=0;j<32;j++) {
                signed char x=ref[i+1+j/4]>>(8*(j%4)), z=out[i+1+j/4]>>(8*(j%4));
                codes+=x!=z; maxerr=std::max(maxerr,std::abs(double(a)*x-double(b)*z));
            }
        }
        std::printf("{\"backend\":\"hip\",\"layer\":%d,\"format\":%d,\"width\":%d,\"experts\":%d,\"threads\":%d,\"ms\":%.6f,\"different_scales\":%d,\"different_codes\":%d,\"different_sums\":%d,\"max_abs\":%.9g}\n",
                    layer,fmt,m,n,threads,times[10],scales,codes,sums,maxerr);
    }
    CHECK(hipEventDestroy(start)); CHECK(hipEventDestroy(stop));
    CHECK(hipFree(w)); CHECK(hipFree(y));
}
