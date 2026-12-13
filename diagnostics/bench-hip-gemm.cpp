// Optional helper for diagnostics/bench-hip-gemm. No HIP runtime dependency for Citron.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(expr) do { int s_ = (expr); if (s_) { std::fprintf(stderr,"%s: status %d\n",#expr,s_); std::exit(1); } } while(0)

template<bool weight>
__global__ void expand(const unsigned *src, __half *dst, int words) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= words) return;
    int block = i/8, j = i%8, tile = (block/32)*272, lane = block%32;
    unsigned codes = weight ? src[tile+j*32+lane] : src[block*10+1+j];
    __half scale = weight ? reinterpret_cast<const __half *>(src+tile+256)[lane]
                          : __float2half(__uint_as_float(src[block*10]));
    __half2 s = __halves2half2(scale,scale);
    auto *out = reinterpret_cast<__half2 *>(dst);
    #pragma unroll
    for (int p=0;p<2;++p) {
        int a = static_cast<signed char>(codes>>(p*16));
        int b = static_cast<signed char>(codes>>(p*16+8));
        out[2*i+p] = __hmul2(__floats2half2_rn(a,b),s);
    }
}

// Same packed operands as tile_prompt: a wave reads one row of Q8 weights
// and shares it across eight verification tokens. No FP16 staging buffers.
__global__ void q8_verify(const unsigned *w,const unsigned *x,float *y,int k,int n) {
    int lane=threadIdx.x%32, row=blockIdx.x*4+threadIdx.x/32;
    int blocks=k/32;
    float sum[8]={};
    for (int i=lane;i<blocks;i+=32) {
        int idx=row*blocks+i, tile=(idx/32)*272, off=idx%32;
        unsigned words[8];
        #pragma unroll
        for (int j=0;j<8;j++) words[j]=w[tile+off+32*j];
        float scale=__half2float(reinterpret_cast<const __half *>(w+tile+256)[off]);
        #pragma unroll
        for (int t=0;t<8;t++) {
            const unsigned *q=x+(t*blocks+i)*10;
            int dot=0;
            #pragma unroll
            for (int j=0;j<8;j++) dot=__builtin_amdgcn_sudot4(true,words[j],true,q[j+1],dot,false);
            sum[t]+=__uint_as_float(q[0])*scale*float(dot);
        }
    }
    #pragma unroll
    for (int t=0;t<8;t++) {
        #pragma unroll
        for (int step=1;step<32;step*=2) sum[t]+=__shfl_xor(sum[t],step,32);
        if (!lane) y[t*n+row]=sum[t];
    }
}

template<class T> T *device(size_t count) {
    T *ptr;
    CHECK(hipMalloc(&ptr,count*sizeof(T)));
    return ptr;
}

int main(int argc,char **argv) {
    if (argc!=5) return 2;
    std::string dir=argv[1];
    int m=std::atoi(argv[2]),k=std::atoi(argv[3]),n=std::atoi(argv[4]);
    if ((m!=8 && m!=256) || k<=0 || k>8192 || k%512 || n<=0 || n>16384 || n%64) return 2;
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop,0));
    int ww=k*n/1024*272, xw=m*k/32*10;
    std::vector<unsigned> packed(ww+xw);
    std::vector<float> ref(m*n), out(m*n);
    if (!std::ifstream(dir+"/in",std::ios::binary).read(reinterpret_cast<char *>(packed.data()),packed.size()*4) ||
        !std::ifstream(dir+"/ref",std::ios::binary).read(reinterpret_cast<char *>(ref.data()),ref.size()*4)) return 2;
    auto *src=device<unsigned>(ww+xw);
    auto *w=device<__half>(k*n), *x=device<__half>(m*k);
    auto *y=device<float>(m*n);
    uint64_t bytes=32u<<20;
    auto *workspace=device<unsigned char>(bytes);
    CHECK(hipMemcpy(src,packed.data(),packed.size()*4,hipMemcpyHostToDevice));
    hipblasLtHandle_t handle;
    hipblasLtMatmulDesc_t op;
    hipblasLtMatrixLayout_t a,b,c;
    CHECK(hipblasLtCreate(&handle));
    CHECK(hipblasLtMatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F));
    hipblasOperation_t trans=HIPBLAS_OP_T;
    CHECK(hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
    CHECK(hipblasLtMatrixLayoutCreate(&a,HIP_R_16F,k,n,k));
    CHECK(hipblasLtMatrixLayoutCreate(&b,HIP_R_16F,k,m,k));
    CHECK(hipblasLtMatrixLayoutCreate(&c,HIP_R_32F,n,m,n));
    std::vector<hipblasLtMatmulHeuristicResult_t> algos;
    CHECK(hipblaslt_ext::getAllAlgos(handle,hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
          HIPBLAS_OP_T,HIPBLAS_OP_N,HIP_R_16F,HIP_R_16F,HIP_R_32F,HIP_R_32F,HIPBLAS_COMPUTE_32F,algos));
    hipEvent_t start,stop;
    CHECK(hipEventCreate(&start)); CHECK(hipEventCreate(&stop));
    float alpha=1,beta=0;
    auto run = [&](int idx,int mode) {
        if (mode==3) {
            q8_verify<<<n/4,128>>>(src,src+ww,y,k,n);
            CHECK(hipGetLastError());
            return;
        }
        if (mode==2) expand<true><<<(n*k/4+255)/256,256>>>(src,w,n*k/4);
        if (mode>=1) expand<false><<<(m*k/4+255)/256,256>>>(src+ww,x,m*k/4);
        CHECK(hipGetLastError());
        CHECK(hipblasLtMatmul(handle,op,&alpha,w,a,x,b,&beta,y,c,y,c,&algos[idx].algo,workspace,bytes,nullptr));
    };
    auto median = [&](int idx,int mode,int samples) {
        std::vector<float> times;
        for (int i=-3;i<samples;i++) {
            CHECK(hipEventRecord(start)); run(idx,mode); CHECK(hipEventRecord(stop));
            CHECK(hipEventSynchronize(stop));
            float ms; CHECK(hipEventElapsedTime(&ms,start,stop));
            if (i>=0) times.push_back(ms);
        }
        std::sort(times.begin(),times.end()); return times[times.size()/2];
    };
    int best=-1;
    float fastest=1e9;
    int count=0;
    for (int i=0;i<int(algos.size());i++) {
        size_t required=0;
        if (hipblaslt_ext::matmulIsAlgoSupported(handle,op,&alpha,a,b,&beta,c,c,algos[i].algo,required)
            !=HIPBLAS_STATUS_SUCCESS || required>bytes) continue;
        count++;
        run(i,2);
        float ms=median(i,0,5);
        if (ms<fastest) { best=i; fastest=ms; }
    }
    if (best<0) { std::fprintf(stderr,"No viable hipBLASLt algorithm\n"); return 1; }
    float times[3];
    for (int mode=0;mode<3;mode++) times[mode]=median(best,mode,15);
    CHECK(hipMemcpy(out.data(),y,out.size()*4,hipMemcpyDeviceToHost));
    double err=0,norm=0,maxerr=0;
    int diff=0;
    for (int i=0;i<m*n;i++) {
        double d=double(out[i])-ref[i];
        if (!std::isfinite(d)) return 1;
        diff+=d!=0; maxerr=std::max(maxerr,std::abs(d)); err+=d*d; norm+=double(ref[i])*ref[i];
    }
    if (norm==0) return 1;
    std::printf("{\"backend\":\"hipblaslt\",\"gpu\":\"%s\",\"m\":%d,\"k\":%d,\"n\":%d,\"candidate\":%d,\"count\":%d,\"gemm_ms\":%.6f,\"cached_weights_ms\":%.6f,\"expand_both_ms\":%.6f,\"different\":%d,\"max_abs\":%.9g,\"relative_l2\":%.9g}\n",
                prop.gcnArchName,m,k,n,hipblaslt_ext::getIndexFromAlgo(algos[best].algo),count,
                times[0],times[1],times[2],diff,maxerr,std::sqrt(err/norm));
    if (m==8) {
        float ms=median(best,3,15);
        CHECK(hipMemcpy(out.data(),y,out.size()*4,hipMemcpyDeviceToHost));
        double maxdiff=0;
        int changed=0;
        for (int i=0;i<m*n;i++) {
            double d=double(out[i])-ref[i];
            if (!std::isfinite(d)) return 1;
            changed+=d!=0;
            maxdiff=std::max(maxdiff,std::abs(d));
        }
        std::printf("{\"backend\":\"hip_q8\",\"m\":8,\"k\":%d,\"n\":%d,\"median_ms\":%.6f,\"different\":%d,\"max_abs\":%.9g}\n",k,n,ms,changed,maxdiff);
    }
    CHECK(hipEventDestroy(start)); CHECK(hipEventDestroy(stop));
    CHECK(hipblasLtMatmulDescDestroy(op));
    CHECK(hipblasLtMatrixLayoutDestroy(a)); CHECK(hipblasLtMatrixLayoutDestroy(b)); CHECK(hipblasLtMatrixLayoutDestroy(c));
    CHECK(hipblasLtDestroy(handle)); CHECK(hipFree(workspace)); CHECK(hipFree(src)); CHECK(hipFree(w)); CHECK(hipFree(x)); CHECK(hipFree(y));
}
