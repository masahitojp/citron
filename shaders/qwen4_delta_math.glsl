// Keep the FP32 contraction points and reduction order identical for
// single-token decode and speculative verification. One team has 32 lanes.
float inverse_norm(vec4 x) {
    precise vec2 pair=fma(x.zw,x.zw,x.xy*x.xy);
    float s=pair.x+pair.y;
    [[unroll]] for(uint step=16;step>0;step>>=1) s+=subgroupShuffleXor(s,step);
    return inversesqrt(s+uintBitsToFloat(p.eps));
}
float delta_decay(float a,float weight) {
    const float LOG2E=1.4426950408889634, LN2=0.6931471805599453;
    float softplus=fma(log2(1.0+exp(-abs(a))),LN2,max(a,0.0));
    return exp2((weight*LOG2E)*softplus);
}
