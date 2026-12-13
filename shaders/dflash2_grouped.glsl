// Each of the two KV heads serves eight consecutive query heads. Keep
// the 32-key tile and per-head reduction order of dflash2.comp, but read
// each packed key and value once for the whole group of queries.
const uint HEADS=8;
const uint HEAD_STRIDE=64*130;
void attention() {
    uint kv=gl_WorkGroupID.z, head=kv*HEADS, pos=w[p.c], end=pos+row+1;
    uint length=attention_length(p.c,end);
    if(kv>=2 || group*32>=length) return;
    uint first=end-length+group*32;
    uint q=p.x+(row*16+head)*128;
    for(uint i=gl_SubgroupID;i<32;i+=gl_NumSubgroups) {
        uint t=first+i, slot=t<pos ? t%2048 : 2048+t-pos;
        float acc[HEADS];
        [[unroll]] for(uint h=0;h<HEADS;h++) acc[h]=0;
        if(t<end) for(uint j=gl_SubgroupInvocationID;j<64;j+=gl_SubgroupSize) {
            vec2 key=unpackHalf2x16(w[p.a+(slot*2+kv)*64+j]);
            [[unroll]] for(uint h=0;h<HEADS;h++) acc[h]+=dot(key,vec2(readf(q+128*h+j),readf(q+128*h+j+64)));
        }
        [[unroll]] for(uint h=0;h<HEADS;h++) {
            float v=subgroupAdd(acc[h])*inversesqrt(128.0);
            if(subgroupElect()) scores[h*32+i]=t<end?v:-1e30;
        }
    }
    barrier();
    uint outp=p.outv+((row*16+head)*64+group)*130;
    for(uint h=gl_SubgroupID;h<HEADS;h+=gl_NumSubgroups) {
        uint i=gl_SubgroupInvocationID;
        if(i<32) {
            float score=scores[32*h+i], peak=subgroupMax(score);
            scores[32*h+i]=exp(score-peak);
            if(i==0) put(outp+h*HEAD_STRIDE,peak);
        }
    }
    barrier();
    if(lane<HEADS) {
        float sum=0;
        for(uint j=0;j<32;j++) sum+=scores[lane*32+j];
        put(outp+lane*HEAD_STRIDE+1,sum);
    }
    float a[HEADS];
    [[unroll]] for(uint h=0;h<HEADS;h++) a[h]=0;
    if(first+32<=pos) {
        [[unroll]] for(uint i=0;i<32;i++) {
            vec2 v=unpackHalf2x16(w[p.b+(((first+i)%2048)*2+kv)*64+lane%64]);
            [[unroll]] for(uint h=0;h<HEADS;h++) a[h]+=scores[32*h+i]*v[lane/64];
        }
    } else for(uint i=0;i<min(32u,end-first);i++) {
        uint t=first+i,slot=t<pos?t%2048:2048+t-pos;
        vec2 v=unpackHalf2x16(w[p.b+(slot*2+kv)*64+lane%64]);
        [[unroll]] for(uint h=0;h<HEADS;h++) a[h]+=scores[32*h+i]*v[lane/64];
    }
    [[unroll]] for(uint h=0;h<HEADS;h++) put(outp+h*HEAD_STRIDE+2+lane,a[h]);
}

// Parallelize independent tile loads and exponentials, not the FP32 sums.
void merge_attention() {
    uint base=p.x+(row*16+group)*64*130;
    uint count=(attention_length(p.a,w[p.a]+row+1)+31)/32;
    if(lane<count) partial[lane]=readf(base+lane*130);
    barrier();
    if(lane==0) {
        float peak=-1e30;
        for(uint i=0;i<count;i++) peak=max(peak,partial[i]);
        partial[64]=peak;
    }
    barrier();
    if(lane<count) scores[lane]=exp(partial[lane]-partial[64]);
    barrier();
    if(lane==0) {
        float total=0;
        for(uint i=0;i<count;i++) total+=scores[i]*readf(base+i*130+1);
        partial[0]=1/total;
    }
    barrier();
    float v=0;
    for(uint i=0;i<count;i++) if(scores[i]>0) v+=scores[i]*readf(base+i*130+2+lane);
    put(p.outv+(row*16+group)*128+lane,v*partial[0]);
}
