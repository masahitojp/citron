    // One bit per pool, in input order. Reuse the coarse histogram after
    // threshold selection. The 890M uses 32- or 64-lane waves here.
    for(uint base=0;base<n;base+=256) {
        uint i=base+lane,v=i<n ? w[scores+i] : 0;
        uvec4 above=subgroupBallot(i<n && v>threshold);
        uvec4 equal=subgroupBallot(i<n && v==threshold);
        if(gl_SubgroupInvocationID%32==0) {
            uint j=i/32;
            coarse[j/256][j%256]=above[gl_SubgroupInvocationID/32];
            coarse[2+j/256][j%256]=equal[gl_SubgroupInvocationID/32];
        }
    }
    barrier();
    uint a=lane*64;
    uvec2 high=uvec2(0),tie=uvec2(0);
    for(uint j=0;j<2;j++) if(a+j*32<n) {
        high[j]=coarse[lane/128][lane%128*2+j];
        tie[j]=coarse[2+lane/128][lane%128*2+j];
    }
    uint ng=bitCount(high.x)+bitCount(high.y),ne=bitCount(tie.x)+bitCount(tie.y);
    uint g=prefix_count(ng);
    barrier();
    if(lane==255) greater_count=g+ng;
    uint e=prefix_count(ne)+greater_count;
    for(uint j=0;j<2;j++) {
        for(uint bits=high[j];bits!=0;bits&=bits-1) w[selected+g++]=a+j*32+findLSB(bits);
        for(uint bits=tie[j];bits!=0 && e<p.keep;bits&=bits-1) w[selected+e++]=a+j*32+findLSB(bits);
    }
