float sum64(float x) {
#ifdef QWEN4
    // Match the shared-memory reduction tree, including the first pair 32
    // lanes apart. RADV can schedule the 64 invocations in one or two waves.
    if(gl_SubgroupSize>=32) {
        if(gl_SubgroupSize==32) {
            scratch[lane]=x;
            barrier();
            x=scratch[lane%32]+scratch[32+lane%32];
            barrier();
        } else {
            x+=subgroupShuffleXor(x,32);
        }
        x+=subgroupShuffleXor(x,16);
        x+=subgroupShuffleXor(x,8);
        x+=subgroupShuffleXor(x,4);
        x+=subgroupShuffleXor(x,2);
        return x+subgroupShuffleXor(x,1);
    }
#endif
    scratch[lane] = x;
    barrier();
    for (uint s=32; s>0; s/=2) {
        if (lane<s) scratch[lane] += scratch[lane+s];
        barrier();
    }
    float total = scratch[0];
    barrier();
    return total;
}
