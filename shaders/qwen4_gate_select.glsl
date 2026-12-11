#ifdef BLOCK_PLAN
// One wave publishes its position's routing and returns each lane's expert ID.
uint plan_experts(uint t,uint thread) {
    const uint slot=0;
    const bool publish=true;
    uint assigned=0;
#else
shared uint chosen;

// A 1 KiB router row is cache-resident. Each gate workgroup derives its
// selected expert directly. Only the first group publishes the eight weights
// and IDs for the down projection. No workgroup waits on another here.
void select_expert(uint slot,uint thread) {
    uint t=gl_WorkGroupID.y;
    bool publish=gl_WorkGroupID.x==0;
#endif
    if(thread<32 && slot<8) {
        float scores[8];
        for(uint j=0;j<8;j++) scores[j]=uintBitsToFloat(w[p.logits+257*t+32*j+thread]);
        float peak=0, weight=0;
        uint count=publish ? 8 : slot+1;
        for(uint k=0;k<count;k++) {
            float v=scores[0];
            for(uint j=1;j<8;j++) v=max(v,scores[j]);
            float best=subgroupClusteredMax(v,32);
            uint candidate=0xffffffffu;
            for(uint j=0;j<8;j++) if(scores[j]==best) candidate=min(candidate,32*j+thread);
            uint id=subgroupClusteredMin(candidate,32);
#ifdef BLOCK_PLAN
            if(thread==k) assigned=id;
#else
            if(k==slot && thread==0) chosen=id;
#endif
            if(k==0) peak=best;
            if(publish && thread==k) { w[p.ids+8*t+k]=id; weight=exp(best-peak); }
            if(thread==id%32) scores[id/32]=-1.0/0.0;
        }
        if(publish) {
            float total=weight;
            total+=subgroupShuffleXor(total,4);
            total+=subgroupShuffleXor(total,2);
            total+=subgroupShuffleXor(total,1);
            if(thread<8) w[p.routing+8*t+thread]=floatBitsToUint(weight/total);
        }
    }
#ifdef BLOCK_PLAN
    return assigned;
#else
    barrier();
#endif
}
