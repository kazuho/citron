// One SIMD group per logical row. Offsets are in 32-bit words. The first
// shard is larger than 4 GiB, so never convert its offsets to uint bytes.
struct Batch { uint pos, count, snapshot; };
#define OP(name) kernel void name(device const float *w [[buffer(0)]], \
    device float *a [[buffer(1)]], constant uint *p [[buffer(2)]], \
    constant Batch &b [[buffer(3)]], uint2 group [[thread_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]])
#define PROJECTION(name) kernel void name(device const float *w [[buffer(0)]], \
    device float *a [[buffer(1)]], constant uint *p [[buffer(2)]], \
    uint2 group [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
#define row (group.x/32)
#define t group.y
#define idx (row*32+lane)
#define W(n) (w+ulong(p[n]))
inline float sigmoid(float x) { return 1/(1+exp(-x)); }
inline float silu(float x) { return x*sigmoid(x); }
constant float eps = 1e-6f;

// A lane expands only 16 weights at a time with ggml's Metal block readers.
// Routed gate/up use a shared input. Down uses one input per selected expert.
#define MATRIX(name, type, block, decode) \
PROJECTION(name) { \
    uint r0=group.x/32; if(r0>=p[4]*p[5]) return; \
    uint cols=p[3], rows=p[4], slot=r0/rows, stride=p[5]; \
    uint expert=stride==1 ? 0 : uint(a[p[6]+8*t+slot]); \
    uint r=expert*rows+r0%rows; \
    device const type *src=(device const type *)W(0)+r*(cols/block); \
    device const float4 *x=(device const float4 *)(a+p[1]+(t*p[7]+slot*(p[7]>1))*cols); \
    float sum=0; \
    for (uint i=lane; i<cols/16; i+=32) { \
        float4x4 v; \
        decode(src+i/(block/16), short(i%(block/16)), v); \
        for (uint j=0;j<4;j++) sum+=dot(v[j],x[i*4+j]); \
    } \
    sum=simd_sum(sum); \
    if (!lane) a[p[2]+t*rows*stride+r0]=sum; \
}
// Reuse a dequantized tile across four adjacent prompt rows. The
// per-token accumulation order is the same as in the scalar kernel.
// A partial final panel repeats the last input and stores only live rows.
#define PROMPT(name, type, block, decode, width, acc) \
PROJECTION(name) { \
    uint r0=group.x/32; if(r0>=p[4]) return; \
    uint cols=p[3], rows=p[4]; \
    device const type *src=(device const type *)W(0)+r0*(cols/block); \
    device const float4 *x=(device const float4 *)(a+p[1]+t*width*cols); \
    uint valid=min(uint(width),p[5]-t*width); \
    acc sum=0; \
    for(uint i=lane;i<cols/16;i+=32) { \
        float4x4 v; \
        decode(src+i/(block/16),short(i%(block/16)),v); \
        for(uint k=0;k<width;k++) for(uint j=0;j<4;j++) sum[k]+=dot(v[j],x[min(k,valid-1)*(cols/4)+i*4+j]); \
    } \
    sum=simd_sum(sum); \
    if(!lane) for(uint k=0;k<valid;k++) a[p[2]+(t*width+k)*rows+r0]=sum[k]; \
}
PROMPT(mm_q4_k, block_q4_K, 256, dequantize_q4_K, 4, float4)
PROMPT(mm_pair_q4_k, block_q4_K, 256, dequantize_q4_K, 2, float2)
PROMPT(mm_q5_k, block_q5_K, 256, dequantize_q5_K, 4, float4)
PROMPT(mm_pair_q5_k, block_q5_K, 256, dequantize_q5_K, 2, float2)
PROMPT(mm_q8_0, block_q8_0, 32, dequantize_q8_0, 4, float4)
PROMPT(mm_pair_q8_0, block_q8_0, 32, dequantize_q8_0, 2, float2)
PROMPT(mm_f32, float4x4, 16, dequantize_f32, 4, float4)
PROMPT(mm_pair_f32, float4x4, 16, dequantize_f32, 2, float2)

// Reuse four tokens across a pair of router rows. Preserve the dot and
// reduction order of mm_f32 so that close expert scores keep their rank.
PROJECTION(mm_router) {
    device const float4 *wt=(device const float4 *)W(0)+row*2*512;
    device const float4 *x=(device const float4 *)(a+p[1])+t*4*512;
    float sums[4][2]={};
    for(ushort k=lane*4;k<512;k+=128) {
        for(ushort j=0;j<4;j++) {
            float4 weights[2]={wt[k+j],wt[512+k+j]};
            for(ushort n=0;n<4;n++) {
                float4 v=x[512*n+k+j];
                for(ushort m=0;m<2;m++) sums[n][m]+=dot(weights[m],v);
            }
        }
    }
    for(ushort n=0;n<4;n++) for(ushort m=0;m<2;m++) {
        float s=simd_sum(sums[n][m]);
        if(!lane) a[p[2]+(t*4+n)*256+row*2+m]=s;
    }
}
MATRIX(mv_q4_k, block_q4_K, 256, dequantize_q4_K)
MATRIX(mv_q5_k, block_q5_K, 256, dequantize_q5_K)
MATRIX(mv_q8_0, block_q8_0, 32, dequantize_q8_0)
MATRIX(mv_iq1_s, block_iq1_s, 256, dequantize_iq1_s)
MATRIX(mv_iq1_m, block_iq1_m, 256, dequantize_iq1_m)
MATRIX(mv_iq2_xxs, block_iq2_xxs, 256, dequantize_iq2_xxs)
MATRIX(mv_iq2_xs, block_iq2_xs, 256, dequantize_iq2_xs)
MATRIX(mv_f32, float4x4, 16, dequantize_f32)
inline void read_bf(device const ushort *src, short s, thread float4x4 &v) {
    for (uint j=0;j<16;j++) v[j/4][j%4]=as_type<float>(uint(src[j])<<16);
}
struct BFBlock { ushort v[16]; };
inline void read_bf_block(device const BFBlock *src, short s, thread float4x4 &v) {
    read_bf(src->v,s,v);
}
MATRIX(mv_bf16, BFBlock, 16, read_bf_block)
PROMPT(mm_bf16, BFBlock, 16, read_bf_block, 4, float4)
PROMPT(mm_pair_bf16, BFBlock, 16, read_bf_block, 2, float2)

OP(embedding) {

    device const block_iq4_nl *src=(device const block_iq4_nl *)(a+p[0])+t*64;
    for (uint i=lane;i<128;i+=32) {
        float4x4 v;
        dequantize_iq4_nl(src+i/2,i%2,v);
        device float4 *dst=(device float4 *)(a+p[1]+t*p[2]+row*2048+i*16);
        for(uint j=0;j<4;j++) dst[j]=v[j];
    }
}

// Reduce one 2048-channel stream across eight SIMD groups. Each lane
// owns two vectors and keeps them alive across the RMS reduction.
kernel void rms(device const float *w [[buffer(0)]], device float *a [[buffer(1)]],
    constant uint *p [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]],
    ushort wave [[simdgroup_index_in_threadgroup]]) {
    uint i=(t*p[3]+group.x)*2048+tid*4;
    device float4 *x=(device float4 *)(a+p[0]+i);
    device const float4 *scale=(device const float4 *)(W(1)+group.x*2048+tid*4);
    device float4 *y=(device float4 *)(a+p[2]+i);
    float4 u=x[0], v=x[256];
    float sum=simd_sum(dot(u,u)+dot(v,v));
    threadgroup float partial[8];
    if(!lane) partial[wave]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv=rsqrt(simd_sum(lane<8?partial[lane]:0.f)/2048+eps);
    y[0]=u*inv*scale[0];
    y[256]=v*inv*scale[256];
}

OP(norm) {
    uint n=p[3], offset=(t*p[4]+row)*n;
    device float *x=a+p[0]+offset;
    float s=0;
    for(uint i=lane;i<n;i+=32) s+=x[i]*x[i];
    float inv=rsqrt(simd_sum(s)/n+eps);
    for(uint i=lane;i<n;i+=32) {
        float v=x[i]*inv*W(1)[row*p[5]+i];
        if(p[6]) v*=sigmoid(a[p[6]+t*12288+8192+row*128+i]);
        a[p[2]+offset+i]=v;
    }
}

OP(low_rank) { a[p[1]+256*t+idx]=silu(a[p[0]+p[2]*t+idx]*0.25f); }
// The 256-wide mixer has only half a SIMD group of work per output.
// Each half computes two gates and contributes two residual streams.
OP(mix_q4) {
    uint stream=lane/16;
    device const block_q4_K *src=(device const block_q4_K *)W(0)+row+2048*stream;
    device const float4 *x=(device const float4 *)(a+p[1]+t*256)+(lane%16)*4;
    float result=0;
    for(ushort k=0;k<2;k++) {
        float4x4 tile;
        dequantize_q4_K(src+k*4096,lane%16,tile);
        float v=0;
        for(ushort j=0;j<4;j++) v+=dot(x[j],tile[j]);
        for(ushort j=8;j;j>>=1) v+=simd_shuffle_xor(v,j);
        result+=a[p[2]+t*8192+row+2048*(stream+2*k)]*sigmoid(v);
    }
    result+=simd_shuffle_xor(result,16);
    if(!lane) a[p[3]+t*2048+row]=result*0.25f;
}
OP(mix_streams) {
    float sum=0;
    for(uint j=0;j<4;j++) {
        uint i=t*8192+j*2048+idx;
        sum+=a[p[0]+i]*sigmoid(a[p[1]+i]);
    }
    a[p[2]+t*2048+idx]=sum*0.25f;
}
OP(combine) {
    float gate=2*sigmoid(a[p[2]+260*t+256+idx/2048]*0.25f);
    a[p[0]+8192*t+idx]+=gate*a[p[1]+2048*t+idx%2048];
}
OP(route) {
    if(!t && !lane && p[3]) a[p[3]]=0;
    device float *scores=a+p[0]+256*t;
    float peak=0, denom=0;
    for (uint k=0;k<8;k++) {
        float best=-INFINITY;
        uint id=0;
        for(uint i=lane;i<256;i+=32) if(scores[i]>best) { best=scores[i]; id=i; }
        float mx=simd_max(best);
        uint win=simd_min(best==mx?id:~0u);
        if((win%32)==lane) scores[win]=-INFINITY;
        if(k==0) peak=mx;
        float prob=exp(mx-peak);
        denom+=prob;
        if(!lane) { a[p[1]+8*t+k]=win; a[p[2]+8*t+k]=prob; }
    }
    if(!lane) for(uint k=0;k<8;k++) a[p[2]+8*t+k]/=denom;
}
OP(swiglu) {
    uint i=t*p[2]+idx;
    a[p[0]+i]=silu(a[p[0]+i])*a[p[1]+i];
}
OP(experts) {
    float sum=0;
    for(uint i=0;i<8;i++) sum+=a[p[0]+(t*8+i)*2048+idx]*a[p[1]+t*8+i];
    a[p[2]+t*2048+idx]=sum+sigmoid(a[p[3]+t])*a[p[2]+t*2048+idx];
}

OP(ple_gate) {
    uint off=t*8192+row*2048;
    float s=0;
    for(uint i=lane;i<2048;i+=32) s+=a[p[0]+off+i]*a[p[1]+off+i];
    s=simd_sum(s)*rsqrt(2048.f);
    float gate=sigmoid(sign(s)*sqrt(max(abs(s),eps)));
    for(uint i=lane;i<2048;i+=32) a[p[0]+off+i]=gate*a[p[2]+2048*t+i];
}
OP(ple_conv) {
    device const half *filter=(device const half *)W(3)+idx*4;
    device float *hist=a+p[4]+idx*9;
    for(uint j=0;j<b.count;j++) {
        uint i=j*8192+idx;
        float x=a[p[2]+i];
        float v=hist[0]*filter[0]+hist[3]*filter[1]+hist[6]*filter[2]+x*filter[3];
        a[p[0]+i]+=a[p[1]+i]+silu(v);
        for(uint k=0;k<8;k++) hist[k]=hist[k+1];
        hist[8]=x;
        if(b.snapshot && j==0) for(uint k=0;k<9;k++) hist[p[5]+k]=hist[k];
    }
}
OP(conv) {
    device float *hist=a+p[2]+idx*3;
    float4 filter=*(device const float4 *)(W(1)+idx*4);
    float3 prev=float3(hist[0],hist[1],hist[2]);
    for(uint j=0;j<b.count;j++) {
        float x=a[p[0]+j*12288+idx];
        a[p[3]+j*8192+idx]=silu(dot(filter,float4(prev,x)));
        prev=float3(prev.yz,x);
        if(b.snapshot && j==0) for(uint k=0;k<3;k++) hist[p[4]+k]=prev[k];
    }
    for(uint k=0;k<3;k++) hist[k]=prev[k];
}

OP(delta_prepare) {
    device float4 *qk=(device float4 *)(a+p[0]+8192*t+row*128)+lane;
    float4 v=*qk;
    float inv=rsqrt(simd_sum(dot(v,v))+eps);
    *qk=v*(row<16 ? inv*rsqrt(128.f) : inv);
    if(!lane) {
        device float *coef=a+p[1]+64*t+row;
        float alpha=coef[32]+W(2)[row];
        coef[0]=sigmoid(coef[0]);
        coef[32]=exp(W(3)[row]*(max(alpha,0.f)+log(1+exp(-abs(alpha)))));
    }
}
// Keep one value channel's entire column in registers across the chunk.
OP(delta_net) {
    device float4 *state=(device float4 *)(a+p[2]+128*row)+lane;
    float4 s=*state;
    uint h=row/128;
    for(uint j=0;j<b.count;j++) {
        device float *base=a+p[0]+8192*j;
        device float4 *qk=(device float4 *)(base+(h%16)*128)+lane;
        float4 q=qk[0], k=qk[512];
        float beta=a[p[1]+64*j+h];
        s*=a[p[1]+64*j+32+h];
        s+=k*((base[4096+row]-simd_sum(dot(s,k)))*beta);
        float outval=simd_sum(dot(s,q));
        if(!lane) a[p[3]+4096*j+row]=outval;
        if(b.snapshot && j==0) state[p[4]/4]=s;
    }
    *state=s;
}

// Four adjacent value channels share the same query, key and coefficients.
// Fetch two positions together, then advance each state in sequence.
OP(delta_prompt) {
    uint r=row*4, h=r/128;
    device float4 *state=(device float4 *)(a+p[2]+128*r)+lane;
    float4 s[4];
    for(ushort m=0;m<4;m++) s[m]=state[m*32];
    for(uint j=0;j<b.count;j+=2) {
        float4 q[2],k[2],v[2];
        float decay[2],beta[2];
        for(ushort u=0;u<2;u++) {
            device float *base=a+p[0]+8192*(j+u);
            device float4 *qk=(device float4 *)(base+(h%16)*128)+lane;
            q[u]=qk[0];
            k[u]=qk[512];
            v[u]=*(device float4 *)(base+4096+r);
            beta[u]=a[p[1]+64*(j+u)+h];
            decay[u]=a[p[1]+64*(j+u)+32+h];
        }
        for(ushort u=0;u<2;u++) for(ushort m=0;m<4;m++) {
            s[m]*=decay[u];
            s[m]+=k[u]*((v[u][m]-simd_sum(dot(s[m],k[u])))*beta[u]);
            float result=simd_sum(dot(s[m],q[u]));
            if(!lane) a[p[3]+4096*(j+u)+r+m]=result;
        }
    }
    for(ushort m=0;m<4;m++) state[m*32]=s[m];
}

inline float rotate(float x, float other, uint i, uint pos) {
    if(i>=64) return x;
    float theta=float(pos)*pow(10000000.f,-float(i%32)/32.f);
    return x*cos(theta)+(i<32?-other:other)*sin(theta);
}

OP(rope) {
    uint dim=p[3], off=(t*p[4]+row);
    device float *x=a+p[0]+off*p[5];
    float s=0;
    for(uint i=lane;i<dim;i+=32) s+=x[i]*x[i];
    float inv=rsqrt(simd_sum(s)/dim+eps);
    for(uint i=lane;i<dim;i+=32) {
        uint j=i^32;
        a[p[2]+off*dim+i]=rotate(x[i]*W(1)[i],x[j]*W(1)[j],i,b.pos+t)*inv;
    }
}

// One packed Q8_0 block for every 32 channels. K and V are interleaved
// by position so rejected rows can simply be overwritten on the next step.
OP(cache_kv) {
    device block_q8_0 *cache=(device block_q8_0 *)(a+p[2])+(b.pos+t)*32+row;
    float x=a[p[row/16]+512*t+idx%512];
    float d=simd_max(abs(x))/127;
    if(!lane) cache->d=half(d);
    cache->qs[lane]=d==0?0:char(clamp(rint(x/d),-127.f,127.f));
}

OP(pool_keys) {
    device float *hist=a+p[2];
    device half *keys=(device half *)(a+p[3]);
    float4 sum;
    for(uint j=0;j<b.count;j++) {
        uint pos=b.pos+j;
        for(uint k=0;k<4;k++) {
            uint i=32*k+lane;
            hist[(pos%4)*128+i]=a[p[0]+j*128+i];
            if(b.snapshot && j==0) {
                for(uint r=0;r<4;r++) hist[p[4]+r*128+i]=hist[r*128+i];
            }
            if(pos%4==3) sum[k]=(hist[i]+hist[128+i]+hist[256+i]+hist[384+i])*0.25f;
        }
        if(pos%4!=3) continue;
        float inv=rsqrt(simd_sum(dot(sum,sum))/128+eps);
        for(uint k=0;k<4;k++) sum[k]*=inv*W(1)[32*k+lane];
        for(uint k=0;k<4;k++) keys[(pos/4)*128+32*k+lane]=rotate(sum[k],sum[k^1],32*k+lane,pos-3);
    }
}

OP(pool_scores) {
    if(row>=(b.pos+t+1)/4) return;
    device half4 *keys=(device half4 *)(a+p[1]);
    float4 k=float4(keys[row*32+lane]);
    float s=0;
    for(uint h=0;h<4;h++) {
        device float4 *q=(device float4 *)(a+p[0]+512*t+128*h);
        s+=max(0.f,simd_sum(dot(k,q[lane])));
    }
    if(!lane) a[p[2]+p[3]*t+row]=s;
}

// Nonnegative floats sort in bit order. Select the kth score and prefer
// earlier pools on ties. The last, incomplete pool always stays visible.
kernel void select_pools(device float *a [[buffer(1)]], constant uint *p [[buffer(2)]],
    constant Batch &b [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]],
    uint wave [[simdgroup_index_in_threadgroup]]) {
    uint n=(b.pos+t+1)/4;
    device uint *out=(device uint *)(a+p[1])+513*t;
    if(n<=512) {
        for(uint j=tid;j<=n;j+=512) out[j]=j;
        return;
    }
    device uint *scores=(device uint *)(a+p[0])+p[2]*t;
    // Bias valid scores by one so that padding sorts below a real zero.
    uint local[32];
    for(uint j=0;j<32;j++) {
        uint i=tid+j*512;
        local[j]=i<n ? scores[i]+1 : 0;
    }
    threadgroup uint counts[16];
    uint cutoff=0;
    for(int bit=30;bit>=0;bit--) {
        uint test=cutoff|(1u<<bit), count=0;
        for(uint j=0;j<32;j++) count+=uint(local[j]>=test);
        count=simd_sum(count);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!lane) counts[wave]=count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(simd_sum(lane<16 ? counts[lane] : 0u)>=512) cutoff=test;
    }
    if(wave) return;
    uint filled=0;
    for(uint pass=0;pass<2;pass++) {
        for(uint base=0;base<n && filled<512;base+=32) {
            uint j=base+lane;
            uint hit=j<n && (pass==0?scores[j]>cutoff-1:scores[j]==cutoff-1);
            uint r=filled+simd_prefix_exclusive_sum(hit);
            if(hit && r<512) out[r]=j;
            filled+=simd_sum(hit);
        }
    }
    if(!lane) out[512]=n;
}

inline uint visible(uint len) { return min(len/4,512u)*4+len%4; }
inline uint attend_pos(device uint *selected,uint i) { return selected[i/4]*4+i%4; }

// On Apple GPUs, each lane owns two adjacent columns of an 8x8
// fragment. Use the same coordinates as ggml's mul_mv_mma kernels.
inline ushort frag_m(ushort l) { return ((l/4)&4)+((l/2)%4); }
inline ushort frag_n(ushort l) { return ((l/4)&2)*2+(l%2)*2; }
// Score 16 prompt positions against 16 pools. Keep each query head's
// ReLU separate. Only the final sum reaches the selection workspace.
OP(pool_matrix) {
    uint first=row*16;
    if(first>=b.pos/4+(t+1)*4) return;
    uint outkey=first+frag_n(lane);
    device half *keys=(device half *)(a+p[1]);
    float2 scores[4]={};
    for(ushort h=0;h<4;h++) {
        simdgroup_float8x8 sums[4];
        for(ushort j=0;j<4;j++) sums[j]=make_filled_simdgroup_matrix<float,8>(0.f);
        for(ushort k=0;k<128;k+=8) {
            simdgroup_float8x8 qs[2],ks[2];
            for(ushort j=0;j<2;j++) {
                simdgroup_load(qs[j],a+p[0]+(16*t+8*j)*512+h*128+k,512);
                for(ushort f=0;f<2;f++) {
                    uint id=min(outkey+8*j+f,p[3]-1);
                    ks[j].thread_elements()[f]=float(keys[id*128+k+frag_m(lane)]);
                }
            }
            for(ushort j=0;j<4;j++) simdgroup_multiply_accumulate(sums[j],qs[j/2],ks[j%2],sums[j]);
        }
        for(ushort j=0;j<4;j++) for(ushort f=0;f<2;f++)
            scores[j][f]+=max(0.f,sums[j].thread_elements()[f]);
    }
    for(ushort j=0;j<4;j++) for(ushort f=0;f<2;f++) {
        uint id=outkey+(j%2)*8+f;
        if(id<p[3]) a[p[2]+(t*16+(j/2)*8+frag_m(lane))*p[3]+id]=scores[j][f];
    }
}

OP(qk) {
    uint h=row%2, j=(row/2)*8, len=visible(b.pos+t+1);
    if(j>=len) return;
    uint pos=attend_pos((device uint *)(a+p[1])+t*513,min(j+frag_m(lane),len-1));
    device block_q8_0 *k=(device block_q8_0 *)(a+p[2])+pos*32+h*8;
    device float *q=a+p[0]+t*4096+h*2048;
    simdgroup_float8x8 sum=make_filled_simdgroup_matrix<float,8>(0.f);
    for(ushort i=0;i<8;i++) {
        float d=k[i].d;
        for(ushort u=0;u<4;u++) {
            simdgroup_float8x8 key, query;
            for(ushort f=0;f<2;f++) key.thread_elements()[f]=d*k[i].qs[u*8+frag_n(lane)+f];
            simdgroup_load(query,q+32*i+8*u,256,0,true);
            simdgroup_multiply_accumulate(sum,key,query,sum);
        }
    }
    for(ushort f=0;f<2;f++) sum.thread_elements()[f]*=0.0625f;
    simdgroup_store(sum,a+p[3]+(16*t+h*8)*2056+j,2056,0,true);
}
OP(softmax) {
    uint len=visible(b.pos+t+1);
    device float *v=a+p[0]+(16*t+row)*2056;
    if(len+lane<((len+7)&~7u)) v[len+lane]=0;
    float mx=-INFINITY;
    for(uint i=lane;i<len;i+=32) mx=max(mx,v[i]);
    mx=simd_max(mx);
    float sum=0;
    for(uint i=lane;i<len;i+=32) { float x=exp(v[i]-mx); sum+=x; v[i]=x; }
    sum=simd_sum(sum);
    for(uint i=lane;i<len;i+=32) v[i]/=sum;
}
OP(attend) {
    uint part=row/16, h=(row%16)/8, len=visible(b.pos+t+1);
    device block_q8_0 *v=(device block_q8_0 *)(a+p[2])+16+h*8+row%8;
    simdgroup_float8x8 sums[4];
    for(ushort u=0;u<4;u++) sums[u]=make_filled_simdgroup_matrix<float,8>(0.f);
    for(uint j=part*8;j<len;j+=8*p[4]) {
        uint pos=attend_pos((device uint *)(a+p[1])+t*513,min(j+frag_m(lane),len-1));
        simdgroup_float8x8 prob;
        simdgroup_load(prob,a+p[0]+(16*t+h*8)*2056+j,2056);
        float d=v[pos*32].d;
        for(ushort u=0;u<4;u++) {
            simdgroup_float8x8 val;
            for(ushort f=0;f<2;f++) val.thread_elements()[f]=d*v[pos*32].qs[u*8+frag_n(lane)+f];
            simdgroup_multiply_accumulate(sums[u],prob,val,sums[u]);
        }
    }
    for(ushort u=0;u<4;u++) simdgroup_store(sums[u],a+p[3]+(t*p[4]+part)*4096+h*2048+(row%8)*32+u*8,256);
}

OP(attention_gate) {
    float sum=0;
    for(uint part=0;part<p[3];part++) sum+=a[p[0]+(t*p[3]+part)*4096+idx];
    a[p[2]+t*4096+idx]=sum*sigmoid(a[p[1]+t*8192+(idx/256)*512+256+idx%256]);
}
OP(join_mtp) {
    uint k=idx%4096;
    a[p[2]+t*16384+idx]=k<2048?a[p[0]+t*2048+k]:a[p[1]+t*8192+(idx/4096)*2048+k-2048];
}

// One SIMD group per expert. Slots are in token order and padded to
// 32 entries. Gate, up and down reuse the same segments.
OP(plan_experts) {
    device uint *plan=(device uint *)(a+p[1]);
    device atomic_uint *cursor=(device atomic_uint *)plan;
    uint count=0;
    for(uint j=lane;j<b.count*8;j+=32) count+=uint(a[p[0]+j]==row);
    count=simd_sum(count);
    if(!count) return;
    uint start=0;
    if(!lane) start=atomic_fetch_add_explicit(cursor,(count+31)/32,memory_order_relaxed);
    start=simd_broadcast_first(start);
    device uint *dst=plan+1+start*32;
    uint found=0;
    for(uint j=0;j<b.count*8 && found<count;j+=32) {
        uint hit=j+lane<b.count*8 && uint(a[p[0]+j+lane])==row;
        uint slot=found+simd_prefix_exclusive_sum(hit);
        if(hit) dst[slot]=j+lane;
        found+=simd_sum(hit);
    }
    if(lane<((-count)&31)) dst[count+lane]=~0u;
}

// Each threadgroup owns one expert segment (or one contiguous dense
// panel) and 64 output rows. Only the current K slice lives in SRAM.
#undef row
#define row group.x

#define READER(type, fn) \
inline void unpack_tile(device const type *src, short i, thread float4x4 &v) { fn(src,i,v); }
READER(block_q4_K, dequantize_q4_K)
READER(block_q5_K, dequantize_q5_K)
READER(block_q8_0, dequantize_q8_0)
READER(BFBlock, read_bf_block)
READER(block_iq1_s, dequantize_iq1_s)
READER(block_iq1_m, dequantize_iq1_m)
READER(block_iq2_xxs, dequantize_iq2_xxs)
READER(block_iq2_xs, dequantize_iq2_xs)
#undef READER

template <ushort tokens, bool routed, ushort block, typename T>
inline void project_tile(device const T *weights, device float *a, constant uint *p,
                         uint2 group, ushort tid, ushort wave, device const uint *slots,
                         threadgroup half *scratch) {
    // Dense groups split both axes. Expert groups split only the output
    // rows so every SIMD group can use the whole list of routed tokens.
    constexpr ushort m=routed ? 2 : 4, n=tokens/(routed ? 8 : 16);
    // A 24-job segment stages the same rows as a 32-job segment, but
    // skips the fourth panel of matrix products.
    constexpr ushort staged=tokens==24 ? 32 : tokens;
    constexpr ushort reads=staged/8, stride=40;
    ushort first_r=routed ? wave*16 : (wave%2)*32;
    ushort first_t=routed ? 0 : (wave/2)*(tokens/2);
    uint cols=p[3], rows=p[4], r0=row*64;
    uint expert=routed ? uint(a[p[5]+slots[0]]) : 0;
    uint input=tid/(128/staged);
    uint slot=routed ? slots[input] : 0;
    uint token=routed ? ((slot==~0u ? 0 : slot)>>p[7]) : t*tokens+input;
    ushort col=(tid%(128/staged))*2*reads;
    device const float *x=a+p[1]+token*cols+col;
    device const T *src=weights+(expert*rows+min(r0+tid/2,rows-1))*(cols/block);
    threadgroup half *sa=scratch, *sb=scratch+64*stride;
    simdgroup_float8x8 sums[m*n];
    for(ushort j=0;j<m*n;j++) sums[j]=make_filled_simdgroup_matrix<float,8>(0.f);
    for(uint k=0;k<cols;k+=32) {
        float4x4 tile;
        uint i=k/16+tid%2;
        unpack_tile(src+i/(block/16),short(i%(block/16)),tile);
        half2 v[reads];
        for(ushort j=0;j<reads;j++) v[j]=half2(*(device const float2 *)(x+k+2*j));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(ushort j=0;j<4;j++) *(threadgroup half4 *)(sa+stride*(tid/2)+16*(tid%2)+4*j)=half4(tile[j]);
        for(ushort j=0;j<reads;j++) *(threadgroup half2 *)(sb+stride*input+col+2*j)=v[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(ushort j=0;j<32;j+=8) {
            simdgroup_half8x8 wt[m], inp[n];
            for(ushort h=0;h<m;h++) simdgroup_load(wt[h],sa+(first_r+8*h)*stride+j,stride,0,true);
            for(ushort h=0;h<n;h++) simdgroup_load(inp[h],sb+(first_t+8*h)*stride+j,stride);
            for(ushort h=0;h<m*n;h++) simdgroup_multiply_accumulate(sums[h],inp[h/m],wt[h%m],sums[h]);
        }
    }
    for(ushort u=0;u<n;u++) {
        uint out=routed ? slots[8*u+frag_m(tid%32)] : t*tokens+first_t+8*u;
        if(out==~0u) break;
        for(ushort h=0;h<m;h++) {
            uint r=r0+first_r+8*h;
            device float *dst=a+p[2]+out*rows+r;
            if(!routed && r0+64<=rows) simdgroup_store(sums[u*m+h],dst,rows);
            else if(r+frag_n(tid%32)<rows) {
                uint at=(routed ? 0 : frag_m(tid%32)*rows)+frag_n(tid%32);
                for(ushort f=0;f<2;f++) dst[at+f]=sums[u*m+h].thread_elements()[f];
            }
        }
    }
}

#define TILE_KERNEL(name) kernel void name(device const float *w [[buffer(0)]], device float *a [[buffer(1)]], \
    constant uint *p [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]], \
    ushort tid [[thread_index_in_threadgroup]], ushort wave [[simdgroup_index_in_threadgroup]])
#define DENSE(name,type,block,width) \
TILE_KERNEL(name) { \
    threadgroup half scratch[(64+width)*40]; \
    device const type *src=(device const type *)W(0); \
    project_tile<width,false,block>(src,a,p,group,tid,wave,nullptr,scratch); \
}
DENSE(tile_q4_k,block_q4_K,256,32)
DENSE(tile_q5_k,block_q5_K,256,32)
DENSE(tile_q8_0,block_q8_0,32,32)
DENSE(tile_bf16,BFBlock,16,32)
DENSE(tile_wide_q4_k,block_q4_K,256,64)
DENSE(tile_wide_q5_k,block_q5_K,256,64)
DENSE(tile_wide_q8_0,block_q8_0,32,64)
DENSE(tile_wide_bf16,BFBlock,16,64)

#define EXPERT(name,type) \
TILE_KERNEL(name) { \
    threadgroup half scratch[96*40]; \
    if(t>=as_type<uint>(a[p[6]])) return; \
    device const uint *slots=(device const uint *)(a+p[6])+1+32*t; \
    device const type *src=(device const type *)W(0); \
    if(slots[8]==~0u) project_tile<8,true,256>(src,a,p,group,tid,wave,slots,scratch); \
    else if(slots[16]==~0u) project_tile<16,true,256>(src,a,p,group,tid,wave,slots,scratch); \
    else if(slots[24]==~0u) project_tile<24,true,256>(src,a,p,group,tid,wave,slots,scratch); \
    else project_tile<32,true,256>(src,a,p,group,tid,wave,slots,scratch); \
}
EXPERT(tile_group_iq1_s,block_iq1_s)
EXPERT(tile_group_iq1_m,block_iq1_m)
EXPERT(tile_group_iq2_xxs,block_iq2_xxs)
EXPERT(tile_group_iq2_xs,block_iq2_xs)
