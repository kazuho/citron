// Interleave four consecutive 256-weight blocks for wave-level projection.
// Each lane owns 32 weights. Corresponding words from all lanes are adjacent.
#include <stdint.h>
#include <omp.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "weights.h"
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

// Store 32 blocks of 32 weights as sixteen planes of packed FP16 pairs.
void citron_bf16_planes(const ggml_bf16_t *src, ggml_fp16_t *dest, size_t count) {
    float block[1024];
    ggml_fp16_t half[1024];
    for (size_t i = 0; i < count; i += 1024) {
        ggml_bf16_to_fp32_row(src + i, block, 1024);
        ggml_fp32_to_fp16_row(block, half, 1024);
        for (int lane = 0; lane < 32; lane++)
            for (int pair = 0; pair < 16; pair++)
                memcpy(dest + i + (pair * 32 + lane) * 2, half + lane * 32 + pair * 2, 2 * sizeof(*half));
    }
}

static uint32_t load32(const void *ptr) {
    uint32_t v;
    memcpy(&v, ptr, sizeof(v));
    return v;
}

static uint32_t float_bits(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(x));
    return bits;
}

static uint32_t pack_halves(float a, float b) {
    return ggml_fp32_to_fp16(a) | ((uint32_t)ggml_fp32_to_fp16(b) << 16);
}

// Rows and columns have already been checked for tile alignment by the caller.
int citron_tile_words(int type) {
    switch (type) {
    case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: return 3;
    case GGML_TYPE_Q2_K: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: return 4;
    case GGML_TYPE_Q4_K: return 5;
    case GGML_TYPE_Q8_0: case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
    case GGML_TYPE_Q3_K: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: return 9;
    default: return 0;
    }
}

void citron_pack_tiles(int type, const uint8_t *src, uint32_t *dst, int cols, int rows) {
    const size_t super_bytes = ggml_type_size(type);
    int stride = citron_tile_words(type);
    // Interleaved stores go to ordinary cacheable memory. Copy each completed
    // tile contiguously into the host-visible Vulkan upload buffer.
    #pragma omp parallel for num_threads(4) if(rows >= 16) schedule(static)
    for (int tile = 0; tile < rows*(cols/256)/4; ++tile) {
            uint32_t packed[32*9];
            for (int r = 0; r < 4; ++r) {
                const int super = tile*4+r;
                const uint8_t *raw = src + super*super_bytes*(type == GGML_TYPE_Q8_0 ? 8 : 1);
                uint32_t *out = packed + r*8;
                for (int g = 0; g < 8; ++g, ++out) {

                    if (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M) {
                        float scale[2];
                        for (int j=0;j<4;++j) {
                            unsigned index, sign;
                            if (type == GGML_TYPE_IQ1_S) {
                                const block_iq1_s *b=(const block_iq1_s *)raw;
                                unsigned h=b->qh[g];
                                index=b->qs[4*g+j] | (((h>>(3*j))&7)<<8);
                                sign=h>>15;
                                scale[j/2]=ggml_fp16_to_fp32(b->d)*(1+2*((h>>12)&7))*0.125f;
                            } else {
                                const block_iq1_m *b=(const block_iq1_m *)raw;
                                uint16_t sc[4];
                                memcpy(sc,b->scales,sizeof(sc));
                                unsigned d=(sc[0]>>12)|((sc[1]>>8)&240)|((sc[2]>>4)&3840)|(sc[3]&61440);
                                unsigned h=b->qh[2*g+j/2]>>(4*(j%2));
                                index=b->qs[4*g+j]|((h&7)<<8);
                                sign=(h>>3)&1;
                                scale[j/2]=ggml_fp16_to_fp32(d)*(1+2*((sc[g/2]>>(6*(g%2)+3*(j/2)))&7))*0.125f;
                            }
                            const int8_t *code=(const int8_t *)(iq1s_grid+index);
                            uint8_t v[8];
                            for (int k=0;k<8;++k) v[k]=(uint8_t)(8*code[k]+(sign ? -1 : 1));
                            out[32*(1+2*j)]=load32(v);
                            out[32*(2+2*j)]=load32(v+4);
                        }
                        out[0]=pack_halves(scale[0],scale[1]);
                        continue;
                    }
                    if (type == GGML_TYPE_Q6_K) {
                        const block_q6_K *b = (const block_q6_K *)raw;
                        float d = ggml_fp16_to_fp32(b->d);
                        out[0] = pack_halves(d*b->scales[2*g], d*b->scales[2*g+1]);
                        for (int j=0;j<8;j++) {
                            uint8_t bytes[4];
                            for (int i=0;i<4;i++) {
                                int pos=4*j+i;
                                unsigned lo=b->ql[(g/4)*64+(g%2)*32+pos] >> (4*((g/2)%2));
                                unsigned hi=b->qh[(g/4)*32+pos] >> (2*(g%4));
                                bytes[i]=(uint8_t)((int)((lo&15)|((hi&3)<<4))-32);
                            }
                            out[32*(j+1)]=load32(bytes);
                        }
                        continue;
                    }
                    if (type == GGML_TYPE_Q3_K) {
                        const block_q3_K *b=(const block_q3_K *)raw;
                        float scale[2];
                        for (int j=0;j<8;++j) {
                            int k=2*g+j/4;
                            int sc=((b->scales[k%8]>>(4*(k/8)))&15) |
                                   (((b->scales[8+k%4]>>(2*(k/4)))&3)<<4);
                            scale[j/4]=ggml_fp16_to_fp32(b->d)*(sc-32);
                            uint8_t v[4];
                            for(int l=0;l<4;++l) {
                                int t=32*g+4*j+l;
                                int low=(b->qs[t%32+32*(t/128)]>>(2*(g%4)))&3;
                                v[l]=(uint8_t)(low-((b->hmask[t%32] & (1<<g)) ? 0 : 4));
                            }
                            out[32*(1+j)] = load32(v);
                        }
                        out[0]=pack_halves(scale[0],scale[1]);
                        continue;
                    }
                    if (type == GGML_TYPE_Q2_K) {
                        const block_q2_K *b=(const block_q2_K *)raw;
                        for(int h=0;h<2;h++) {
                            unsigned sc=b->scales[2*g+h];
                            out[32*h]=pack_halves(ggml_fp16_to_fp32(b->d)*(sc&15),
                                                 -ggml_fp16_to_fp32(b->dmin)*(sc>>4));
                            uint32_t codes=0;
                            for(int j=0;j<4;j++) {
                                uint32_t q=load32(b->qs+32*(g/4)+16*h+4*j);
                                codes|=((q>>(2*(g%4)))&0x03030303u)<<(2*j);
                            }
                            out[32*(h+2)]=codes;
                        }
                        continue;
                    }
                    if (type == GGML_TYPE_Q8_0) {
                        const block_q8_0 *b = (const block_q8_0 *)raw + g;
                        out[0] = float_bits(ggml_fp16_to_fp32(b->d));
                        for (int j = 0; j < 8; ++j) out[32*(1+j)] = load32(b->qs+4*j);
                        continue;
                    }
                    if (type == GGML_TYPE_IQ4_XS) {
                        const block_iq4_xs *b = (const block_iq4_xs *)raw;
                        int sc = ((b->scales_l[g/2]>>(4*(g%2)))&15) | (((b->scales_h>>(2*g))&3)<<4);
                        out[0] = float_bits(ggml_fp16_to_fp32(b->d)*(sc-32));
                        for (int j=0; j<8; ++j) {
                            uint8_t q[4];
                            for (int k=0;k<4;++k) {
                                int t=j*4+k;
                                q[k]=(uint8_t)kvalues_iq4nl[(b->qs[16*g+t%16]>>(4*(t/16)))&15];
                            }
                            out[32*(1+j)] = load32(q);
                        }
                        continue;
                    }
                    if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
                        const block_q4_K *b=(const block_q4_K *)raw;
                        const block_q5_K *b5=(const block_q5_K *)raw;
                        const uint8_t *scales = type == GGML_TYPE_Q4_K ? b->scales : b5->scales;
                        unsigned sc, m;
                        if (g<4) { sc=scales[g]&63; m=scales[4+g]&63; }
                        else {
                            sc=(scales[g+4]&15)|((scales[g-4]>>6)<<4);
                            m=(scales[g+4]>>4)|((scales[g]>>6)<<4);
                        }
                        if (type == GGML_TYPE_Q5_K) {
                            out[0]=pack_halves(ggml_fp16_to_fp32(b5->d)*sc, -ggml_fp16_to_fp32(b5->dmin)*m);
                            for (int j=0;j<8;j++) {
                                uint32_t lo=(load32(b5->qs+(g/2)*32+4*j)>>(4*(g%2)))&0x0f0f0f0fu;
                                uint32_t hi=(load32(b5->qh+4*j)>>g)&0x01010101u;
                                out[32*(j+1)]=lo|(hi<<4);
                            }
                            continue;
                        }
                        out[0]=pack_halves(ggml_fp16_to_fp32(b->d)*sc, -ggml_fp16_to_fp32(b->dmin)*m);
                        for (int j=0;j<4;++j) {
                            const uint8_t *qs=b->qs+(g/2)*32+j*8;
                            uint32_t lo=(load32(qs)>>(4*(g%2)))&0x0f0f0f0fu;
                            uint32_t hi=(load32(qs+4)>>(4*(g%2)))&0x0f0f0f0fu;
                            out[32*(1+j)]=lo|(hi<<4);
                        }
                        continue;
                    }
                    uint32_t header, signs = 0, low;
                    if (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ3_XXS) {
                        const uint8_t *q = raw + 2 + 8*g;
                        uint32_t aux = load32(type == GGML_TYPE_IQ2_XXS ? q+4 : raw+2+64+4*g);
                        uint16_t d;
                        memcpy(&d, raw, sizeof(d));
                        unsigned sc = aux >> 28;
                        header = d | (sc<<16) | (sc<<20);
                        for (int j=0;j<4;++j) signs |= (uint32_t)ksigns_iq2xs[(aux>>(7*j))&127] << (8*j);
                        low = load32(q);
                        if (type == GGML_TYPE_IQ3_XXS) out[96] = load32(q+4);
                    } else if (type == GGML_TYPE_IQ3_S) {
                        const block_iq3_s *b = (const block_iq3_s *)raw;
                        unsigned sc = (b->scales[g/2]>>(4*(g%2)))&15;
                        header = b->d | (sc<<16) | ((uint32_t)b->qh[g]<<24);
                        signs = load32(b->signs+4*g);
                        low = load32(b->qs+8*g); out[96] = load32(b->qs+8*g+4);
                    } else if (type == GGML_TYPE_IQ2_XS) {
                        const block_iq2_xs *b = (const block_iq2_xs *)raw;
                        header = b->d | ((uint32_t)b->scales[g]<<16);
                        low = 0;
                        for (int j=0;j<4;++j) {
                            unsigned q=b->qs[4*g+j];
                            low |= (q&255)<<(8*j);
                            header |= ((q>>8)&1)<<(24+2*j);
                            signs |= (uint32_t)ksigns_iq2xs[q>>9]<<(8*j);
                        }
                    } else {
                        const block_iq2_s *b = (const block_iq2_s *)raw;
                        header = b->d | ((uint32_t)b->scales[g]<<16) | ((uint32_t)b->qh[g]<<24);
                        low = load32(b->qs+4*g); signs=load32(b->qs+32+4*g);
                    }
                    out[0]=header; out[32]=signs; out[64]=low;
                }
            }
            memcpy(dst+tile*32*stride, packed, 32*stride*sizeof(*packed));
    }
}

// File-backed embedding rows share the OS page cache with the model loader.
void *citron_map_weights(int fd, size_t bytes) {
    void *base = mmap(NULL, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    return base == MAP_FAILED ? NULL : base;
}
void citron_unmap_weights(void *base, size_t bytes) { munmap(base, bytes); }

int citron_gather_rows(const uint8_t *table, int type, int cols, uint32_t rows,
                   const uint32_t *ids, int count, int copies, float *out, int prefetch) {
    ggml_to_float_t decode = ggml_get_type_traits(type)->to_float;
    if (!decode && type != GGML_TYPE_F32) return -1;
    size_t stride = ggml_row_size(type, cols);
    for (int i = 0; i < count; ++i) if (ids[i] >= rows) return -1;
    if (prefetch && count > 1) {
        // Let independent file reads overlap before consuming a speculative block.
        size_t page_size = (size_t)getpagesize();
        for (int i = 0; i < count; ++i) {
            uintptr_t row = (uintptr_t)(table + ids[i] * stride);
            uintptr_t page = row - row % page_size;
            madvise((void *)page, row - page + stride, MADV_WILLNEED);
        }
    }
    int threads = omp_get_max_threads();
    if (threads > 8) threads = 8;
    #pragma omp parallel for schedule(static) num_threads(threads) if(count >= 256 && (size_t)count*cols >= 262144)
    for (int i = 0; i < count; ++i) {
        float *row = out + (size_t)i * copies * cols;
        const uint8_t *src = table + ids[i] * stride;
        if (decode) decode(src, row, cols);
        else memcpy(row, src, cols * sizeof(float));
        for (int j = 1; j < copies; ++j)
            memcpy(row + (size_t)j * cols, row, cols * sizeof(float));
    }
    return 0;
}

// Construct the per-ngram indices directly in the format consumed by gather.
// Unsigned arithmetic implements the model's modulo-2^64 hash.
void citron_ple_rows(const uint32_t *ids, size_t count, uint32_t *history, size_t depth,
                 const uint64_t *multipliers, const uint32_t *offsets, const uint32_t *sizes,
                 size_t per_gram, uint32_t eos, uint32_t *rows) {
    for (size_t t = 0; t < count; t++) {
        uint64_t mixed = ids[t] * multipliers[0];
        for (size_t d = 0; d < depth; d++) {
            mixed ^= history[d] * multipliers[d+1];
            for (size_t j = 0; j < per_gram; j++) {
                size_t head = d * per_gram + j;
                *rows++ = offsets[head] + mixed % sizes[head];
            }
        }
        for (size_t d = depth; d > 1; d--) history[d-1] = ids[t] == eos ? eos : history[d-2];
        history[0] = ids[t];
    }
}
