// GGUF block offsets are relative to the tensor (or selected expert).
// Blocks are 16-bit aligned even when their size is not a multiple of four.
const uint G_Q8=8, G_Q2=10, G_Q3=11, G_Q4=12, G_Q5=13, G_Q6=14;
const uint G_IQ2XXS=16, G_IQ2XS=17, G_IQ3XXS=18, G_IQ1S=19;
const uint G_IQ3S=21, G_IQ2S=22, G_IQ4XS=23, G_IQ1M=29;

uint gg_byte(uint base,uint off) { return (w[base+off/4]>>(8*(off%4)))&255; }
uint gg_half(uint base,uint off) { return (w[base+off/4]>>(8*(off%4)))&65535; }
uint gg_word(uint base,uint off) {
    uint a=w[base+off/4];
    if((off&2)==0) return a;
    return (a>>16)|(w[base+off/4+1]<<16);
}
uint sign_parity(uint value) { return value|(uint(bitCount(value)&1)<<7); }

float compact_grid(uint base,uint fmt,uint idx,uint q,float scale) {
    uint size=fmt==G_IQ2XXS ? 66 : fmt==G_IQ2XS ? 74 : fmt==G_IQ3XXS ? 98 : fmt==G_IQ3S ? 110 : 82;
    uint b=(idx/8)*size,g=idx%8;
    uint header=gg_half(base,b), lo,hi=0,signs=0, legacy;
    if(fmt==G_IQ3S || fmt==G_IQ2S) {
        bool three=fmt==G_IQ3S;
        uint sc=three ? (gg_byte(base,b+106+g/2)>>(4*(g%2)))&15 : gg_byte(base,b+74+g);
        header|=(sc<<16)|(gg_byte(base,b+66+g)<<24);
        lo=gg_word(base,b+2+(three ? 8 : 4)*g);
        if(three) hi=gg_word(base,b+6+8*g);
        signs=gg_word(base,b+(three ? 74 : 34)+4*g);
        legacy=three ? IQ3_S : 8;
    } else if(fmt==G_IQ2XS) {
        header|=gg_byte(base,b+66+g)<<16;
        lo=0;
        for(uint j=0;j<4;j++) {
            uint code=gg_half(base,b+2+8*g+2*j);
            lo|=(code&255)<<(8*j);
            signs|=sign_parity(code>>9)<<(8*j);
            header|=((code>>8)&1)<<(24+2*j);
        }
        legacy=7;
    } else {
        bool three=fmt==G_IQ3XXS;
        lo=gg_word(base,b+2+8*g);
        if(three) hi=gg_word(base,b+6+8*g);
        uint aux=gg_word(base,b+(three ? 66+4*g : 6+8*g));
        header|=(aux>>28)*0x110000;
        for(uint j=0;j<4;j++) signs|=sign_parity((aux>>(7*j))&127)<<(8*j);
        legacy=three ? IQ3_XXS : IQ2;
    }
    return grid_values(legacy,header,signs,lo,hi,q,scale);
}

// The original dot kernels consume per-group scales rounded to binary16
// with ties to even. Vulkan permits other rounding modes for packHalf2x16.
vec2 half_round(vec2 values) {
    uvec2 bits=floatBitsToUint(values);
    uvec2 rounded=(bits+4095u+((bits>>13)&1u))&0xffffe000u;
    vec2 normal=uintBitsToFloat(rounded);
    normal=mix(normal,sign(values)*uintBitsToFloat(0x7f800000u),greaterThan(abs(normal),vec2(65504)));
    return mix(normal,roundEven(values*16777216.0)*(1.0/16777216.0),lessThan(abs(values),vec2(1.0/16384.0)));
}

float compact_iq1(uint base,uint fmt,uint idx,uint q,float scale) {
    bool medium=fmt==G_IQ1M;
    uint b=(idx/8)*(medium ? 56 : 50),g=idx%8;
    uint lows=gg_word(base,b+(medium ? 0 : 2)+4*g);
    uint highs=gg_half(base,b+(medium ? 32 : 34)+2*g);
    uint d,sc;
    if(medium) {
        uint a=gg_word(base,b+48),z=gg_word(base,b+52);
        d=((a>>12)&15)|((a>>24)&240)|((z>>4)&3840)|((z>>16)&61440);
        sc=gg_half(base,b+48+2*(g/2))>>(6*(g%2));
    } else {
        d=gg_half(base,b);
        sc=((highs>>12)&7)*9;
    }
    ivec2 sum=ivec2(0);
    for(uint j=0;j<4;j++) {
        uint code=((lows>>(8*j))&255)|(((highs>>((medium ? 4 : 3)*j))&7)<<8);
        uint table=p.tables+4352+2*code;
        int delta=((highs>>(medium ? 4*j+3 : 15))&1)==0 ? 1 : -1;
        int x=int(w[q+1+2*j]),y=int(w[q+2+2*j]);
        sum[j/2]+=8*(dotPacked4x8EXT(int(w[table]),x)+dotPacked4x8EXT(int(w[table+1]),y))+
                  delta*(dotPacked4x8EXT(0x01010101,x)+dotPacked4x8EXT(0x01010101,y));
    }
    vec2 factors=vec2(1+2*(sc&7),1+2*((sc>>3)&7));
    return scale*dot(half_round(unpackHalf2x16(d).x*0.125*factors),vec2(sum));
}

// Each lookup returns four signed IQ4_NL levels packed for one integer dot.
uint iq4_levels(uint nibbles) {
    const uvec4 lut=uvec4(0xbfad9881u,0xf6eaddcfu,0x26190d01u,0x71594535u);
    uint levels=0;
    for(uint i=0;i<4;i++) {
        uint k=(nibbles>>(8*i))&15;
        levels|=((lut[k/4]>>(8*(k%4)))&255)<<(8*i);
    }
    return levels;
}

float compact_dot(uint base,uint fmt,uint idx,uint q,float scale) {
    if(fmt==G_IQ1M || fmt==G_IQ1S) return compact_iq1(base,fmt,idx,q,scale);
    if(fmt>=G_IQ2XXS && fmt!=G_IQ4XS) return compact_grid(base,fmt,idx,q,scale);
    if(fmt==G_Q8) {
        uint b=idx*34;
        int total=0;
        for(uint j=0;j<8;j++) total+=dotPacked4x8EXT(int(gg_word(base,b+2+4*j)),int(w[q+1+j]));
        return scale*unpackHalf2x16(gg_half(base,b)).x*float(total);
    }
    uint g=idx%8;
    if(fmt==G_IQ4XS) {
        uint b=(idx/8)*136;
        uint sc=((gg_byte(base,b+4+g/2)>>(4*(g%2)))&15)|(((gg_half(base,b+2)>>(2*g))&3)<<4);
        int total=0;
        for(uint j=0;j<4;j++) {
            uint v=gg_word(base,b+8+16*g+4*j);
            total+=dotPacked4x8EXT(int(iq4_levels(v)),int(w[q+1+j]))+
                   dotPacked4x8EXT(int(iq4_levels(v>>4)),int(w[q+5+j]));
        }
        return scale*(unpackHalf2x16(gg_half(base,b)).x*float(int(sc)-32))*float(total);
    }
    if(fmt==G_Q4 || fmt==G_Q5) {
        bool five=fmt==G_Q5;
        uint b=(idx/8)*(five ? 176 : 144);
        uint s=gg_byte(base,b+4+g),m=gg_byte(base,b+8+g);
        if(g<4) { s&=63; m&=63; }
        else {
            uint extra=m;
            m=(extra>>4)|((s>>6)<<4);
            s=(extra&15)|((gg_byte(base,b+g)>>6)<<4);
        }
        vec2 factors=half_round(unpackHalf2x16(gg_word(base,b))*vec2(s,-int(m)));
        int total=0;
        for(uint j=0;j<8;j++) {
            uint v=(gg_word(base,b+(five ? 48 : 16)+32*(g/2)+4*j)>>(4*(g%2)))&0x0f0f0f0fu;
            if(five) v|=((gg_word(base,b+16+4*j)>>g)&0x01010101u)<<4;
            total+=dotPacked4x8EXT(int(v),int(w[q+1+j]));
        }
        return scale*dot(factors,vec2(total,int(w[q+9])));
    }
    uint b=(idx/8)*(fmt==G_Q6 ? 210 : fmt==G_Q3 ? 110 : 84);
    ivec2 sums=ivec2(0),xsums=ivec2(0);
    vec2 factors,mins=vec2(0);
    for(uint h=0;h<2;h++) {
        uint k=2*g+h;
        if(fmt==G_Q6) {
            int s=bitfieldExtract(int(gg_byte(base,b+192+k)),0,8);
            factors[h]=unpackHalf2x16(gg_half(base,b+208)).x*s;
        } else if(fmt==G_Q3) {
            uint s=((gg_byte(base,b+96+k%8)>>(4*(k/8)))&15)|(((gg_byte(base,b+104+k%4)>>(2*(k/4)))&3)<<4);
            factors[h]=unpackHalf2x16(gg_half(base,b+108)).x*(int(s)-32);
        } else {
            uint s=gg_byte(base,b+k);
            factors[h]=unpackHalf2x16(gg_half(base,b+80)).x*(s&15);
            mins[h]=-unpackHalf2x16(gg_half(base,b+82)).x*(s>>4);
        }
        for(uint j=0;j<4;j++) {
            uint pos=16*h+4*j,v;
            if(fmt==G_Q6) {
                uint lo=(gg_word(base,b+64*(g/4)+32*(g%2)+pos)>>(4*((g/2)%2)))&0x0f0f0f0fu;
                uint hi=(gg_word(base,b+128+32*(g/4)+pos)>>(2*(g%4)))&0x03030303u;
                v=(((lo|(hi<<4))|0x80808080u)-0x20202020u)^0x80808080u;
            } else {
                v=(gg_word(base,b+(fmt==G_Q3 ? 32 : 16)+32*(g/4)+pos)>>(2*(g%4)))&0x03030303u;
                if(fmt==G_Q3) {
                    uint neg=((~gg_word(base,b+pos)>>g)&0x01010101u)<<2;
                    v=((v|0x80808080u)-neg)^0x80808080u;
                }
            }
            int x=int(w[q+1+4*h+j]);
            sums[h]+=dotPacked4x8EXT(int(v),x);
            if(fmt==G_Q2) xsums[h]+=dotPacked4x8EXT(0x01010101,x);
        }
    }
    factors=half_round(factors);
    if(fmt==G_Q2) {
        mins=half_round(mins);
        return scale*(dot(vec2(factors.x,mins.x),vec2(sums.x,xsums.x))+
                      dot(vec2(factors.y,mins.y),vec2(sums.y,xsums.y)));
    }
    return scale*dot(factors,vec2(sums));
}
