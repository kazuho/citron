float local_dot(uint base,uint fmt,uint index,uint q) {
    QuantBlock weights;
    load_quant_block(base,fmt,index,weights);
    ivec2 sums=ivec2(0), xsums=ivec2(0);
    [[unroll]] for(uint h=0;h<2;h++) {
        [[unroll]] for(uint j=0;j<4;j++) {
            int x=int(q8[q+1+4*h+j]);
            sums[h]+=dotPacked4x8EXT(int(weights.codes[4*h+j]),x);
            if(fmt==G_Q2) xsums[h]+=dotPacked4x8EXT(0x01010101,x);
        }
    }
    return finish_quant_dot(weights,fmt,uintBitsToFloat(q8[q]),sums,xsums,int(q8[q+9]));
}
