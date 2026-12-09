// Qwen4's residual is four independently normalized streams.
void qwen4_op() {
    if(p.op==21 && idx<p.d) {
        put(p.c+idx,silu(readf(p.a+idx)/float(p.e)));
    } else if(p.op==22 && idx<p.d) {
        float v=0;
        for(uint h=0;h<p.e;h++)
            v+=readf(p.a+h*p.d+idx)*sigmoid(readf(p.b+h*p.d+idx));
        put(p.c+idx,v/float(p.e));
    } else if(p.op==23 && idx<p.e*p.f) {
        float gate=2*sigmoid(readf(p.c+idx/p.e)/float(p.f));
        put(p.d+idx,readf(p.a+idx)+gate*readf(p.b+idx%p.e));
    } else if(p.op==24 && idx<p.d) {
        put(p.c+idx,sigmoid(readf(p.a+idx))*readf(p.b+idx));
    } else if(p.op==25) {
        float s=0;
        for(uint c=lane;c<p.d;c+=64) s+=readf(p.a+row*p.d+c)*readf(p.b+c);
        s=sum64(s);
        if(lane==0) put(p.c+row,s);
    } else if(p.op==26 && idx<p.e) {
        float v=0;
        for(uint i=0;i<p.f;i++) v+=readf(p.a+i*p.e+idx)*readf(p.b+i);
        put(p.d+idx,v+sigmoid(readf(p.g))*readf(p.c+idx));
    } else if(p.op==27) {
        float s=0;
        for(uint c=lane;c<p.e;c+=64) s+=readf(p.a+row*p.e+c)*readf(p.b+row*p.e+c);
        s=sum64(s)*inversesqrt(float(p.e));
        float gate=sigmoid(sign(s)*sqrt(max(abs(s),1e-6)));
        for(uint c=lane;c<p.e;c+=64) put(p.d+row*p.e+c,gate*readf(p.c+c));
    } else if(p.op==28 && idx<p.g) {
        uint hist=p.e+idx*9;
        vec2 w0=unpackHalf2x16(w[p.d+2*idx]), w1=unpackHalf2x16(w[p.d+2*idx+1]);
        float cur=readf(p.c+idx);
        float conv=dot(w0,vec2(readf(hist),readf(hist+3)))+dot(w1,vec2(readf(hist+6),cur));
        for(uint i=0;i<8;i++) w[hist+i]=w[hist+i+1];
        put(hist+8,cur);
        put(p.f+idx,readf(p.a+idx)+(readf(p.b+idx)+silu(conv)));
    }
}
