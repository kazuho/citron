// Expand four bytes with packed binary16 arithmetic. A binary16 value
// with high byte 0x64 represents 1024 plus the unsigned low byte.
uvec2 scaled_bytes(uint v, bool signed_codes,float scale,float bias) {
    if(signed_codes) v^=0x80808080u;
    uint lo=0x64006400u|(v&255u)|((v&0xff00u)<<8);
    uint hi=0x64006400u|((v>>16)&255u)|((v>>8)&0xff0000u);
    f16vec2 zero=f16vec2(signed_codes ? 1152.0 : 1024.0);
    f16vec2 s=f16vec2(scale),b=f16vec2(bias);
    return uvec2(packFloat2x16(fma(unpackFloat2x16(lo)-zero,s,b)),packFloat2x16(fma(unpackFloat2x16(hi)-zero,s,b)));
}
