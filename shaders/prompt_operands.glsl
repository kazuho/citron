// The graph specializes bit i to the buffer containing push-constant operand i.
// All elements of a tensor use the same descriptor.
#ifdef SHARED_WORKSPACE
layout(constant_id=3) const uint shared_fields=0u;
layout(binding=0,std430) buffer Arena { uint w[]; } operand_buffers[2];
#define OPERAND_WORD(field,base,offset) operand_buffers[(shared_fields >> (field)) & 1u].w[((base) & 0x3fffffffu) + (offset)]
#else
layout(binding=0,std430) buffer Arena { uint w[]; };
#define OPERAND_WORD(field,base,offset) w[(base) + (offset)]
#endif
