#ifndef PRIVATE_WORDS_GLSL
#define PRIVATE_WORDS_GLSL
// Weights and the K/V cache always belong to the current layer group.
layout(binding=0,std430) readonly buffer PrivateWords { uint private_words[]; };
#endif
