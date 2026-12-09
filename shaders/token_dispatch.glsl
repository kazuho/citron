// Stateful workgroups advance their own convolution or delta state in order.
// Independent operations use one dispatch dimension for prompt positions.
void main() {
#ifdef PROMPT
    token = gl_WorkGroupID.y;
    if (schedule.serial_tokens > 0) {
        for (token = 0; token < schedule.serial_tokens; ++token) {
            execute_token();
            memoryBarrierBuffer();
            barrier();
        }
        return;
    }
#endif
    execute_token();
}
