CFLAGS ?= -O2 -Wall -Wextra

all: build/libhamaguri.so build/q8_matvec.spv build/iq4_xs_matvec.spv

build:
	mkdir -p $@

build/libhamaguri.so: native/compute.c | build
	$(CC) $(CFLAGS) -fPIC -shared -o $@ $< -lvulkan

build/q8_matvec.spv: shaders/matvec.comp | build
	glslc -O $< -o $@

build/iq4_xs_matvec.spv: shaders/matvec.comp | build
	glslc -O -DIQ4_XS $< -o $@

LLAMA_SRC ?= ../3p/llama.cpp
LLAMA_BUILD ?= $(LLAMA_SRC)/build/vulkan
build/reference-logits: tools/reference-logits.cpp | build
	$(CXX) -O2 -Wall -Wextra -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include $< -o $@ -L$(LLAMA_BUILD)/bin -Wl,-rpath,$(abspath $(LLAMA_BUILD)/bin) -lllama -lggml -lggml-base

all: build/f16_matvec.spv build/decode.spv

build/f16_matvec.spv: shaders/matvec.comp | build
	glslc -O -DF16_WEIGHT $< -o $@

build/decode.spv: shaders/decode.comp | build
	glslc -O $< -o $@

all: build/moe.spv build/iq-tables.bin build/f32_matvec.spv

build/f32_matvec.spv: shaders/matvec.comp | build
	glslc -O -DF32_WEIGHT $< -o $@

build/moe.spv: shaders/moe.comp | build
	glslc -O $< -o $@

build/iq-tables: tools/iq-tables.c $(LLAMA_SRC)/ggml/src/ggml-common.h | build
	$(CC) $(CFLAGS) -I$(LLAMA_SRC)/ggml/src $< -o $@

build/iq-tables.bin: build/iq-tables
	$< > $@

build/libbench-matvec.so: tools/bench-matvec.cpp | build
	$(CXX) $(CFLAGS) -shared -fPIC -I$(LLAMA_SRC)/ggml/include $< -o $@ -L$(LLAMA_BUILD)/bin -Wl,-rpath,$(abspath $(LLAMA_BUILD)/bin) -lggml-vulkan -lggml-base

all: build/grid_matvec.spv

build/grid_matvec.spv: shaders/matvec.comp | build
	glslc -O -DIQ_GRID $< -o $@

all: build/libvocab.so

build/libvocab.so: native/vocab.cpp | build
	$(CXX) $(CFLAGS) -shared -fPIC -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include $< -o $@ -L$(LLAMA_BUILD)/bin -Wl,-rpath,$(abspath $(LLAMA_BUILD)/bin) -lllama

all: build/attention_tile.spv

build/attention_tile.spv: shaders/attention_tile.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/libpack.so build/tile_matvec.spv

build/libpack.so: native/pack.c native/compact.c $(LLAMA_SRC)/ggml/src/ggml-common.h | build
	$(CC) $(CFLAGS) -O3 -fopenmp -fPIC -shared -I$(LLAMA_SRC)/ggml/include -I$(LLAMA_SRC)/ggml/src $(filter %.c,$^) -o $@ -L$(LLAMA_BUILD)/bin -Wl,-rpath,$(abspath $(LLAMA_BUILD)/bin) -lggml-base

build/tile_matvec.spv: shaders/tile_matvec.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/prepare.spv

build/prepare.spv: shaders/prepare.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/decode_prompt.spv build/attention_tile_prompt.spv build/prepare_prompt.spv

build/%_prompt.spv: shaders/%.comp shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DPROMPT -O $< -o $@

all: build/tile_prompt.spv build/qwen4_verify2.spv build/qwen4_verify4.spv build/qwen4_verify_partial.spv

build/qwen4_verify_partial.spv: shaders/tile_matvec.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DTOKEN_TILE=8 -DPARTIAL_WINDOW -O $< -o $@

build/qwen4_verify2.spv build/qwen4_verify4.spv: build/qwen4_verify%.spv: shaders/tile_matvec.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DTOKEN_TILE=$* -O $< -o $@

build/tile_prompt.spv: shaders/tile_matvec.comp | build
	glslc --target-env=vulkan1.3 -DTOKEN_TILE=8 -O $< -o $@

build/decode.spv build/attention_tile.spv build/prepare.spv: shaders/token_dispatch.glsl

all: build/prompt_attention.spv

build/prompt_attention.spv: shaders/prompt_attention.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/prompt_projection.spv

build/prompt_projection.spv: shaders/prompt_projection.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/prompt_gemm.spv build/prompt_gemm_dual.spv

build/prompt_gemm.spv: shaders/prompt_gemm.comp | build
	glslc --target-env=vulkan1.3 -O -DDUAL=0 $< -o $@

build/prompt_gemm_dual.spv: shaders/prompt_gemm.comp | build
	glslc --target-env=vulkan1.3 -O -DDUAL=1 $< -o $@

all: build/prompt_delta.spv

build/prompt_delta.spv: shaders/prompt_delta.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/decode_attention.spv

build/decode_attention.spv: shaders/decode_attention.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/decode_qwen4.spv

build/decode_qwen4.spv: shaders/decode.comp shaders/qwen4_ops.glsl shaders/qwen4_pool.glsl shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DQWEN4 -O $< -o $@

all: build/qwen4_attention.spv

build/qwen4_attention.spv: shaders/attention_tile.comp shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DQWEN4_SPARSE -O $< -o $@

all: build/decode_qwen4_prompt.spv build/qwen4_attention_prompt.spv

build/decode_qwen4_prompt.spv: shaders/decode.comp shaders/qwen4_ops.glsl shaders/qwen4_pool.glsl shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DQWEN4 -DPROMPT -O $< -o $@

build/qwen4_attention_prompt.spv: shaders/attention_tile.comp shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DQWEN4_SPARSE -DPROMPT -O $< -o $@

all: build/qwen4_expert_prompt.spv

build/qwen4_expert_prompt.spv: shaders/tile_matvec.comp | build
	glslc --target-env=vulkan1.3 -O -DEXPERT_PAIRS -DTOKEN_TILE=2 $< -o $@

all: build/read_bandwidth.spv

build/read_bandwidth.spv: shaders/read_bandwidth.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/dflash2.spv build/dflash2_features.spv build/dflash2_top16.spv $(foreach n,2 4 8,build/dflash2_head$(n).spv)

build/dflash2_head%.spv: shaders/tile_matvec.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DDFLASH_TARGET_HEAD -DTOKEN_TILE=$* -O $< -o $@

build/dflash2_features.spv build/dflash2_top16.spv: build/%.spv: shaders/%.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/dflash2.spv: shaders/dflash2.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/qwen4_expert_tile4.spv build/qwen4_expert_tile8.spv build/qwen4_expert_tile16.spv

build/qwen4_expert_tile%.spv: shaders/tile_matvec.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DEXPERT_TILE -DTOKEN_TILE=$* $< -o $@

all: build/qwen4_mix_q8.spv build/qwen4_norm_decode.spv
build/qwen4_mix_q8.spv: shaders/qwen4_mix_q8.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/qwen4_norm_decode.spv: shaders/qwen4_norm_prepare.comp shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -O -DSTREAM_TILES=16 $< -o $@

all: build/qwen4_ffn_gate_rows4.spv
all: build/qwen4_ffn_gate_stream.spv
build/qwen4_ffn_gate_stream.spv: shaders/qwen4_ffn_gate.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DSTREAM_GATE $< -o $@

build/qwen4_ffn_gate_rows4.spv: shaders/qwen4_ffn_gate.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DEXPERT_GROUP -DFOUR_ROWS $< -o $@

all: build/qwen4_ffn_gate_expert_major.spv
build/qwen4_ffn_gate_expert_major.spv: shaders/qwen4_ffn_gate.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DEXPERT_MAJOR $< -o $@

all: build/qwen4_ffn_gate_grouped.spv build/qwen4_ffn_down_grouped.spv
build/qwen4_ffn_%_grouped.spv: shaders/qwen4_ffn_%.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DEXPERT_GROUP $< -o $@

all: build/qwen4_ffn_input.spv build/qwen4_ffn_gate.spv build/qwen4_ffn_down.spv

all: build/qwen4_control_gate.spv build/qwen4_control_down.spv
build/qwen4_control_gate.spv: shaders/qwen4_dispatch_control.comp | build
	glslc --target-env=vulkan1.3 -O -DGROUP_THREADS=128 $< -o $@
build/qwen4_control_down.spv: shaders/qwen4_dispatch_control.comp | build
	glslc --target-env=vulkan1.3 -O -DGROUP_THREADS=256 $< -o $@

all: build/qwen4_expert_gate.spv build/qwen4_expert_down.spv build/qwen4_expert_down_packed.spv
build/qwen4_expert_gate.spv: shaders/qwen4_ffn_gate.comp shaders/qwen4_gate_row.glsl shaders/qwen4_gate_select.glsl shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DSINGLE_GATE $< -o $@
build/qwen4_expert_down.spv: shaders/qwen4_expert_down.comp shaders/qwen4_local_dot.glsl shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@
build/qwen4_expert_down_packed.spv: shaders/qwen4_expert_down.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DPACKED_HIDDEN $< -o $@

all: build/qwen4_expert_fused.spv build/qwen4_expert_merge.spv
all: build/qwen4_expert_serial.spv
build/qwen4_expert_serial.spv: shaders/qwen4_expert_fused.comp shaders/qwen4_local_dot.glsl shaders/qwen4_gate_row.glsl shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DORDERED_EXPERTS $< -o $@
build/qwen4_expert_fused.spv: shaders/qwen4_expert_fused.comp shaders/qwen4_local_dot.glsl shaders/qwen4_gate_row.glsl shaders/qwen4_gate_select.glsl shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@
build/qwen4_expert_merge.spv: shaders/qwen4_expert_merge.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/qwen4_ffn_gate.spv build/qwen4_ffn_gate_rows4.spv build/qwen4_ffn_gate_grouped.spv build/qwen4_ffn_gate_expert_major.spv build/qwen4_ffn_gate_stream.spv: shaders/qwen4_gate_row.glsl shaders/qwen4_gate_select.glsl

build/qwen4_ffn_%.spv: shaders/qwen4_ffn_%.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/tile_matvec.spv build/tile_prompt.spv build/qwen4_expert_prompt.spv: shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl
build/decode.spv build/decode_prompt.spv build/decode_qwen4.spv build/decode_qwen4_prompt.spv: shaders/wave_sum64.glsl

all: build/qwen4_delta_prompt.spv build/qwen4_router_prompt.spv build/qwen4_router8_prompt.spv build/qwen4_norm_prepare.spv

build/qwen4_router8_prompt.spv: shaders/qwen4_router_prompt.comp shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -O -DROUTER_ROWS=8 $< -o $@

build/qwen4_norm_prepare.spv: shaders/qwen4_norm_prepare.comp shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/qwen4_verify_delta.spv
build/qwen4_verify_delta.spv: shaders/qwen4_delta_prompt.comp shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -DSAVE_PREFIX -O $< -o $@

build/qwen4_delta_prompt.spv build/qwen4_router_prompt.spv: build/%.spv: shaders/%.comp shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/qwen4_cutoff.spv

build/qwen4_cutoff.spv: shaders/qwen4_cutoff.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/qwen4_projection_prompt.spv

build/qwen4_projection_prompt.spv: shaders/qwen4_projection_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

QWEN4_PREFILL_SHADERS = build/qwen4_sparse_qk.spv build/qwen4_sparse_value.spv build/qwen4_sparse_end.spv build/qwen4_scores_prompt.spv

QWEN4_PREFILL_SHADERS += build/qwen4_delta_wave.spv build/qwen4_sparse_matrix.spv build/qwen4_sparse_matrix_end.spv build/qwen4_dense_wmma.spv build/qwen4_routed_wmma.spv build/qwen4_scores_matrix.spv build/qwen4_combine_norm.spv
all: $(QWEN4_PREFILL_SHADERS)

$(QWEN4_PREFILL_SHADERS): build/%.spv: shaders/%.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/qwen4_dense_wmma.spv build/qwen4_routed_wmma.spv build/qwen4_hc_wmma.spv: shaders/qwen4_matrix_half.glsl
build/qwen4_dense_wmma.spv build/qwen4_scores_matrix.spv build/qwen4_scores_prompt.spv build/qwen4_combine_norm.spv: shaders/private_words.glsl
build/qwen4_scores_short.spv: shaders/qwen4_scores_prompt.comp shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DQUERY_ROWS=8 -O $< -o $@
build/qwen4_combine_norm.spv: shaders/wave_sum64.glsl
build/qwen4_routed_wmma.spv: shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl

all: build/qwen4_cutoff_prompt.spv

build/qwen4_cutoff_prompt.spv: shaders/qwen4_cutoff.comp | build
	glslc --target-env=vulkan1.3 -O -DPROMPT $< -o $@

all: build/qwen4_iq4_matrix_prompt.spv build/qwen4_q8_matrix_prompt.spv

build/qwen4_q8_matrix_prompt.spv: shaders/qwen4_iq4_matrix_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DMATRIX_FORMAT=G_Q8 $< -o $@

build/qwen4_iq4_matrix_prompt.spv: shaders/qwen4_iq4_matrix_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/qwen4_pool_prompt.spv

build/qwen4_pool_prompt.spv: shaders/qwen4_pool_prompt.comp shaders/qwen4_pool.glsl shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/qwen4_routed_prompt.spv

build/qwen4_routed_prompt.spv: shaders/qwen4_routed_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/qwen4_routed16_prompt.spv

build/qwen4_routed16_prompt.spv: shaders/qwen4_routed_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DTOKEN_TILE=16 $< -o $@

all: build/qwen4_projection32_prompt.spv

build/qwen4_projection32_prompt.spv: shaders/qwen4_projection_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DTOKEN_TILE=32 $< -o $@

all: build/qwen4_segment_prompt.spv

build/qwen4_segment_prompt.spv: shaders/qwen4_segment_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

QWEN4_PANELS = build/qwen4_panel1_prompt.spv build/qwen4_panel2_prompt.spv build/qwen4_panel4_prompt.spv

all: $(QWEN4_PANELS)

build/qwen4_panel1_prompt.spv: PANEL_FLAGS = -DBLOCKS_PER_LANE=1 -DPANEL_ROWS=2 -DPANEL_TOKENS=32
build/qwen4_panel2_prompt.spv: PANEL_FLAGS = -DBLOCKS_PER_LANE=2 -DPANEL_ROWS=4 -DPANEL_TOKENS=64
build/qwen4_panel4_prompt.spv: PANEL_FLAGS = -DBLOCKS_PER_LANE=4 -DPANEL_ROWS=2 -DPANEL_TOKENS=64
$(QWEN4_PANELS): shaders/qwen4_panel_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O $(PANEL_FLAGS) $< -o $@

all: build/qwen4_half_planes_prompt.spv build/qwen4_transpose_input.spv

build/qwen4_half_planes_prompt.spv: shaders/qwen4_half_planes_prompt.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/qwen4_transpose_input.spv: shaders/qwen4_transpose_input.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/decode_qwen4.spv build/decode_qwen4_prompt.spv build/qwen4_attention.spv build/qwen4_attention_prompt.spv build/qwen4_sparse_qk.spv build/qwen4_sparse_value.spv build/qwen4_sparse_matrix.spv: shaders/qwen4_kv.glsl shaders/private_words.glsl

# Optional HIP diagnostic for physical CU partitions on the 7900 XTX.
HIPCC ?= hipcc
build/bench-cu-split: native/bench_cu_split.hip | build
	$(HIPCC) -O3 --offload-arch=gfx1100 $< -o $@

# Wide Qwen4 graphs use a shared storage descriptor for transient word arrays.
# The head, drafter and smaller graphs use the original shaders.
build/decode_qwen4_prompt_strided.spv: shaders/decode.comp shaders/qwen4_ops.glsl shaders/qwen4_pool.glsl shaders/token_dispatch.glsl
	glslc --target-env=vulkan1.3 -DQWEN4 -DPROMPT -DSTRIDED -O $< -o $@
build/qwen4_attention_prompt_strided.spv: shaders/attention_tile.comp shaders/qwen4_kv.glsl shaders/private_words.glsl shaders/token_dispatch.glsl
	glslc --target-env=vulkan1.3 -DQWEN4_SPARSE -DPROMPT -DSTRIDED -O $< -o $@
build/prepare_prompt_strided.spv: shaders/prepare.comp shaders/token_dispatch.glsl
	glslc --target-env=vulkan1.3 -DPROMPT -DSTRIDED -O $< -o $@

WORKSPACE_SHADERS = attention_tile decode_qwen4_prompt_strided qwen4_attention_prompt_strided prepare_prompt_strided decode_qwen4 qwen4_attention prepare tile_matvec decode_qwen4_prompt prepare_prompt tile_prompt \
    qwen4_norm_prepare qwen4_combine_norm qwen4_projection_prompt qwen4_panel1_prompt qwen4_panel2_prompt qwen4_panel4_prompt \
    qwen4_delta_prompt qwen4_delta_wave qwen4_router8_prompt qwen4_segment_prompt qwen4_router_prompt qwen4_transpose_input \
    qwen4_half_planes_prompt qwen4_pool_prompt qwen4_scores_prompt qwen4_scores_short qwen4_scores_matrix qwen4_cutoff_prompt qwen4_sparse_qk \
    qwen4_sparse_value qwen4_sparse_end qwen4_sparse_matrix qwen4_sparse_matrix_end qwen4_dense_wmma qwen4_hc_wmma qwen4_small_wmma qwen4_routed_wmma qwen4_ffn_input qwen4_ffn_gate qwen4_ffn_down qwen4_norm_decode \
    qwen4_verify_delta qwen4_attention_prompt qwen4_verify_partial qwen4_verify4 qwen4_verify2 qwen4_expert_prompt \
    qwen4_mix_q8 qwen4_cutoff qwen4_iq4_matrix_prompt qwen4_q8_matrix_prompt qwen4_routed16_prompt qwen4_projection32_prompt
all: $(addprefix build/workspace/,$(addsuffix .spv,$(WORKSPACE_SHADERS)))
build/workspace/%.spv: build/%.spv tools/workspace-shader.rb
	@mkdir -p $(@D)
	ruby tools/workspace-shader.rb $< $@

all: build/qwen4_hc_wmma.spv
build/qwen4_hc_wmma.spv: shaders/qwen4_dense_wmma.comp shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DFUSE_HC -O $< -o $@

all: build/qwen4_small_wmma.spv
build/qwen4_small_wmma.spv: shaders/qwen4_dense_wmma.comp shaders/qwen4_matrix_half.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DSMALL_TILE -O $< -o $@
