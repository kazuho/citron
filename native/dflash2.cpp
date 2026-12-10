#include "llama-context.h"
#include "llama-model.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

// Give feature injection its own graph workspace. The forecast scheduler can
// then replay its last token graph. Both graphs use the same weights, Vulkan
// backend and K/V cells managed by the draft context.
struct FeatureInjector {
    llama_batch_allocr allocator;
    llm_graph_result graph;
    llama_adapter_loras adapters;
    ggml_backend_sched_ptr scheduler;
    ggml_backend_t cpu;
    bool allocated = false;

    explicit FeatureInjector(llama_context &ctx) :
        allocator(ctx.get_model().hparams.n_pos_per_embd()), graph(ctx.graph_max_nodes()) {
        auto primary = ctx.get_sched();
        std::vector<ggml_backend_t> backends;
        std::vector<ggml_backend_buffer_type_t> types;
        for (int i = 0; i < ggml_backend_sched_get_n_backends(primary); ++i) {
            auto backend = ggml_backend_sched_get_backend(primary, i);
            backends.push_back(backend);
            types.push_back(ggml_backend_sched_get_buffer_type(primary, backend));
        }
        cpu = backends.back();
        scheduler.reset(ggml_backend_sched_new(backends.data(), types.data(), backends.size(),
                                               ctx.graph_max_nodes(), false, ctx.get_cparams().op_offload));
    }

    int inject(llama_context &ctx, const llama_batch_ext &batch) {
        auto &model = ctx.get_model();
        if (!allocator.init(batch, model.vocab, false)) return -1;
        auto memory = ctx.get_memory()->init_batch(allocator, ctx.n_batch(), false);
        if (!memory || memory->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) return -1;
        const auto &rows = memory->get_ubatch();
        if (rows.n_tokens != allocator.get_n_tokens() || !memory->apply()) return -1;

        llm_graph_params params{};
        params.model = &model;
        params.cparams = ctx.get_cparams();
        params.ubatch = rows;
        params.gtype = LLM_GRAPH_TYPE_DEFAULT;
        params.sched = scheduler.get();
        params.backend_cpu = cpu;
        params.loras = &adapters;
        params.mctx = memory.get();
        params.w_scales = &model.w_scales;
        params.res = &graph;
        if (!allocated || !graph.can_reuse(params)) {
            ggml_backend_sched_reset(scheduler.get());
            graph.reset();
            auto gf = model.build_graph(params);
            allocated = gf && ggml_backend_sched_alloc_graph(scheduler.get(), gf);
            if (!allocated) return -1;
        }
        graph.set_inputs(&rows);
        return ggml_backend_sched_graph_compute(scheduler.get(), graph.get_gf()) == GGML_STATUS_SUCCESS ? 0 : -1;
    }
};

struct Draft {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    llama_batch_ext *batch = nullptr;
    std::unique_ptr<FeatureInjector> injector;
    int window = 0;
    ~Draft() {
        injector.reset();
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }
};
extern "C" Draft *hm_draft_open(const char *path, int capacity) {
    llama_backend_init();
    ggml_backend_load_all();
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name("Vulkan0"), nullptr};
    if (!devices[0] || !std::strstr(ggml_backend_dev_description(devices[0]), "7900 XTX")) return nullptr;
    auto d = std::make_unique<Draft>();
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = -1;
    d->model = llama_model_load_from_file(path,mp);
    if (!d->model || llama_model_dflash_variant(d->model)!=LLAMA_DFLASH_VARIANT_DFLASH2 ||
        llama_model_dflash_selector_top_k(d->model)!=16 || llama_model_n_embd(d->model)!=2048 ||
        llama_model_target_layer_ids_n(d->model)!=5) return nullptr;
    auto cp = llama_context_default_params();
    // All five layers of this drafter attend to the same sliding window.
    // Keep room for the largest incoming batch as well as the live window.
    d->window = llama_model_n_swa(d->model);
    if (d->window!=2048 || llama_model_n_layer(d->model)!=5) return nullptr;
    cp.n_ctx = std::min(capacity,d->window+32);
    cp.n_batch = 32;
    cp.n_ubatch = 8;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    d->ctx = llama_init_from_model(d->model,cp);
    if (!d->ctx) return nullptr;
    llama_set_embeddings_nextn(d->ctx,true,false);
    llama_set_causal_attn(d->ctx,true);
    d->injector = std::make_unique<FeatureInjector>(*d->ctx);
    if (!d->injector->scheduler) return nullptr;
    d->batch = llama_batch_ext_init(d->ctx);
    return d->batch ? d.release() : nullptr;
}
extern "C" const int32_t *hm_draft_taps(Draft *d) { return llama_model_target_layer_ids(d->model); }
extern "C" void hm_draft_close(Draft *d) { delete d; }

// Only confirmed target features enter the persistent draft K/V cache.
extern "C" int hm_draft_inject(Draft *d, int pos, int n, const float *features) {
    if (n<1 || n>32) return -1;
    if (pos>d->window && !llama_memory_seq_rm(llama_get_memory(d->ctx),0,0,pos-d->window)) return -1;
    llama_batch_ext_clear(d->batch);
    for (int i=0;i<n;i++) {
        const llama_pos p[] = {pos+i,pos+i,pos+i,0};
        int idx = llama_batch_ext_add_embd(d->batch,0,{features+i*10240,1,10240});
        if (idx!=i || !llama_batch_ext_set_pos(d->batch,i,p) || !llama_batch_ext_set_output_logits(d->batch,i,false)) return -1;
    }
    int rc = d->injector->inject(*d->ctx,*d->batch);
    if (rc != 0) llama_memory_seq_rm(llama_get_memory(d->ctx),0,pos,-1);
    return rc;
}

extern "C" int hm_draft_lattice(Draft *d, int pos, int anchor, int width, float *out) {
    if (width < 2 || width > 8) return -1;
    llama_batch_ext_clear(d->batch);
    for (int i=0;i<width;i++) {
        const llama_pos p[] = {pos+i,pos+i,pos+i,0};
        int idx = llama_batch_ext_add_token(d->batch,0,i ? 248077 : anchor);
        if (idx!=i || !llama_batch_ext_set_pos(d->batch,i,p) || !llama_batch_ext_set_output_logits(d->batch,i,false)) return -1;
    }
    int rc = llama_process(d->ctx,LLAMA_PROCESS_TYPE_DECODE,d->batch);
    if (rc) return rc;
    const float *lattice = llama_get_embeddings_nextn(d->ctx);
    if (!lattice) return -1;
    for (int i=1;i<width;i++) std::memcpy(out+(i-1)*272,lattice+i*2048,272*sizeof(float));
    return llama_memory_seq_rm(llama_get_memory(d->ctx),0,pos,-1) ? 0 : -1;
}
