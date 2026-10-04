/* Metadata-only audit: no weights, Metal initialization, or inference.
 * Exercise the real memory estimator and public checkpoint validity contract. */
#include "../ds4.c"
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"GLM_CONTRACT_FAIL %d %s\n",__LINE__,#x); return 2; } } while(0)

static int malformed_payload_contract(void) {
    int failures = 0;
    const char *names[] = {"bad-header", "short-logits", "bad-compact-count", "bad-index-count"};
    for (int mode = 0; mode < 4; mode++) {
        ds4_engine *e = calloc(1, sizeof(*e));
        ds4_session *s = calloc(1, sizeof(*s));
        CHECK(e && s);
        e->backend = DS4_BACKEND_METAL;
        s->engine = e; s->ctx_size = 1024;
        s->glm_graph_ready = true; s->glm_graph.glm53 = true;
        s->glm_graph.ctx_size = 1024; s->glm_graph.ctx_cap = 1024;
        s->glm_graph.normal_layers = 1;
        s->checkpoint_valid = true; s->checkpoint.len = 512;
        s->glm_rewind_valid = true; s->glm_rewind_pos = 512;
        s->logits = malloc((size_t)DS4_N_VOCAB * sizeof(float));
        float *replacement = calloc(DS4_N_VOCAB, sizeof(float));
        CHECK(s->logits && replacement);
        for (uint32_t i = 0; i < DS4_N_VOCAB; i++) s->logits[i] = -123.0f;
        uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS] = {
            DS4_SESSION_PAYLOAD_MAGIC, DS4_SESSION_PAYLOAD_VERSION,
            1024, 256, 1024, 1024, 0, 1, 1,
            DS4_N_KEY_MLA, DS4_N_VALUE_MLA, DS4_N_VOCAB, 1
        };
        if (mode == 0) h[0] = 0;
        FILE *fp = tmpfile(); CHECK(fp);
        char err[256] = {0};
        for (uint32_t i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++)
            CHECK(payload_write_u32(fp, h[i], err, sizeof(err)) == 0);
        CHECK(payload_write_u32(fp, 1, err, sizeof(err)) == 0);
        size_t rows = mode == 1 ? DS4_N_VOCAB / 2 : DS4_N_VOCAB;
        CHECK(fwrite(replacement, sizeof(float), rows, fp) == rows);
        if (mode != 1) {
            CHECK(payload_write_u32(fp, mode == 2 ? 1 : 0, err, sizeof(err)) == 0);
            CHECK(payload_write_u32(fp, 1, err, sizeof(err)) == 0);
        }
        /* Advertise a complete logits span even when the physical stream is
         * truncated, exercising partial fread mutation, not only size checks.
         * Every fixture fails before accelerator synchronization/access. */
        uint64_t bytes = (DS4_SESSION_PAYLOAD_U32_FIELDS + 3ull) * 4 +
                         (uint64_t)DS4_N_VOCAB * sizeof(float);
        rewind(fp);
        int rc = ds4_session_load_payload(s, fp, bytes, err, sizeof(err));
        CHECK(rc != 0);
        bool unchanged = true;
        for (uint32_t i = 0; i < DS4_N_VOCAB; i++)
            if (s->logits[i] != -123.0f) unchanged = false;
        bool safe = unchanged || (!s->checkpoint_valid && !s->glm_rewind_valid);
        if (mode == 0) safe = unchanged && s->checkpoint_valid && s->glm_rewind_valid;
        printf("GLM_PAYLOAD_FAILURE case=%s unchanged=%d checkpoint=%d mark=%d safe=%d error=%s\n",
               names[mode], unchanged, s->checkpoint_valid, s->glm_rewind_valid, safe, err);
        if (!safe) failures++;
        fclose(fp); free(replacement); free(s->logits); free(s); free(e);
    }
    return failures;
}

int main(void) {
    g_ds4_shape = DS4_SHAPE_GLM53;
    /* Match the fourteen tensors in glm53_graph_prefill_workspace_ensure.
     * Deferring only this group cannot remove the generic batch workspace.
     * This accounting does not initialize Metal or relax the memory guard. */
    const uint64_t hc_dim=(uint64_t)DS4_N_HC*DS4_N_EMBD;
    const uint64_t hc_mix=2ull*DS4_N_HC+(uint64_t)DS4_N_HC*DS4_N_HC;
    const uint64_t projection=(uint64_t)DS4_N_KDA_HEAD*DS4_N_KDA_HEAD_DIM;
    const uint64_t hc_kda_row_bytes=(4*hc_dim+2*hc_mix+6*projection+
                                    DS4_N_KDA_HEAD_DIM+DS4_N_KDA_HEAD)*sizeof(float);
    const int chunks[] = {4096, 2048, 1024, 512, 256};
    for (size_t i=0;i<sizeof(chunks)/sizeof(chunks[0]);i++) {
        char value[16];snprintf(value,sizeof(value),"%d",chunks[i]);
        setenv("DS4_GLM53_PREFILL_CHUNK",value,1);
        const uint64_t bytes=glm_graph_workspace_bytes_for_cap(4096,4096,false);
        printf("GLM_WORKSPACE chunk=%d context=4096 bytes=%llu GiB=%.6f\n",
               chunks[i],(unsigned long long)bytes,(double)bytes/1073741824.0);
        const uint64_t hc_kda_bytes=hc_kda_row_bytes*chunks[i];
        CHECK(bytes>=hc_kda_bytes);
        printf("GLM_WORKSPACE_GROUP chunk=%d hc_kda_bytes=%llu other_bytes=%llu "
               "lazy_hc_kda_saving_vs4096_GiB=%.6f\n",chunks[i],
               (unsigned long long)hc_kda_bytes,
               (unsigned long long)(bytes-hc_kda_bytes),
               (double)(hc_kda_row_bytes*(4096-chunks[i]))/1073741824.0);
    }
    unsetenv("DS4_GLM53_PREFILL_CHUNK");
    ds4_engine *e=calloc(1,sizeof(*e));
    ds4_session *s=calloc(1,sizeof(*s));CHECK(e&&s);
    e->backend=DS4_BACKEND_METAL;s->engine=e;s->glm_graph.glm53=true;
    s->checkpoint_valid=true;s->checkpoint.len=512;
    s->glm_rewind_valid=true;s->glm_rewind_pos=512;
    CHECK(ds4_session_can_rewind_to(s,512));
    int failures=0;
#define EXPECT_QUERY(name_,pos_,expected_) do { \
        const bool actual_=ds4_session_can_rewind_to(s,(pos_)); \
        printf("GLM_REWIND_QUERY case=%s actual=%d expected=%d\n", \
               (name_),actual_,(expected_)); \
        if(actual_!=(expected_))failures++; \
    } while(0)
    EXPECT_QUERY("exact-live-mark",512,true);
    EXPECT_QUERY("different-position",511,false);
    s->checkpoint_valid=false;
    EXPECT_QUERY("invalid-checkpoint",512,false);
    s->checkpoint_valid=true;s->checkpoint.len=511;
    EXPECT_QUERY("mark-beyond-live-tokens",512,false);
    s->checkpoint.len=512;s->glm_rewind_valid=false;
    EXPECT_QUERY("invalid-mark",512,false);
    s->glm_rewind_valid=true;s->glm_rewind_pos=-1;
    EXPECT_QUERY("negative-mark",-1,false);
    s->glm_rewind_pos=0;
    EXPECT_QUERY("zero-mark",0,false);
    s->glm_rewind_pos=512;
    ds4_session_glm_reset_dense_cache(s);
    EXPECT_QUERY("reset-dense-cache",512,false);
    s->glm_rewind_valid=true;
    ds4_session_invalidate(s);
    printf("GLM_INVALIDATE checkpoint_valid=%d checkpoint_len=%d saved_valid=%d can_rewind=%d\n",
           s->checkpoint_valid,s->checkpoint.len,s->glm_rewind_valid,
           ds4_session_can_rewind_to(s,512));
    EXPECT_QUERY("public-invalidate",512,false);
    /* A position-range check alone is not enough: replaying a different
     * suffix can grow the timeline beyond an obsolete saved mark again. */
    s->checkpoint_valid=true;s->checkpoint.len=768;
    s->glm_rewind_valid=true;s->glm_rewind_pos=512;
    ds4_session_rewind(s,256);
    s->checkpoint_valid=true;s->checkpoint.len=768;
    EXPECT_QUERY("rewind-below-mark-then-regrow",512,false);
    s->glm_rewind_valid=true;s->checkpoint_valid=false;s->checkpoint.len=0;
    CHECK(!ds4_session_mark_rewind_point(s)); /* fails before any GPU access */
    s->checkpoint_valid=true;s->checkpoint.len=512;
    EXPECT_QUERY("failed-replacement-mark-then-regrow",512,false);
#undef EXPECT_QUERY
    free(s);free(e);
    failures += malformed_payload_contract();
    printf("GLM prefix contract: %s failures=%d\n",failures?"FAIL":"PASS",failures);
    return failures?2:0;
}
