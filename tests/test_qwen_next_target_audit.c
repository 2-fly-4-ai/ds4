/* Diagnostic only: record a real sampled MTP continuation, then teacher-force
 * its committed tokens through scalar target inference. Compare every full
 * logit row and the final live target state, not just argmax or output text.
 * A different draft is permitted; changing the target distribution is not.
 * Compile against an explicitly pinned source via DS4_AUDIT_SOURCE. */
#ifndef DS4_AUDIT_SOURCE
#define DS4_AUDIT_SOURCE "../ds4.c"
#endif
#include DS4_AUDIT_SOURCE

#define TOKENS 256
#define SNAP_LIMIT (768ull * 1024 * 1024)
#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "NEXT_TARGET_FAIL line=%d %s: %s\n", __LINE__, #x, err); exit(2); } } while (0)

static char *read_text(const char *path) {
    char err[128] = {0};
    FILE *f = fopen(path, "rb"); REQUIRE(f);
    REQUIRE(!fseek(f, 0, SEEK_END));
    long n = ftell(f); REQUIRE(n >= 0 && n < 1024 * 1024);
    rewind(f);
    char *p = calloc((size_t)n + 1, 1); REQUIRE(p);
    REQUIRE(fread(p, 1, (size_t)n, f) == (size_t)n);
    /* These checked-in fixture files carry one formatting newline which is
     * not part of the archived API message. Preserve all interior newlines. */
    if(n && p[n-1]=='\n')p[n-1]=0;
    REQUIRE(!fclose(f)); return p;
}

/* Canonical target state omits ONLY the private predictor's live-row counter
 * and its tensors. Those proposals may differ while the target stays exact.
 * Header, tokens, logits, all target KV/GDN, PLE and RoPE positions remain. */
static void target_state(ds4_session *s, ds4_session_snapshot *out) {
    char err[512] = {0}; ds4_session_snapshot full = {0};
    REQUIRE(ds4_session_payload_bytes(s) <= SNAP_LIMIT);
    REQUIRE(!ds4_session_save_snapshot(s, &full, err, sizeof(err)));
    REQUIRE(full.len <= SNAP_LIMIT);
    out->ptr = malloc(full.len); REQUIRE(out->ptr);
    const unsigned char *src = full.ptr;
    unsigned char *dst = out->ptr;
    uint64_t r = 0, w = 0;
#define COPY(n) do { uint64_t z = (n); REQUIRE(z <= full.len - r); memcpy(dst + w, src + r, z); r += z; w += z; } while (0)
    COPY((uint64_t)DS4_SESSION_PAYLOAD_U32_FIELDS * 4 +
         (uint64_t)s->checkpoint.len * 4 + (uint64_t)DS4_N_VOCAB * 4);
    REQUIRE(r + 4 <= full.len);
    uint32_t mtp_rows = (uint32_t)src[r] | (uint32_t)src[r+1] << 8 |
                        (uint32_t)src[r+2] << 16 | (uint32_t)src[r+3] << 24;
    r += 4;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (ds4_qwen4_layer_is_linear(il)) {
            COPY(qwen4_payload_lin_state_bytes() + qwen4_payload_lin_hist_bytes());
        } else {
            bool private = ds4_qwen4_layer_is_nextn(il);
            uint32_t rows = private ? mtp_rows : (uint32_t)s->checkpoint.len;
            uint64_t n = 2 * qwen4_payload_kv_bytes(rows) +
                         qwen4_payload_ik_bytes(rows) + qwen4_payload_block_key_bytes(rows);
            if (private) { REQUIRE(n <= full.len-r); r += n; }
            else COPY(n);
        }
    }
    COPY(full.len-r);
#undef COPY
    out->len = w; out->cap = full.len;
    ds4_session_snapshot_free(&full);
}

static bool same_logits(const float *a, const float *b, int step) {
    if (!memcmp(a, b, DS4_N_VOCAB * sizeof(float))) return true;
    uint32_t count = 0, first = DS4_N_VOCAB; float largest = 0;
    for (uint32_t i = 0; i < DS4_N_VOCAB; i++) {
        if (memcmp(a+i, b+i, sizeof(float))) {
            if (!count) first = i;
            count++; largest = fmaxf(largest, fabsf(a[i]-b[i]));
        }
    }
    fprintf(stderr, "NEXT_TARGET_LOGITS_DIFF step=%d count=%u first=%u max_abs=%.9g top_record=%d top_scalar=%d\n",
            step, count, first, largest, sample_argmax(a,DS4_N_VOCAB), sample_argmax(b,DS4_N_VOCAB));
    return false;
}

static void warmup(ds4_session *s) {
    char err[512]={0}; ds4_tokens hello={0};
    ds4_encode_chat_prompt(s->engine,NULL,"Say hello.",DS4_THINK_NONE,&hello);
    REQUIRE(!ds4_session_sync(s,&hello,err,sizeof(err)));
    for(int done=0;done<8;) {
        int first=ds4_session_argmax(s), out[8];
        if(ds4_token_is_stop_for_think_mode(s->engine,first,DS4_THINK_NONE))break;
        int n=ds4_session_eval_speculative_argmax(s,first,8-done,
            ds4_token_eos(s->engine),out,8-done,err,sizeof(err));
        REQUIRE(n>0 && n<=8-done); done+=n;
        if(ds4_token_is_stop_for_think_mode(s->engine,out[n-1],DS4_THINK_NONE))break;
    }
    ds4_session_invalidate(s); ds4_tokens_free(&hello);
}

/* Exercise the exact helpers used by the production Qwen Next cycle, not
 * the older generic test-hook sampler. No engine or accelerator is opened. */
static int sampler_contract(void) {
    char err[128]={0};
    static const float cases[][5] = {
        {.62f,.27f,.11f,0,0}, {.2f,.2f,.2f,.2f,.2f},
        {1,0,0,0,0}, {.999f,.0007f,.0003f,0,0}
    };
    const int trials=200000;
    uint32_t old_vocab=g_ds4_shape.n_vocab;
    g_ds4_shape.n_vocab=5;
    ds4_session s={0}; float probs[5]; s.sample_probs=probs;
    for(size_t c=0;c<sizeof(cases)/sizeof(cases[0]);c++)for(int draft=0;draft<5;draft++) {
        int counts[5]={0}; uint64_t rng=1234567+c*101+draft;
        for(int n=0;n<trials;n++) {
            memcpy(probs,cases[c],sizeof(probs));
            int token=draft;
            if(!speculative_point_accept(probs[draft],1,&rng))
                token=speculative_point_replacement(&s,draft,&rng);
            REQUIRE(token>=0 && token<5); counts[token]++;
        }
        for(int i=0;i<5;i++) {
            double p=cases[c][i], observed=(double)counts[i]/trials;
            double tolerance=6*sqrt(p*(1-p)/trials)+4.0/trials;
            REQUIRE(fabs(observed-p)<=tolerance);
            if(p==0)REQUIRE(counts[i]==0);
        }
        printf("NEXT_PRODUCTION_SAMPLER case=%zu draft=%d trials=%d counts=%d,%d,%d,%d,%d PASS\n",
               c,draft,trials,counts[0],counts[1],counts[2],counts[3],counts[4]);
    }
    g_ds4_shape.n_vocab=old_vocab;
    puts("NEXT_PRODUCTION_SAMPLER_PASS cases=20 draws=4000000 no_model=1");
    return 0;
}

int main(int argc, char **argv) {
    char err[512] = {0};
    if(argc==2 && !strcmp(argv[1],"--sampler"))return sampler_contract();
    REQUIRE(argc == 6);
    setvbuf(stdout, NULL, _IOLBF, 0);
    REQUIRE(!getenv("DS4_QWEN4_SPEC_FORCE_ACCEPT"));
    ds4_engine_options opt = {.model_path=argv[1], .ple_path=argv[2],
        .backend=DS4_BACKEND_METAL, .context_size=16384, .warm_weights=true,
        .power_percent=100, .glm_mtp=true, .dspark_exact_sampling=true};
    ds4_engine *e = NULL; REQUIRE(!ds4_engine_open(&e, &opt));
    REQUIRE(ds4_model_is_qwen4() && !ds4_model_is_deepseek41());
    char *system=read_text(argv[3]), *user=read_text(argv[4]);
    ds4_tokens prompt={0};
    ds4_encode_chat_prompt(e, *system?system:NULL, user, DS4_THINK_NONE, &prompt);
    free(system); free(user);
    REQUIRE(prompt.len > 0 && prompt.len < 16384-TOKENS);
    ds4_session *s=NULL; REQUIRE(!ds4_session_create(&s,e,16384));
    warmup(s);
    REQUIRE(!ds4_session_sync(s,&prompt,err,sizeof(err)));
    const size_t row = (size_t)DS4_N_VOCAB*sizeof(float);
    float *logits=malloc((TOKENS+1)*row); REQUIRE(logits);
    /* Include the distribution used to select the first committed token. */
    memcpy(logits,s->logits,row);
    int tokens[TOKENS], rounds=0, verified=0, accepted=0;
    uint64_t rng=42;
    for (int done=0; done<TOKENS;) {
        int out[2], first=ds4_session_sample(s,.7f,0,DS4_DEFAULT_TOP_P,DS4_DEFAULT_MIN_P,&rng);
        uint64_t cycles=s->qwen4_spec_cycles, accepts=s->qwen4_spec_accepted;
        int cap=TOKENS-done<2?TOKENS-done:2;
        int n=ds4_session_eval_speculative(s,first,TOKENS-done,-1,.7f,0,
            DS4_DEFAULT_TOP_P,DS4_DEFAULT_MIN_P,&rng,out,cap,err,sizeof(err));
        REQUIRE(n>0 && n<=2 && n<=TOKENS-done);
        bool batched=s->qwen4_spec_cycles>cycles;
        if(n==2) {
            REQUIRE(batched && s->qwen4_verify_logits);
            memcpy((char*)logits+(done+1)*row,s->qwen4_verify_logits,row);
        }
        memcpy((char*)logits+(done+n)*row,s->logits,row);
        memcpy(tokens+done,out,(size_t)n*sizeof(int));
        verified+=batched; accepted+=(int)(s->qwen4_spec_accepted-accepts);
        done+=n; rounds++;
        printf("NEXT_TARGET_ROUND done=%d n=%d verified=%d accepted=%d rng=%llu\n",
               done,n,batched,s->qwen4_spec_accepted>accepts,(unsigned long long)rng);
    }
    REQUIRE(verified>0 && accepted>0 && accepted<verified);
    ds4_session_snapshot expected={0}; target_state(s,&expected);
    ds4_session_free(s);
    /* A fresh session gives an independent target-only cold prefill. No
     * restore or diagnostic mutation is inserted into the recorded MTP run. */
    REQUIRE(!ds4_session_create(&s,e,16384));
    REQUIRE(!ds4_session_sync(s,&prompt,err,sizeof(err)));
    int differences=!same_logits(logits,s->logits,0);
    for (int i=0;i<TOKENS;i++) {
        REQUIRE(!ds4_session_eval(s,tokens[i],err,sizeof(err)));
        if (!same_logits((float*)((char*)logits+(i+1)*row),s->logits,i+1)) differences++;
    }
    ds4_session_snapshot actual={0}; target_state(s,&actual);
    bool state_equal=actual.len==expected.len && !memcmp(actual.ptr,expected.ptr,actual.len);
    FILE *f=fopen(argv[5],"wb"); REQUIRE(f);
    REQUIRE(fwrite(tokens,sizeof(int),TOKENS,f)==TOKENS);
    REQUIRE(fwrite(logits,row,TOKENS+1,f)==TOKENS+1);
    REQUIRE(fwrite(expected.ptr,1,expected.len,f)==expected.len);
    REQUIRE(!fclose(f));
    printf("NEXT_TARGET_AUDIT prompt=%d tokens=%d rounds=%d verified=%d accepts=%d logit_mismatch_steps=%d target_state_equal=%d target_bytes=%llu\n",
           prompt.len,TOKENS,rounds,verified,accepted,differences,state_equal,(unsigned long long)expected.len);
    ds4_session_snapshot_free(&actual); ds4_session_snapshot_free(&expected);
    free(logits); ds4_session_free(s); ds4_tokens_free(&prompt); ds4_engine_close(e);
    return differences || !state_equal ? 2 : 0;
}
