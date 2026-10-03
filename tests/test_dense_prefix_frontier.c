/* Cold versus automatic aligned-prefix reuse, including GPU-pool ownership,
 * complete state/logits/RNG parity, invalidation and failure recovery. */
#include "../ds4.c"
#define REQUIRE(x) do { if(!(x)){fprintf(stderr,"FAIL %d %s: %s\n",__LINE__,#x,err);exit(2);} }while(0)
typedef struct { int stop_at; bool stopped; } cancel_test;
static bool cancel_requested(void *ud) { return ((cancel_test *)ud)->stopped; }
static void cancel_progress(void *ud, const char *event, int current, int total) {
    (void)total;
    cancel_test *c = ud;
    if (!strcmp(event,"prefill_chunk") && current >= c->stop_at) c->stopped=true;
}
int main(int argc,char **argv) {
    char err[256]={0};REQUIRE(argc==2 || (argc==3 && !strcmp(argv[2],"edges")));setvbuf(stdout,NULL,_IOLBF,0);
    ds4_engine_options opt={.model_path=argv[1],.backend=DS4_BACKEND_METAL,
        .context_size=4096,.warm_weights=true,.power_percent=100};
    ds4_engine *e=NULL;REQUIRE(!ds4_engine_open(&e,&opt));
    const int lengths[]={26,40,52,80,129,151};
    const char *questions[]={"Write a Python cache with tests.","Tell a story about a robot gardener.",
        "Return JSON for a three-step deployment plan.","Explain transaction isolation clearly.",
        "Write TypeScript to validate an email address.","Write a short poem about an archive."};
    const char *only=getenv("PREFIX_TEST_CASE");
    int first=only?atoi(only):0;
    REQUIRE(first>=0&&first<6&&(!only||argc==2));
    for(int c=first;c<(only?first+1:(argc==3?1:6));c++) {
    char system[26000]="You are a careful assistant. ";
    for(int i=0;i<lengths[c];i++)strcat(system,"Reference note: the archive stores versioned documents with checksummed writes and recovery from committed transactions.\n");
    ds4_tokens p[2]={{0},{0}};
    ds4_encode_chat_prompt(e,system,questions[c],DS4_THINK_NONE,&p[0]);
    ds4_encode_chat_prompt(e,system,questions[(c+1)%6],DS4_THINK_NONE,&p[1]);
    int common=0;while(common<p[0].len&&common<p[1].len&&p[0].v[common]==p[1].v[common])common++;
    ds4_session *cached=NULL,*cold=NULL;REQUIRE(!ds4_session_create(&cached,e,4096));
    unsetenv("DS4_QWEN_PREFIX_DISABLE");
    double t=now_sec();
    REQUIRE(!ds4_session_sync(cached,&p[0],err,sizeof(err)));
    double first_sec=now_sec()-t;
    int anchor=ds4_session_cached_prefix_pos(cached,common,p[1].len);
    REQUIRE(anchor>=512&&anchor<=2048&&anchor<p[0].len);
    size_t cache_bytes=cached->qwen_prefix.bytes;
    REQUIRE(cache_bytes<=512u*1024u*1024u);
    REQUIRE(ds4_session_mark_rewind_point(cached));
    REQUIRE(ds4_session_can_rewind_to(cached,p[0].len));
    REQUIRE(ds4_session_cached_prefix_pos(cached,p[0].len,p[0].len)==p[0].len);
    REQUIRE(ds4_session_cached_prefix_pos(cached,p[0].len,p[0].len+16)==anchor);
    for(int j=0;j<8;j++){int tok=ds4_session_sample(cached,0,0,1,0,NULL);REQUIRE(!ds4_session_eval(cached,tok,err,sizeof(err)));}
    REQUIRE(!ds4_session_create(&cold,e,4096));
    setenv("DS4_QWEN_PREFIX_DISABLE","1",1);
    t=now_sec();REQUIRE(!ds4_session_sync(cold,&p[1],err,sizeof(err)));double cold_sec=now_sec()-t;
    const size_t rb=DS4_N_VOCAB*sizeof(float);float *rows=malloc(33*rb);REQUIRE(rows);
    REQUIRE(ds4_session_mark_rewind_point(cold));void *state=malloc(cold->qwen_hot.bytes);REQUIRE(state);
    size_t state_bytes=cold->qwen_hot.bytes;memcpy(state,cold->qwen_hot.data,state_bytes);
    int ids[32];uint64_t rngs[32],rng=42;
    for(int j=0;j<=32;j++) {
        memcpy((char*)rows+j*rb,cold->logits,rb);if(j==32)break;
        ids[j]=ds4_session_sample(cold,.7f,40,.95f,0,&rng);rngs[j]=rng;
        REQUIRE(!ds4_session_eval(cold,ids[j],err,sizeof(err)));
    }
    ds4_session_free(cold);
    if (argc==3) {
        /* Another decode can leave draft KV beyond the retained prefix.
         * Cold prefill clears it; restored-prefix prefill must do the same. */
        const uint64_t stride=(uint64_t)DS4_N_HEAD_KV*DS4_N_HEAD_DIM*sizeof(float);
        const uint64_t off=(uint64_t)anchor*stride;
        const uint64_t bytes=(g_mtp_pool.kv_cap-anchor)*stride;
        ds4_gpu_tensor *k=ds4_gpu_tensor_view(g_mtp_pool.k_cache,off,bytes);
        ds4_gpu_tensor *v=ds4_gpu_tensor_view(g_mtp_pool.v_cache,off,bytes);
        REQUIRE(k&&v);
        REQUIRE(ds4_gpu_tensor_fill_f32(k,123.0f,bytes/sizeof(float)));
        REQUIRE(ds4_gpu_tensor_fill_f32(v,-456.0f,bytes/sizeof(float)));
        ds4_gpu_tensor_free(k);ds4_gpu_tensor_free(v);
    }
    unsetenv("DS4_QWEN_PREFIX_DISABLE");
    REQUIRE(ds4_session_cached_prefix_pos(cached,common,p[1].len)==anchor);
    REQUIRE(ds4_session_can_rewind_to(cached,anchor));
    t=now_sec(); /* Engine sync must choose and restore the prefix itself. */
    REQUIRE(!ds4_session_sync(cached,&p[1],err,sizeof(err)));double warm_sec=now_sec()-t;
    REQUIRE(ds4_session_mark_rewind_point(cached));
    REQUIRE(state_bytes==cached->qwen_hot.bytes&&!memcmp(state,cached->qwen_hot.data,state_bytes));
    rng=42;
    if(argc==3)setenv("DS4_QWEN_MTP_K","2",1);
    uint64_t drafts=cached->mtp_probe_total;
    for(int j=0;j<=32;) {
        REQUIRE(!memcmp((char*)rows+j*rb,cached->logits,rb));if(j==32)break;
        int tok=ds4_session_sample(cached,.7f,40,.95f,0,&rng);REQUIRE(tok==ids[j]&&rng==rngs[j]);
        if(argc==3) {
            int accepted[8];
            int n=ds4_session_eval_speculative(cached,tok,32-j,-1,.7f,40,.95f,0,
                                              &rng,accepted,8,err,sizeof(err));
            REQUIRE(n>0&&n<=32-j);
            for(int k=0;k<n;k++)REQUIRE(accepted[k]==ids[j+k]);
            REQUIRE(rng==rngs[j+n-1]);j+=n;
        } else {
            REQUIRE(!ds4_session_eval(cached,tok,err,sizeof(err)));j++;
        }
    }
    if(argc==3) {
        REQUIRE(cached->mtp_probe_total>drafts);
        printf("MTP after poisoned-tail prefix restore: %llu drafts, committed logits/tokens/RNG exact\n",
               (unsigned long long)(cached->mtp_probe_total-drafts));
        unsetenv("DS4_QWEN_MTP_K");
        /* Extend a non-aligned full prompt after real MTP generation. Reuse
         * must choose the aligned frontier, not the partial final batch. Run
         * reuse FIRST so a cold reference cannot accidentally clear stale KV. */
        ds4_tokens extended={.len=p[1].len+16};
        extended.v=malloc((size_t)extended.len*sizeof(int));REQUIRE(extended.v);
        memcpy(extended.v,cached->checkpoint.v,(size_t)extended.len*sizeof(int));
        REQUIRE(ds4_session_cached_prefix_pos(cached,extended.len,extended.len)==anchor);
        REQUIRE(!ds4_session_sync(cached,&extended,err,sizeof(err)));
        REQUIRE(ds4_session_mark_rewind_point(cached));
        size_t n=cached->qwen_hot.bytes;
        void *extended_state=malloc(n);REQUIRE(extended_state);
        memcpy(extended_state,cached->qwen_hot.data,n);
        REQUIRE(!ds4_session_create(&cold,e,4096));
        setenv("DS4_QWEN_PREFIX_DISABLE","1",1);
        REQUIRE(!ds4_session_sync(cold,&extended,err,sizeof(err)));
        REQUIRE(ds4_session_mark_rewind_point(cold));
        REQUIRE(n==cold->qwen_hot.bytes&&!memcmp(extended_state,cold->qwen_hot.data,n));
        ds4_session_free(cold);free(extended_state);free(extended.v);
        unsetenv("DS4_QWEN_PREFIX_DISABLE");
        puts("MTP then extended partial prompt: full state/logits exact");
    }
    ds4_session_invalidate(cached);
    REQUIRE(!ds4_session_cached_prefix_pos(cached,common,p[1].len));
    REQUIRE(!ds4_session_can_rewind_to(cached,anchor));
    if (argc==3) {
        cancel_test cancel={.stop_at=anchor+16};
        ds4_session_set_cancel(cached,cancel_requested,&cancel);
        ds4_session_set_progress(cached,cancel_progress,&cancel);
        REQUIRE(ds4_session_sync(cached,&p[1],err,sizeof(err))==DS4_SESSION_SYNC_INTERRUPTED);
        REQUIRE(cancel.stopped && !ds4_session_cached_prefix_pos(cached,common,p[1].len));
        ds4_session_set_cancel(cached,NULL,NULL);
        ds4_session_set_progress(cached,NULL,NULL);
        ds4_session_invalidate(cached);
        int old=p[1].v[p[1].len-1];p[1].v[p[1].len-1]=DS4_N_VOCAB;
        REQUIRE(ds4_session_sync(cached,&p[1],err,sizeof(err))!=0);
        REQUIRE(!ds4_session_cached_prefix_pos(cached,common,p[1].len));
        p[1].v[p[1].len-1]=old;
        ds4_session_invalidate(cached);
        REQUIRE(!ds4_session_sync(cached,&p[1],err,sizeof(err)));
        REQUIRE(ds4_session_mark_rewind_point(cached));
        REQUIRE(state_bytes==cached->qwen_hot.bytes&&!memcmp(state,cached->qwen_hot.data,state_bytes));
        REQUIRE(!ds4_session_cached_prefix_pos(cached,10,p[1].len)); /* edited early prefix */
        setenv("DS4_KV_REWIND_REUSE","0",1);
        REQUIRE(!ds4_session_cached_prefix_pos(cached,common,p[1].len));
        unsetenv("DS4_KV_REWIND_REUSE");
        const size_t cap=cached->qwen_prefix.cap;
        REQUIRE(!session_qwen_hot_copy(cached,true,&cached->qwen_prefix,64));
        REQUIRE(cached->qwen_prefix.cap==cap); /* budget refusal allocates nothing */
        for(int k=0;k<4;k++) {
            int tok=ds4_session_sample(cached,0,0,1,0,NULL);
            REQUIRE(!ds4_session_eval(cached,tok,err,sizeof(err)));
        }
        REQUIRE(ds4_session_can_rewind_to(cached,p[1].len));
        ds4_session_rewind(cached,p[1].len);
        REQUIRE(ds4_session_mark_rewind_point(cached));
        REQUIRE(state_bytes==cached->qwen_hot.bytes&&!memcmp(state,cached->qwen_hot.data,state_bytes));
        for(int extra=1;extra>=0;extra--) {
            ds4_tokens short_prompt=p[1];short_prompt.len=anchor+extra;
            REQUIRE(!ds4_session_create(&cold,e,4096));
            setenv("DS4_QWEN_PREFIX_DISABLE","1",1);
            REQUIRE(!ds4_session_sync(cold,&short_prompt,err,sizeof(err)));
            REQUIRE(ds4_session_mark_rewind_point(cold));
            size_t n=cold->qwen_hot.bytes;
            memcpy(state,cold->qwen_hot.data,n);
            ds4_session_free(cold);
            unsetenv("DS4_QWEN_PREFIX_DISABLE");
            REQUIRE(ds4_session_can_rewind_to(cached,anchor));
            ds4_session_rewind(cached,anchor);
            REQUIRE(!ds4_session_sync(cached,&short_prompt,err,sizeof(err)));
            REQUIRE(ds4_session_mark_rewind_point(cached));
            REQUIRE(cached->qwen_hot.bytes==n&&!memcmp(state,cached->qwen_hot.data,n));
        }
        puts("EDGES cancellation bad-token recovery budget early-edit full-prompt-rewind exact-anchor one-token-tail: PASS");
    }
    printf("FRONTIER common=%d anchor=%d prompt=%d snapshot_bytes=%zu first_seconds=%.6f cold_seconds=%.6f reuse_seconds=%.6f full_state_logits_rng_exact=1 continuation_rows=33 invalidation_safe=1\n",common,anchor,p[1].len,cache_bytes,first_sec,cold_sec,warm_sec);
    free(state);free(rows);ds4_session_free(cached);ds4_tokens_free(&p[0]);ds4_tokens_free(&p[1]);}
    ds4_engine_close(e);return 0;
}
