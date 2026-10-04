/* Same-owner borrowed KV versus independent cold FULL-state oracle. The
 * oracle includes attention and private MTP KV; never compare only the new
 * recurrent-only snapshot with itself. One model process, bounded contexts. */
#include "../ds4.c"
#define REQUIRE(x) do { if(!(x)){fprintf(stderr,"OWNER_PREFIX_FAIL line=%d %s: %s\n",__LINE__,#x,err);exit(2);} }while(0)
#define TRACE 32
typedef struct { void *data; size_t bytes; } full_state;
static void save_full(ds4_session *s,full_state *state) {
    char err[256]={0};REQUIRE(ds4_session_mark_rewind_point(s));
    REQUIRE(s->qwen_hot.bytes < (size_t)4*1024*1024*1024);
    state->bytes=s->qwen_hot.bytes;state->data=malloc(state->bytes);REQUIRE(state->data);
    memcpy(state->data,s->qwen_hot.data,state->bytes);
}
static void same_full(ds4_session *s,const full_state *state,const char *stage) {
    char err[256]={0};REQUIRE(ds4_session_mark_rewind_point(s));
    if(state->bytes!=s->qwen_hot.bytes || memcmp(state->data,s->qwen_hot.data,state->bytes)) {
        fprintf(stderr,"OWNER_PREFIX_DIFF stage=%s bytes=%zu actual=%zu\n",stage,state->bytes,s->qwen_hot.bytes);
        if(state->bytes==s->qwen_hot.bytes) {
            const unsigned char *a=state->data,*b=s->qwen_hot.data;
            size_t first=state->bytes,last=0,count=0;
            for(size_t i=0;i<state->bytes;i++)if(a[i]!=b[i]) {
                if(first==state->bytes)first=i;last=i;count++;
            }
            fprintf(stderr,"OWNER_PREFIX_DIFF_BYTES first=%zu last=%zu count=%zu\n",first,last,count);
            uint64_t offset=0;
#define OWNER_REGION(name,n) do { uint64_t span=(n); \
    if(first>=offset && first<offset+span)fprintf(stderr,"OWNER_PREFIX_DIFF_REGION name=%s relative=%llu bytes=%llu\n", \
        name,(unsigned long long)(first-offset),(unsigned long long)span);offset+=span; }while(0)
            OWNER_REGION("gdn-conv",(uint64_t)DS4_N_LAYER*QWEN_GDN_QKV*4*4);
            OWNER_REGION("gdn-state",(uint64_t)DS4_N_LAYER*QWEN_GDN_V_HEADS*128*128*4);
            uint64_t kvrow=(uint64_t)DS4_N_HEAD_KV*DS4_N_HEAD_DIM*4;
            for(uint32_t il=0;il<DS4_N_LAYER;il++)if(!s->engine->weights.layer[il].qwen_linear_attn) {
                char name[40];snprintf(name,sizeof(name),"layer-%u-key",il);OWNER_REGION(name,s->checkpoint.len*kvrow);
                snprintf(name,sizeof(name),"layer-%u-value",il);OWNER_REGION(name,s->checkpoint.len*kvrow);
            }
            if(g_mtp_pool.inited) {
                uint32_t rows=(uint32_t)s->checkpoint.len<g_mtp_pool.kv_cap?s->checkpoint.len:g_mtp_pool.kv_cap;
                OWNER_REGION("private-mtp-key",rows*kvrow);OWNER_REGION("private-mtp-value",rows*kvrow);
            }
            OWNER_REGION("logits",DS4_N_VOCAB*sizeof(float));OWNER_REGION("hidden",DS4_N_EMBD*sizeof(float));
            OWNER_REGION("mtp-prev-fused",sizeof(g_mtp_prev_fused));OWNER_REGION("mtp-verified-fused",sizeof(g_mtp_verified_fused));
#undef OWNER_REGION
        }
    }
    REQUIRE(state->bytes==s->qwen_hot.bytes && !memcmp(state->data,s->qwen_hot.data,state->bytes));
    printf("OWNER_PREFIX_EQUAL stage=%s full_bytes=%zu\n",stage,state->bytes);
}
static void poison_draft(void) {
    char err[256]={0};if(!g_mtp_pool.inited)return;
    uint64_t n=(uint64_t)g_mtp_pool.kv_cap*DS4_N_HEAD_KV*DS4_N_HEAD_DIM;
    REQUIRE(ds4_gpu_tensor_fill_f32(g_mtp_pool.k_cache,123,n));
    REQUIRE(ds4_gpu_tensor_fill_f32(g_mtp_pool.v_cache,-456,n));
}
/* Reproduce the near-boundary miss from the real API fixture: a longer
 * prompt's owner mark is beyond the next prompt. The portable fallback must
 * rebuild a usable owner mark without changing the independent cold oracle. */
static void prime_recapture(ds4_session *s, ds4_tokens *a) {
    if (!getenv("OWNER_RECAPTURE")) return;
    char err[512]={0};ds4_tokens longer={0};
    const int old_anchor=((a->len+255)/256)*256;
    for(int i=0;i<a->len;i++)token_vec_push(&longer,a->v[i]);
    while(longer.len<=old_anchor)token_vec_push(&longer,a->v[a->len-1]);
    REQUIRE(!ds4_session_sync(s,&longer,err,sizeof(err)));
    REQUIRE(s->qwen_owner_prefix.pos==old_anchor && old_anchor>a->len);
    for(int i=0;i<8;i++) {
        int token=ds4_session_argmax(s);REQUIRE(!ds4_session_eval(s,token,err,sizeof(err)));
    }
    poison_draft();
    int fallback=ds4_session_cached_prefix_pos(s,a->len,a->len);
    REQUIRE(fallback==2048);
    if(getenv("OWNER_SERVER_REWIND"))ds4_session_rewind(s,fallback);
    REQUIRE(!ds4_session_sync(s,a,err,sizeof(err)));
    REQUIRE(session_qwen_owner_prefix_available(s));
    REQUIRE(s->qwen_owner_prefix.pos==((a->len-1)/256)*256);
    REQUIRE(s->qwen_owner_prefix.pos>fallback && s->qwen_owner_prefix.pos<old_anchor);
    REQUIRE(s->qwen_prefix_restore_epoch==0);
    printf("OWNER_RECAPTURE_READY old=%d fallback=%d new=%d explicit_rewind=%d\n",
        old_anchor,fallback,s->qwen_owner_prefix.pos,getenv("OWNER_SERVER_REWIND")!=NULL);
    ds4_tokens_free(&longer);
}
/* Match the supported greedy verifier against itself after an independent
 * cold prefill. Its argmax-only logit representation is not a full scalar
 * distribution. Fixed depth isolates restore correctness from timed policy. */
static void greedy_owner_check(ds4_engine *e, int ctx, ds4_tokens *a,
                                ds4_tokens *b, int common) {
    char err[512]={0};ds4_session *s=NULL;
    const int depth=getenv("OWNER_GREEDY_DEPTH")?atoi(getenv("OWNER_GREEDY_DEPTH")):1;
    REQUIRE(depth>=1 && depth<=7);
    char depth_text[8];snprintf(depth_text,sizeof(depth_text),"%d",depth);
    /* This API's fourth argument is EOS, not draft depth. Configure depth
     * through the actual runner option and check its observed per-round cap. */
    setenv("DS4_QWEN_MTP_K",depth_text,1);
    full_state before={0},after={0};
    int ids[TRACE],counts[TRACE]={0};
    size_t row=(size_t)DS4_N_VOCAB*sizeof(float);
    float *logits=malloc(TRACE*row);REQUIRE(logits);
    setenv("DS4_QWEN_OWNER_PREFIX_DISABLE","1",1);
    REQUIRE(!ds4_session_create(&s,e,ctx));
    REQUIRE(!ds4_session_sync(s,b,err,sizeof(err)));save_full(s,&before);
    for(int n=0;n<TRACE;) {
        int out[8],first=ds4_session_argmax(s);
        uint64_t probes=s->mtp_probe_total;
        int count=ds4_session_eval_speculative_argmax(s,first,TRACE-n,-1,out,8,err,sizeof(err));
        REQUIRE(s->mtp_probe_total-probes<=(uint64_t)depth);
        REQUIRE(count>0 && count<=TRACE-n && count<=depth+1);counts[n]=count;
        memcpy(ids+n,out,count*sizeof(int));
        memcpy((char*)logits+n*row,s->logits,row);n+=count;
    }
    REQUIRE(s->mtp_probe_total>0);save_full(s,&after);ds4_session_free(s);
    unsetenv("DS4_QWEN_OWNER_PREFIX_DISABLE");
    REQUIRE(!ds4_session_create(&s,e,ctx));
    prime_recapture(s,a);
    REQUIRE(!ds4_session_sync(s,a,err,sizeof(err)));
    int anchor=ds4_session_cached_prefix_pos(s,common,b->len);
    REQUIRE(anchor>2048 && session_qwen_owner_prefix_available(s));
    for(int i=0;i<8;i++) {
        int tok=ds4_session_argmax(s);REQUIRE(!ds4_session_eval(s,tok,err,sizeof(err)));
    }
    poison_draft();REQUIRE(!ds4_session_sync(s,b,err,sizeof(err)));
    same_full(s,&before,"greedy-restored-prefill");
    uint64_t drafts=s->mtp_probe_total;
    for(int n=0;n<TRACE;) {
        int out[8],first=ds4_session_argmax(s);
        uint64_t probes=s->mtp_probe_total;
        int count=ds4_session_eval_speculative_argmax(s,first,TRACE-n,-1,out,8,err,sizeof(err));
        REQUIRE(s->mtp_probe_total-probes<=(uint64_t)depth);
        REQUIRE(count==counts[n] && !memcmp(ids+n,out,count*sizeof(int)));
        REQUIRE(!memcmp(s->logits,(char*)logits+n*row,row));n+=count;
    }
    REQUIRE(s->mtp_probe_total>drafts);same_full(s,&after,"greedy-final-private-cache");
    printf("OWNER_PREFIX_GREEDY_PASS ctx=%d anchor=%d tokens=%d depth=%d eos=-1 depth_bound_checked=1 drafts=%llu cold_spec_state_tokens_exact=1\n",
        ctx,anchor,TRACE,depth,(unsigned long long)(s->mtp_probe_total-drafts));
    unsetenv("DS4_QWEN_MTP_K");
    free(before.data);free(after.data);free(logits);ds4_session_free(s);
}
typedef struct { int pos; bool stopped; } cancellation;
static bool cancelled(void *ud) { return ((cancellation *)ud)->stopped; }
static void cancel_at(void *ud,const char *event,int current,int total) {
    (void)total;cancellation *c=ud;
    if(!strcmp(event,"prefill_chunk") && current>=c->pos)c->stopped=true;
}
static void edges(ds4_session *s,ds4_tokens *a,const full_state *expected,int anchor) {
    char err[512]={0};ds4_session_invalidate(s);
    cancellation stop={.pos=anchor};
    ds4_session_set_cancel(s,cancelled,&stop);ds4_session_set_progress(s,cancel_at,&stop);
    REQUIRE(ds4_session_sync(s,a,err,sizeof(err))==DS4_SESSION_SYNC_INTERRUPTED);
    REQUIRE(stop.stopped && !s->qwen_owner_prefix.valid && !s->qwen_prefix.valid);
    ds4_session_set_cancel(s,NULL,NULL);ds4_session_set_progress(s,NULL,NULL);
    REQUIRE(!ds4_session_sync(s,a,err,sizeof(err)));same_full(s,expected,"cancel-recovery");
    ds4_session_invalidate(s);REQUIRE(!ds4_session_sync(s,a,err,sizeof(err)));
    REQUIRE(session_qwen_owner_prefix_available(s));
    s->sync_image_count=1;REQUIRE(!session_qwen_owner_prefix_available(s));s->sync_image_count=0;
    bool ssd=s->engine->ssd_streaming;s->engine->ssd_streaming=true;
    REQUIRE(!session_qwen_owner_prefix_available(s));s->engine->ssd_streaming=ssd;
    setenv("DS4_QWEN_OWNER_PREFIX_DISABLE","1",1);
    REQUIRE(ds4_session_cached_prefix_pos(s,anchor,a->len)<=2048);
    unsetenv("DS4_QWEN_OWNER_PREFIX_DISABLE");
    /* Valid prefix restoration followed by invalid suffix input must revoke
     * the borrowed checkpoint before another request can reuse it. */
    int saved=a->v[a->len-1];a->v[a->len-1]=DS4_N_VOCAB;
    REQUIRE(ds4_session_sync(s,a,err,sizeof(err))!=0);
    REQUIRE(!s->checkpoint_valid && !s->qwen_owner_prefix.valid);
    a->v[a->len-1]=saved;REQUIRE(!ds4_session_sync(s,a,err,sizeof(err)));
    same_full(s,expected,"invalid-suffix-recovery");
    size_t capacity=s->qwen_owner_prefix.cap;
    REQUIRE(!session_qwen_hot_copy(s,true,&s->qwen_owner_prefix,1));
    REQUIRE(!s->qwen_owner_prefix.valid && s->qwen_owner_prefix.cap==capacity);
    same_full(s,expected,"budget-refusal-no-mutation");
    ds4_session_invalidate(s);REQUIRE(!ds4_session_sync(s,a,err,sizeof(err)));
    REQUIRE(session_qwen_owner_prefix_available(s));
    /* Reset with the SAME owner address must still invalidate the epoch. */
    same_full(s,expected,"before-same-owner-reset");
    uint64_t epoch=g_qwen_prefix_epoch;REQUIRE(qwen_hybrid_reset_recurrent(s));
    REQUIRE(epoch!=g_qwen_prefix_epoch && !session_qwen_owner_prefix_available(s));
    REQUIRE(session_qwen_hot_copy(s,false,&s->qwen_hot,SIZE_MAX));
    same_full(s,expected,"same-owner-reset-portable-recovery");
    puts("OWNER_PREFIX_EDGES cancellation invalid-suffix budget same-owner-reset eligibility PASS");
}
int main(int argc,char **argv) {
    char err[512]={0};setvbuf(stdout,NULL,_IOLBF,0);REQUIRE(argc==2);
    int ctx=getenv("OWNER_CONTEXT")?atoi(getenv("OWNER_CONTEXT")):8192;
    int lines=getenv("OWNER_LINES")?atoi(getenv("OWNER_LINES")):250;
    float temp=getenv("OWNER_TEMP")?atof(getenv("OWNER_TEMP")):.7f;
    REQUIRE(ctx>=8192 && ctx<=16384 && lines>=150 && lines<=700 && temp>0);
    ds4_engine_options opt={.model_path=argv[1],.backend=DS4_BACKEND_METAL,
        .context_size=ctx,.warm_weights=true,.power_percent=100};
    ds4_engine *e=NULL;REQUIRE(!ds4_engine_open(&e,&opt));
    const char *note="Reference note: the archive stores versioned documents with checksummed writes and recovery from committed transactions.\n";
    char *system=calloc(1,64+(size_t)lines*strlen(note));REQUIRE(system);
    strcpy(system,"You are a careful assistant. ");for(int i=0;i<lines;i++)strcat(system,note);
    ds4_tokens a={0},b={0};
    ds4_encode_chat_prompt(e,system,"Write a Python cache with tests.",DS4_THINK_NONE,&a);
    ds4_encode_chat_prompt(e,system,"Tell a story about a robot gardener.",DS4_THINK_NONE,&b);free(system);
    REQUIRE(a.len<ctx-128 && b.len<ctx-128);
    int common=0;while(common<a.len&&common<b.len&&a.v[common]==b.v[common])common++;
    if(getenv("OWNER_PADDING_ONLY")) {
        ds4_session *padding=NULL;REQUIRE(!ds4_session_create(&padding,e,ctx));
        REQUIRE(!padding->qwen_hidden);
        REQUIRE(!ds4_session_sync(padding,&a,err,sizeof(err)));
        REQUIRE(ds4_session_mark_rewind_point(padding));
        const size_t n=DS4_N_EMBD*sizeof(float);
        const size_t offset=padding->qwen_hot.bytes-sizeof(g_mtp_prev_fused)-sizeof(g_mtp_verified_fused)-n;
        memset((char*)padding->qwen_hot.data+offset,0xa5,n);
        REQUIRE(ds4_session_mark_rewind_point(padding));
        for(size_t i=0;i<n;i++)REQUIRE(((unsigned char*)padding->qwen_hot.data)[offset+i]==0);
        printf("OWNER_PADDING_PASS absent_hidden_bytes=%zu canonical_zero_after_poison=1\n",n);
        ds4_session_free(padding);ds4_tokens_free(&a);ds4_tokens_free(&b);ds4_engine_close(e);return 0;
    }
    if(getenv("OWNER_GREEDY_ONLY")) {
        greedy_owner_check(e,ctx,&a,&b,common);
        ds4_tokens_free(&a);ds4_tokens_free(&b);ds4_engine_close(e);return 0;
    }
    ds4_session *s=NULL;full_state oracle_a={0},oracle_b={0};
    setenv("DS4_QWEN_OWNER_PREFIX_DISABLE","1",1);
    REQUIRE(!ds4_session_create(&s,e,ctx));REQUIRE(!ds4_session_sync(s,&a,err,sizeof(err)));
    save_full(s,&oracle_a);ds4_session_free(s);
    REQUIRE(!ds4_session_create(&s,e,ctx));REQUIRE(!ds4_session_sync(s,&b,err,sizeof(err)));
    save_full(s,&oracle_b);
    int ids[TRACE];uint64_t rngs[TRACE],rng=1234;
    size_t row=(size_t)DS4_N_VOCAB*sizeof(float);float *logits=malloc(TRACE*row);REQUIRE(logits);
    for(int i=0;i<TRACE;i++) {
        ids[i]=ds4_session_sample(s,temp,40,.95f,0,&rng);rngs[i]=rng;
        REQUIRE(!ds4_session_eval(s,ids[i],err,sizeof(err)));
        memcpy((char*)logits+i*row,s->logits,row);
    }
    ds4_session_free(s);unsetenv("DS4_QWEN_OWNER_PREFIX_DISABLE");
    REQUIRE(!ds4_session_create(&s,e,ctx));prime_recapture(s,&a);
    REQUIRE(!ds4_session_sync(s,&a,err,sizeof(err)));
    int anchor=ds4_session_cached_prefix_pos(s,common,b.len);
    REQUIRE(anchor>2048 && anchor<=8192 && session_qwen_owner_prefix_available(s));
    REQUIRE(s->qwen_prefix.valid && s->qwen_prefix.pos<=2048);
    REQUIRE(s->qwen_owner_prefix.bytes<=256u*1024u*1024u);
    size_t owner_bytes=s->qwen_owner_prefix.bytes;
    same_full(s,&oracle_a,"captured-cold");
    for(int i=0;i<8;i++) { int tok=ds4_session_argmax(s);REQUIRE(!ds4_session_eval(s,tok,err,sizeof(err))); }
    poison_draft();
    REQUIRE(!ds4_session_sync(s,&b,err,sizeof(err)));
    same_full(s,&oracle_b,"owner-resumed-poisoned-draft");
    REQUIRE(session_qwen_owner_prefix_available(s));
    rng=1234;int rounds=0;uint64_t drafted=s->mtp_probe_total;
    for(int i=0;i<TRACE;) {
        int first=ds4_session_sample(s,temp,40,.95f,0,&rng),out[8];
        int n;
        if(qwen_sampled_mtp_supported(s))
            n=ds4_session_eval_speculative(s,first,TRACE-i,-1,temp,40,.95f,0,&rng,out,8,err,sizeof(err));
        else { REQUIRE(!ds4_session_eval(s,first,err,sizeof(err)));out[0]=first;n=1; }
        REQUIRE(n>0 && n<=TRACE-i && !memcmp(out,ids+i,n*sizeof(int)));
        i+=n;rounds++;REQUIRE(rng==rngs[i-1]);
        REQUIRE(!memcmp(s->logits,(char*)logits+(i-1)*row,row));
    }
    printf("OWNER_PREFIX_AUTO rounds=%d drafts=%llu sampled_supported=%d\n",rounds,
        (unsigned long long)(s->mtp_probe_total-drafted),qwen_sampled_mtp_supported(s));
    if(getenv("OWNER_REQUIRE_DRAFTS"))REQUIRE(s->mtp_probe_total>drafted);
    if(getenv("OWNER_RECAPTURE_ONLY")) {
        REQUIRE(getenv("OWNER_RECAPTURE"));
        printf("OWNER_PREFIX_PASS ctx=%d prompt=%d anchor=%d owner_bytes=%zu full_state_logits_rng_exact=1 tokens=%d recapture_only=1 drafts=%llu\n",
            ctx,a.len,anchor,owner_bytes,TRACE,(unsigned long long)(s->mtp_probe_total-drafted));
        free(oracle_a.data);free(oracle_b.data);free(logits);ds4_tokens_free(&a);ds4_tokens_free(&b);
        ds4_session_free(s);ds4_engine_close(e);return 0;
    }
    /* A different session overwrites the shared pool, then is destroyed.
     * Returning to the original session must use its portable checkpoint. */
    ds4_session *other=NULL;REQUIRE(!ds4_session_create(&other,e,ctx));
    REQUIRE(!ds4_session_sync(other,&a,err,sizeof(err)));
    REQUIRE(!session_qwen_owner_prefix_available(s));ds4_session_free(other);
    int fallback=ds4_session_cached_prefix_pos(s,common,a.len);
    REQUIRE(fallback>0 && fallback<=2048);
    REQUIRE(!ds4_session_sync(s,&a,err,sizeof(err)));same_full(s,&oracle_a,"ownership-portable-fallback");
    ds4_session_invalidate(s);REQUIRE(!ds4_session_sync(s,&a,err,sizeof(err)));
    REQUIRE(session_qwen_owner_prefix_available(s));
    ds4_session_rewind(s,anchor-1);
    REQUIRE(!s->checkpoint_valid && !s->qwen_owner_prefix.valid);
    REQUIRE(!ds4_session_sync(s,&a,err,sizeof(err)));same_full(s,&oracle_a,"rewind-below-and-regrow");
    REQUIRE(session_qwen_owner_prefix_available(s));
    uint64_t epoch=g_qwen_prefix_epoch;qwen_prefix_before_write((uint32_t)anchor);
    REQUIRE(g_qwen_prefix_epoch==epoch);
    qwen_prefix_before_write((uint32_t)anchor-1);
    REQUIRE(g_qwen_prefix_epoch!=epoch && !session_qwen_owner_prefix_available(s));
    REQUIRE(ds4_session_cached_prefix_pos(s,common,b.len)<=2048);
    if(getenv("OWNER_EDGES"))edges(s,&a,&oracle_a,anchor);
    printf("OWNER_PREFIX_PASS ctx=%d prompt=%d anchor=%d portable=%d owner_bytes=%zu full_state_logits_rng_exact=1 tokens=%d\n",
        ctx,a.len,anchor,fallback,owner_bytes,TRACE);
    free(oracle_a.data);free(oracle_b.data);free(logits);ds4_tokens_free(&a);ds4_tokens_free(&b);
    ds4_session_free(s);ds4_engine_close(e);return 0;
}
