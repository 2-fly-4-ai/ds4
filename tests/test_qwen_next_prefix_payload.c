/* Primitive and integrated gates for the automatic Qwen Next prefix frontier.
 * Prove payload restoration and public-sync reuse at an aligned native
 * prefill boundary after target and private-MTP state were dirtied.
 * One live session at a time; bounded host snapshots; no V4.1 path. */
#include "../ds4.c"

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr,"NEXT_PREFIX_FAIL line=%d %s: %s\n",__LINE__,#x,err); exit(2); } } while (0)
#define SNAP_LIMIT (512ull*1024*1024)
#define CONTINUATION_TOKENS 32

typedef struct {
    int tokens[CONTINUATION_TOKENS], counts[CONTINUATION_TOKENS];
    uint64_t rng[CONTINUATION_TOKENS];
    float *logits;
    int rounds;
} continuation_trace;

static int trace_continuation(ds4_session *s, float temp, bool automatic,
                              continuation_trace *trace, bool record) {
    char err[512] = {0};
    const size_t rowbytes = DS4_N_VOCAB * sizeof(float);
    uint64_t rng = 1234;
    int done = 0, round = 0;
    while (done < CONTINUATION_TOKENS) {
        int tokens[CONTINUATION_TOKENS];
        int first = ds4_session_sample(s, temp, 40, .95f, .05f, &rng);
        int n = 1;
        if (automatic) {
            n = ds4_session_eval_speculative(s, first, CONTINUATION_TOKENS-done,
                ds4_token_eos(s->engine), temp, 40, .95f, .05f, &rng, tokens,
                CONTINUATION_TOKENS-done, err, sizeof(err));
        } else {
            tokens[0] = first;
            REQUIRE(!ds4_session_eval(s, first, err, sizeof(err)));
        }
        REQUIRE(n > 0 && n <= CONTINUATION_TOKENS-done);
        if (record) {
            trace->counts[round] = n; trace->rng[round] = rng;
            memcpy(trace->tokens+done, tokens, (size_t)n*sizeof(int));
            memcpy((char *)trace->logits+round*rowbytes, s->logits, rowbytes);
        } else {
            REQUIRE(round < trace->rounds && trace->counts[round] == n);
            REQUIRE(trace->rng[round] == rng);
            REQUIRE(!memcmp(trace->tokens+done, tokens, (size_t)n*sizeof(int)));
            REQUIRE(!memcmp((char *)trace->logits+round*rowbytes, s->logits, rowbytes));
        }
        done += n; round++;
    }
    if (record) trace->rounds = round;
    else REQUIRE(round == trace->rounds);
    return round;
}

static void save_bounded(ds4_session *s, ds4_session_snapshot *snap) {
    char err[512]={0};
    uint64_t bytes=ds4_session_payload_bytes(s);
    REQUIRE(bytes>0 && bytes<=SNAP_LIMIT);
    REQUIRE(!ds4_session_save_snapshot(s,snap,err,sizeof(err)));
    REQUIRE(snap->len==bytes);
}

static void compare_snapshot(ds4_session *s,const ds4_session_snapshot *expected,const char *stage) {
    char err[512]={0}; ds4_session_snapshot actual={0};
    save_bounded(s,&actual);
    REQUIRE(actual.len==expected->len);
    if (memcmp(actual.ptr,expected->ptr,actual.len)) {
        uint64_t first=actual.len,last=0,count=0;
        for(uint64_t i=0;i<actual.len;i++)if(actual.ptr[i]!=expected->ptr[i]) {
            if(first==actual.len)first=i; last=i; count++;
        }
        fprintf(stderr,"NEXT_PREFIX_PAYLOAD_DIFF stage=%s first=%llu last=%llu bytes=%llu pos=%u mtp_pos=%u\n",
            stage,(unsigned long long)first,(unsigned long long)last,(unsigned long long)count,
            s->qwen4_graph.pos,s->qwen4_graph.mtp_pos);
        uint64_t offset=(uint64_t)DS4_SESSION_PAYLOAD_U32_FIELDS*4+
                        (uint64_t)s->checkpoint.len*4+(uint64_t)DS4_N_VOCAB*4+4;
#define REGION(name_,region_bytes_) do { \
        uint64_t span_bytes_=(region_bytes_); \
        if(first>=offset && first<offset+span_bytes_) \
            fprintf(stderr,"NEXT_PREFIX_PAYLOAD_REGION layer=%u tensor=%s byte=%llu length=%llu\n", \
                il,(name_),(unsigned long long)(first-offset),(unsigned long long)span_bytes_); \
        offset+=span_bytes_; \
    } while(0)
        for(uint32_t il=0;il<DS4_N_LAYER;il++) {
            if(ds4_qwen4_layer_is_linear(il)) {
                REGION("linear-state",qwen4_payload_lin_state_bytes());
                REGION("linear-history",qwen4_payload_lin_hist_bytes());
            } else {
                uint32_t rows=ds4_qwen4_layer_is_nextn(il)?s->qwen4_graph.mtp_pos:s->checkpoint.len;
                REGION("key",qwen4_payload_kv_bytes(rows));
                REGION("value",qwen4_payload_kv_bytes(rows));
                REGION("index-key",qwen4_payload_ik_bytes(rows));
                REGION("block-key",qwen4_payload_block_key_bytes(rows));
            }
        }
#undef REGION
    }
    REQUIRE(!memcmp(actual.ptr,expected->ptr,actual.len));
    printf("NEXT_PREFIX_PAYLOAD_EQUAL stage=%s bytes=%llu\n",stage,(unsigned long long)actual.len);
    ds4_session_snapshot_free(&actual);
}

typedef struct { int chunks, first; } prefill_trace;
static void note_prefill(void *ud,const char *event,int current,int total) {
    (void)total;
    prefill_trace *trace=ud;
    if (!strcmp(event,"prefill_chunk")) {
        if (!trace->chunks) trace->first=current;
        trace->chunks++;
    }
}

typedef struct { int at; bool stop; } cancel_trace;
static bool stop_requested(void *ud) { return ((cancel_trace *)ud)->stop; }
static void stop_at_boundary(void *ud,const char *event,int current,int total) {
    (void)total;
    cancel_trace *c=ud;
    if(!strcmp(event,"prefill_chunk") && current>=c->at)c->stop=true;
}

static void failure_edges(ds4_session *s,ds4_tokens *prompt,
                          const ds4_session_snapshot *reference,int boundary) {
    char err[512]={0};
    REQUIRE(ds4_session_cached_prefix_pos(s,prompt->len,prompt->len)==boundary);
    REQUIRE(!ds4_session_cached_prefix_pos(s,boundary-1,prompt->len));
    setenv("DS4_QWEN4_PREFIX_DISABLE","1",1);
    REQUIRE(!ds4_session_can_rewind_to(s,boundary));
    unsetenv("DS4_QWEN4_PREFIX_DISABLE");
    setenv("DS4_KV_REWIND_REUSE","0",1);
    REQUIRE(!ds4_session_cached_prefix_pos(s,prompt->len,prompt->len));
    unsetenv("DS4_KV_REWIND_REUSE");
    /* Metadata exclusion, not a claim of live multimodal inference. */
    s->checkpoint_image_count=1;
    REQUIRE(!ds4_session_can_rewind_to(s,boundary));
    s->checkpoint_image_count=0;s->sync_image_count=1;
    REQUIRE(!ds4_session_can_rewind_to(s,boundary));
    s->sync_image_count=0;
    bool streaming=s->engine->ssd_streaming;s->engine->ssd_streaming=true;
    REQUIRE(!ds4_session_can_rewind_to(s,boundary));
    s->engine->ssd_streaming=streaming;
    ds4_session_snapshot truncated=*reference;
    truncated.len=(uint64_t)DS4_SESSION_PAYLOAD_U32_FIELDS*4+(uint64_t)prompt->len*4+16;
    REQUIRE(ds4_session_load_snapshot(s,&truncated,err,sizeof(err))!=0);
    REQUIRE(!s->checkpoint_valid && !s->qwen4_prefix_pos && !s->qwen4_rewind_valid);
    REQUIRE(!ds4_session_load_snapshot(s,reference,err,sizeof(err)));
    REQUIRE(!s->qwen4_prefix_pos);
    compare_snapshot(s,reference,"external-load-recovery");
    uint64_t capacity=s->qwen4_prefix.cap;
    REQUIRE(!session_qwen4_capture_prefix(s,64));
    REQUIRE(s->qwen4_prefix.cap==capacity && !s->qwen4_prefix_pos);
    compare_snapshot(s,reference,"snapshot-budget-refusal");
    ds4_session_invalidate(s);
    REQUIRE(!ds4_session_can_rewind_to(s,boundary));
    cancel_trace cancel={.at=boundary};
    ds4_session_set_cancel(s,stop_requested,&cancel);
    ds4_session_set_progress(s,stop_at_boundary,&cancel);
    REQUIRE(ds4_session_sync(s,prompt,err,sizeof(err))==DS4_SESSION_SYNC_INTERRUPTED);
    REQUIRE(cancel.stop && !s->qwen4_prefix_pos);
    compare_snapshot(s,&s->qwen4_prefix,"cancelled-live-boundary");
    ds4_session_set_cancel(s,NULL,NULL);ds4_session_set_progress(s,NULL,NULL);
    int last=prompt->v[prompt->len-1];prompt->v[prompt->len-1]=DS4_N_VOCAB;
    REQUIRE(ds4_session_sync(s,prompt,err,sizeof(err))!=0);
    REQUIRE(!s->qwen4_prefix_pos);
    prompt->v[prompt->len-1]=last;
    REQUIRE(!ds4_session_sync(s,prompt,err,sizeof(err)));
    compare_snapshot(s,reference,"cancel-and-bad-token-recovery");
    ds4_session_invalidate(s);
    REQUIRE(!ds4_session_sync(s,prompt,err,sizeof(err)));
    REQUIRE(s->qwen4_prefix_pos==boundary);
    ds4_session_rewind(s,boundary-1);
    REQUIRE(!s->qwen4_prefix_pos);
    REQUIRE(!ds4_session_sync(s,prompt,err,sizeof(err)));
    compare_snapshot(s,reference,"unmarked-rewind-recovery");
    puts("NEXT_PREFIX_EDGES exclusions truncated-payload recovery budget cancellation bad-token unmarked-rewind PASS");
}

/* Before adding another production cache tier, check whether a full-prompt
 * restore can preserve cold equivalence for both repeats and conversation
 * extensions. This is a primitive probe, not an implemented API feature. */
static void full_hot_probe(ds4_engine *e, float temp) {
    char err[512]={0};ds4_tokens a={0},b={0},answer={0};
    const char *note="Reference note: the archive stores versioned documents with checksummed writes and recovery from committed transactions.\n";
    char *system=calloc(1,64+100*strlen(note));REQUIRE(system);
    strcpy(system,"You are a careful assistant. ");
    for(int i=0;i<100;i++)strcat(system,note);
    ds4_encode_chat_prompt(e,system,"Write a Python cache with tests.",DS4_THINK_NONE,&a);
    free(system);ds4_tokens_copy(&b,&a);
    ds4_tokenize_text(e,"Use an atomic rename after writing and checksumming the temporary file.",&answer);
    for(int i=0;i<answer.len;i++)token_vec_push(&b,answer.v[i]);
    token_vec_push(&b,ds4_token_eos(e));
    ds4_chat_append_message(e,&b,"user","Now add a test for recovery after an interrupted write.");
    ds4_chat_append_assistant_prefix(e,&b,DS4_THINK_NONE);
    REQUIRE(a.len>512 && b.len<8192 && b.len>a.len);
    ds4_session_snapshot cold_a={0},end_a={0},cold_b={0},end_b={0};
    continuation_trace ta={0},tb={0};
    ta.logits=malloc(CONTINUATION_TOKENS*(size_t)DS4_N_VOCAB*sizeof(float));
    tb.logits=malloc(CONTINUATION_TOKENS*(size_t)DS4_N_VOCAB*sizeof(float));
    REQUIRE(ta.logits && tb.logits);
    ds4_session *s=NULL;
    REQUIRE(!ds4_session_create(&s,e,16384));
    REQUIRE(!ds4_session_sync(s,&a,err,sizeof(err)));save_bounded(s,&cold_a);
    trace_continuation(s,temp,true,&ta,true);save_bounded(s,&end_a);ds4_session_free(s);
    REQUIRE(!ds4_session_create(&s,e,16384));
    REQUIRE(!ds4_session_sync(s,&b,err,sizeof(err)));save_bounded(s,&cold_b);
    trace_continuation(s,temp,true,&tb,true);save_bounded(s,&end_b);ds4_session_free(s);
    REQUIRE(!ds4_session_create(&s,e,16384));
    REQUIRE(!ds4_session_sync(s,&a,err,sizeof(err)));
    trace_continuation(s,temp,true,&ta,false);
    REQUIRE(!ds4_session_load_snapshot(s,&cold_a,err,sizeof(err)));
    REQUIRE(!ds4_session_sync(s,&a,err,sizeof(err)));
    compare_snapshot(s,&cold_a,"full-hot-exact-repeat");
    trace_continuation(s,temp,true,&ta,false);compare_snapshot(s,&end_a,"full-hot-repeat-continuation");
    printf("NEXT_FULL_HOT_REPEAT_PASS prompt=%d temp=%.2f full_state_tokens_rng_exact=1\n",a.len,temp);
    REQUIRE(!ds4_session_load_snapshot(s,&cold_a,err,sizeof(err)));
    REQUIRE(!ds4_session_sync(s,&b,err,sizeof(err)));
    compare_snapshot(s,&cold_b,"full-hot-conversation-extension");
    trace_continuation(s,temp,true,&tb,false);compare_snapshot(s,&end_b,"full-hot-extension-continuation");
    printf("NEXT_FULL_HOT_EXTENSION_PASS prompt=%d extended=%d temp=%.2f full_state_tokens_rng_exact=1\n",a.len,b.len,temp);
    ds4_session_free(s);free(ta.logits);free(tb.logits);
    ds4_session_snapshot_free(&cold_a);ds4_session_snapshot_free(&cold_b);
    ds4_session_snapshot_free(&end_a);ds4_session_snapshot_free(&end_b);
    ds4_tokens_free(&a);ds4_tokens_free(&b);ds4_tokens_free(&answer);
}

int main(int argc,char **argv) {
    char err[512]={0}; setvbuf(stdout,NULL,_IOLBF,0);
    REQUIRE(argc==3);
    REQUIRE(strstr(argv[1],"Qwen3.8-Flash-Next")!=NULL);
    const float temp=getenv("NEXT_PREFIX_TEMP")?atof(getenv("NEXT_PREFIX_TEMP")):.7f;
    const bool automatic=getenv("NEXT_PREFIX_AUTO")!=NULL;
    const bool integrated=getenv("NEXT_PREFIX_INTEGRATED")!=NULL;
    const bool prime_short=getenv("NEXT_PREFIX_PRIME_SHORT")!=NULL;
    const int prime_edit=getenv("NEXT_PREFIX_PRIME_EDIT")?atoi(getenv("NEXT_PREFIX_PRIME_EDIT")):-1;
    REQUIRE(!prime_short || integrated);
    if(integrated)setenv("DS4_QWEN4_PREFIX_DISABLE","1",1);
    REQUIRE(temp>=0 && temp<=1);
    ds4_engine_options opt={.model_path=argv[1],.ple_path=argv[2],
        .backend=DS4_BACKEND_METAL,.context_size=16384,.warm_weights=true,
        .power_percent=100,.glm_mtp=true,.dspark_exact_sampling=true};
    ds4_engine *e=NULL; REQUIRE(!ds4_engine_open(&e,&opt));
    REQUIRE(ds4_model_is_qwen4() && !ds4_model_is_deepseek41());
    if(getenv("NEXT_FULL_HOT_PROBE")) {
        full_hot_probe(e,temp);ds4_engine_close(e);return 0;
    }
    /* Same reference-note/coding workload used by the campaign prefix grid. */
    const char *note="Reference note: the archive stores versioned documents with checksummed writes and recovery from committed transactions.\n";
    char *system=calloc(1,64+450*strlen(note)); REQUIRE(system);
    strcpy(system,"You are a careful assistant. ");
    for(int i=0;i<450;i++)strcat(system,note);
    ds4_tokens prompt={0};
    ds4_encode_chat_prompt(e,system,"Write a Python cache with tests.",DS4_THINK_NONE,&prompt);
    free(system); REQUIRE(prompt.len<opt.context_size-128);

    ds4_session *s=NULL; REQUIRE(!ds4_session_create(&s,e,opt.context_size));
    const uint32_t boundary=s->qwen4_graph.cap_tokens;
    REQUIRE(boundary>=512 && boundary<(uint32_t)prompt.len);
    double begin=now_sec(); REQUIRE(!ds4_session_sync(s,&prompt,err,sizeof(err)));
    const double cold_sec=now_sec()-begin;
    ds4_session_snapshot reference={0},final={0},prefix={0};
    save_bounded(s,&reference);
    const size_t rowbytes=DS4_N_VOCAB*sizeof(float);
    continuation_trace trace={0};
    trace.logits=malloc(CONTINUATION_TOKENS*rowbytes); REQUIRE(trace.logits);
    trace_continuation(s,temp,automatic,&trace,true);
    const uint64_t reference_verify_cycles=s->qwen4_spec_cycles;
    save_bounded(s,&final);
    ds4_session_free(s); s=NULL;

    if(integrated)unsetenv("DS4_QWEN4_PREFIX_DISABLE");
    REQUIRE(!ds4_session_create(&s,e,opt.context_size));
    ds4_tokens anchor={.v=prompt.v,.len=(int)boundary,.cap=(int)boundary};
    ds4_tokens priming={0}; ds4_tokens_copy(&priming,&prompt);
    if(prime_edit>=0) {
        REQUIRE(prime_edit<priming.len);
        priming.v[prime_edit]=(priming.v[prime_edit]+1)%DS4_N_VOCAB;
    }
    REQUIRE(!ds4_session_sync(s,integrated&&!prime_short?&priming:&anchor,err,sizeof(err)));
    ds4_tokens_free(&priming);
    uint64_t prefix_bytes=0;
    if(integrated&&!prime_short) {
        REQUIRE(s->qwen4_prefix_pos==(int)boundary);
        REQUIRE(s->qwen4_prefix.len>0 && s->qwen4_prefix.len<=SNAP_LIMIT);
        prefix_bytes=s->qwen4_prefix.len;
        if(prime_edit<0)compare_snapshot(s,&reference,"captured-cold-prompt");
    } else if(!integrated) {
        save_bounded(s,&prefix);
        prefix_bytes=prefix.len;
    }
    /* Accepted/rejected native proposals leave private state behind. */
    uint64_t rng=9876; int committed=0;
    while(committed<32) {
        int accepted[32];
        int first=ds4_session_sample(s,temp,40,.95f,.05f,&rng);
        int n=ds4_session_eval_speculative(s,first,32-committed,
            ds4_token_eos(e),temp,40,.95f,.05f,&rng,accepted,32-committed,err,sizeof(err));
        REQUIRE(n>0 && n<=32-committed); committed+=n;
    }
    const uint32_t dirty_mtp_pos=s->qwen4_graph.mtp_pos;
    REQUIRE(dirty_mtp_pos>boundary);
    double restore_sec=0;
    int reused_prefix=(int)boundary;
    if(integrated) {
        int common=ds4_session_common_prefix(s,&prompt);
        reused_prefix=prime_short || (prime_edit>=0 && prime_edit<(int)boundary)?0:(int)boundary;
        REQUIRE(ds4_session_cached_prefix_pos(s,common,prompt.len)==reused_prefix);
        if(reused_prefix)REQUIRE(ds4_session_can_rewind_to(s,(int)boundary));
    } else {
        begin=now_sec(); REQUIRE(!ds4_session_load_snapshot(s,&prefix,err,sizeof(err)));
        restore_sec=now_sec()-begin;
        compare_snapshot(s,&prefix,"restored-anchor");
    }
    prefill_trace prefill={0};
    ds4_session_set_progress(s,note_prefill,&prefill);
    begin=now_sec(); REQUIRE(!ds4_session_sync(s,&prompt,err,sizeof(err)));
    const double suffix_sec=now_sec()-begin;
    ds4_session_set_progress(s,NULL,NULL);
    const int expected_chunks=(prompt.len-reused_prefix+(int)boundary-1)/(int)boundary;
    const int expected_first=prompt.len-reused_prefix>(int)boundary?reused_prefix+(int)boundary:prompt.len;
    REQUIRE(prefill.chunks==expected_chunks && prefill.first==expected_first);
    compare_snapshot(s,&reference,"prefilled-suffix");
    const uint64_t before_verify_cycles=s->qwen4_spec_cycles;
    trace_continuation(s,temp,automatic,&trace,false);
    const uint64_t resumed_verify_cycles=s->qwen4_spec_cycles-before_verify_cycles;
    printf("NEXT_PREFIX_TRACE_EQUAL automatic=%d rounds=%d tokens=%d reference_verify_cycles=%llu resumed_verify_cycles=%llu\n",
        automatic,trace.rounds,CONTINUATION_TOKENS,(unsigned long long)reference_verify_cycles,
        (unsigned long long)resumed_verify_cycles);
    compare_snapshot(s,&final,"continuation");
    if(getenv("NEXT_PREFIX_EDGES")) {
        REQUIRE(integrated && reused_prefix>0);
        failure_edges(s,&prompt,&reference,(int)boundary);
    }
    printf("NEXT_PREFIX_PASS prompt=%d boundary=%u snapshot_bytes=%llu temp=%.2f "
           "dirty_mtp_pos=%u cold_seconds=%.6f restore_seconds=%.6f suffix_seconds=%.6f "
           "full_payload_logits_tokens_rng_exact=1 continuation_rows=%d committed_tokens=%d "
           "automatic=%d integrated=%d reused_prefix=%d prime_edit=%d prime_short=%d resumed_prefill_chunks=%d reference_verify_cycles=%llu resumed_verify_cycles=%llu\n",
           prompt.len,boundary,(unsigned long long)prefix_bytes,temp,dirty_mtp_pos,
           cold_sec,restore_sec,suffix_sec,trace.rounds,CONTINUATION_TOKENS,automatic,
           integrated,reused_prefix,prime_edit,prime_short,prefill.chunks,
           (unsigned long long)reference_verify_cycles,(unsigned long long)resumed_verify_cycles);
    free(trace.logits); ds4_session_snapshot_free(&prefix);
    ds4_session_snapshot_free(&reference); ds4_session_snapshot_free(&final);
    ds4_session_free(s); ds4_tokens_free(&prompt); ds4_engine_close(e);
    return 0;
}
