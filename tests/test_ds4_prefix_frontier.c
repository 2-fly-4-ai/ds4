/* Primitive gate: retain an EXISTING DeepSeek V4 prefill boundary and prove
 * cold/resumed equivalence before changing automatic reuse policy. No V4.1,
 * SSD, legacy MTP, or arbitrary chunk splitting. One live session at a time. */
#include "../ds4.c"

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"DS4_PREFIX_FAIL line=%d %s: %s\n",__LINE__,#x,err); exit(2); } } while(0)
#define PREFIX_SNAPSHOT_LIMIT (512ull * 1024 * 1024)
#define PREFIX_TRACE_TOKENS 32

typedef struct {
    int tokens[PREFIX_TRACE_TOKENS], counts[PREFIX_TRACE_TOKENS], routes[PREFIX_TRACE_TOKENS];
    uint64_t rng[PREFIX_TRACE_TOKENS];
    float *logits;
    int rounds;
} prefix_trace;

static void bounded_save(ds4_session *s, ds4_session_snapshot *snap) {
    char err[512]={0};
    uint64_t bytes=ds4_session_payload_bytes(s);
    CHECK(bytes && bytes<=PREFIX_SNAPSHOT_LIMIT);
    CHECK(!ds4_session_save_snapshot(s,snap,err,sizeof(err)));
    CHECK(snap->len==bytes);
}

static void compare_state(ds4_session *s,const ds4_session_snapshot *expected,const char *stage) {
    char err[512]={0}; ds4_session_snapshot actual={0};
    bounded_save(s,&actual);
    if(actual.len!=expected->len || memcmp(actual.ptr,expected->ptr,actual.len))
        fprintf(stderr,"DS4_PREFIX_DIFF stage=%s actual=%llu expected=%llu\n",stage,
            (unsigned long long)actual.len,(unsigned long long)expected->len);
    CHECK(actual.len==expected->len && !memcmp(actual.ptr,expected->ptr,actual.len));
    printf("DS4_PREFIX_EQUAL stage=%s bytes=%llu\n",stage,(unsigned long long)actual.len);
    ds4_session_snapshot_free(&actual);
}

static void run_trace(ds4_session *s,float temp,prefix_trace *trace,bool record,uint64_t seed) {
    char err[512]={0}; uint64_t rng=seed; int done=0,round=0;
    int route_counts[3]={0};
    while(done<PREFIX_TRACE_TOKENS) {
        int out[PREFIX_TRACE_TOKENS],cap=PREFIX_TRACE_TOKENS-done;
        int first=ds4_session_sample(s,temp,40,.95f,.05f,&rng);
        ds4_decode_route route=ds4_session_select_decode_route(s,first,true,true,false);
        int n;
        if(route==DS4_DECODE_ROUTE_PROMPT_LOOKUP)
            n=ds4_session_eval_prompt_lookup_sampled(s,first,cap,ds4_token_eos(s->engine),temp,40,.95f,.05f,&rng,out,cap,err,sizeof(err));
        else if(route==DS4_DECODE_ROUTE_NEURAL_SPECULATION)
            n=ds4_session_eval_speculative(s,first,cap,ds4_token_eos(s->engine),temp,40,.95f,.05f,&rng,out,cap,err,sizeof(err));
        else { CHECK(!ds4_session_eval(s,first,err,sizeof(err))); out[0]=first;n=1; }
        CHECK(n>0 && n<=cap);
        CHECK((unsigned)route<3);route_counts[route]++;
        if(trace && record) {
            trace->counts[round]=n;trace->routes[round]=route;trace->rng[round]=rng;
            memcpy(trace->tokens+done,out,n*sizeof(int));
            memcpy(trace->logits+(size_t)round*DS4_N_VOCAB,s->logits,DS4_N_VOCAB*sizeof(float));
        } else if(trace) {
            CHECK(round<trace->rounds && trace->counts[round]==n && trace->routes[round]==(int)route);
            CHECK(trace->rng[round]==rng && !memcmp(trace->tokens+done,out,n*sizeof(int)));
            CHECK(!memcmp(trace->logits+(size_t)round*DS4_N_VOCAB,s->logits,DS4_N_VOCAB*sizeof(float)));
        }
        done+=n;round++;
    }
    if(trace && record)trace->rounds=round;
    else if(trace)CHECK(trace->rounds==round);
    printf("DS4_PREFIX_ROUTES record=%d scalar=%d lookup=%d neural=%d\n",
           record,route_counts[0],route_counts[1],route_counts[2]);
}

typedef struct { ds4_session *s; ds4_session_snapshot anchor; int boundary,chunks; bool integrated,observe_only; } capture;
static void capture_boundary(void *ud,const char *event,int current,int total) {
    char err[512]={0}; capture *c=ud;
    if(strcmp(event,"prefill_chunk") || current<=0)return;
    /* Resumed prefill announces its starting position before doing work. */
    if(c->observe_only && current==c->boundary)return;
    c->chunks++;
    if(c->observe_only)return;
    if(c->boundary || current>=total)return;
    CHECK(current==(int)c->s->prefill_cap && c->s->checkpoint.len==current);
    if(c->integrated) {
        CHECK(c->s->ds4_prefix.valid && c->s->ds4_prefix.pos==current);
        CHECK(ds4_session_cached_prefix_pos(c->s,current,total)==current);
    } else CHECK(ds4_session_mark_rewind_point(c->s));
    bounded_save(c->s,&c->anchor);c->boundary=current;
}

typedef struct { int boundary; bool stop; } cancellation;
static bool cancelled(void *ud) { return ((cancellation *)ud)->stop; }
static void cancel_at_boundary(void *ud,const char *event,int current,int total) {
    (void)total;cancellation *c=ud;
    if(!strcmp(event,"prefill_chunk") && current>=c->boundary)c->stop=true;
}

static void failure_edges(ds4_session *s,ds4_tokens *prompt,
                          const ds4_session_snapshot *reference,int boundary) {
    char err[512]={0};
    ds4_session_invalidate(s);
    CHECK(!s->ds4_prefix.valid && !s->ds4_rewind.valid);
    cancellation cancel={.boundary=boundary};
    ds4_session_set_cancel(s,cancelled,&cancel);
    ds4_session_set_progress(s,cancel_at_boundary,&cancel);
    CHECK(ds4_session_sync(s,prompt,err,sizeof(err))==DS4_SESSION_SYNC_INTERRUPTED);
    CHECK(cancel.stop && !s->ds4_prefix.valid);
    ds4_session_set_cancel(s,NULL,NULL);ds4_session_set_progress(s,NULL,NULL);
    CHECK(!ds4_session_sync(s,prompt,err,sizeof(err)));
    compare_state(s,reference,"cancel-recovery");
    ds4_session_invalidate(s);
    CHECK(!ds4_session_sync(s,prompt,err,sizeof(err)));
    CHECK(s->ds4_prefix.valid);
    /* Eligibility checks only: do not claim live image/SSD coverage. */
    s->sync_image_count=1;CHECK(!session_ds4_prefix_supported(s));s->sync_image_count=0;
    s->checkpoint_image_count=1;CHECK(!session_ds4_prefix_supported(s));s->checkpoint_image_count=0;
    bool ssd=s->engine->ssd_streaming;s->engine->ssd_streaming=true;
    CHECK(!session_ds4_prefix_supported(s));s->engine->ssd_streaming=ssd;
    setenv("DS4_KV_REWIND_REUSE","0",1);
    CHECK(!ds4_session_cached_prefix_pos(s,prompt->len,prompt->len));
    unsetenv("DS4_KV_REWIND_REUSE");
    ds4_tokens empty={0};CHECK(ds4_session_sync(s,&empty,err,sizeof(err))!=0);
    CHECK(!s->ds4_prefix.valid);
    ds4_session_invalidate(s);CHECK(!ds4_session_sync(s,prompt,err,sizeof(err)));
    CHECK(ds4_session_mark_rewind_point(s));
    ds4_session_rewind(s,boundary-1);
    CHECK(!s->checkpoint_valid && !s->ds4_prefix.valid && !s->ds4_rewind.valid);
    CHECK(!ds4_session_sync(s,prompt,err,sizeof(err)));
    compare_state(s,reference,"unmarked-rewind-regrowth");
    ds4_session_snapshot truncated=*reference;truncated.len=16;
    CHECK(ds4_session_load_snapshot(s,&truncated,err,sizeof(err))!=0);
    CHECK(!s->ds4_prefix.valid && !s->ds4_rewind.valid);
    CHECK(!ds4_session_load_snapshot(s,reference,err,sizeof(err)));
    compare_state(s,reference,"partial-load-recovery");
    puts("DS4_PREFIX_EDGES cancellation empty-input eligibility stale-marks partial-load PASS");
}

int main(int argc,char **argv) {
    char err[512]={0};setvbuf(stdout,NULL,_IOLBF,0);
    CHECK((argc==2 || argc==3) && strstr(argv[1],"DeepSeek-V4-Flash") && !strstr(argv[1],"V4.1"));
    const float temp=getenv("DS4_PREFIX_TEMP")?atof(getenv("DS4_PREFIX_TEMP")):.7f;
    const bool integrated=getenv("DS4_PREFIX_INTEGRATED")!=NULL;
    const int edit=getenv("DS4_PREFIX_EDIT")?atoi(getenv("DS4_PREFIX_EDIT")):-1;
    CHECK(edit<0 || integrated);
    setenv("DS4_DS4_PREFIX_DISABLE","1",1);
    ds4_engine_options opt={.model_path=argv[1],.backend=DS4_BACKEND_METAL,
        .context_size=8192,.power_percent=100,.warm_weights=true,
        .vision_path=argc==3?argv[2]:NULL};
    if(getenv("DS4_PREFIX_DSPARK")) {
        opt.mtp_path=getenv("DS4_PREFIX_DSPARK");
        opt.dspark=true;opt.dspark_exact_sampling=true;
    }
    ds4_engine *e=NULL;CHECK(!ds4_engine_open(&e,&opt));
    CHECK(!ds4_model_is_deepseek41());
    const char *note="Reference note: the archive stores versioned documents with checksummed writes and recovery from committed transactions.\n";
    char *system=calloc(1,64+250*strlen(note));CHECK(system);
    strcpy(system,"You are a careful assistant. ");
    for(int i=0;i<250;i++)strcat(system,note);
    ds4_tokens prompt={0};ds4_encode_chat_prompt(e,system,"Write a Python cache with tests.",DS4_THINK_NONE,&prompt);free(system);
    CHECK(prompt.len<opt.context_size-128);
    ds4_session *s=NULL;CHECK(!ds4_session_create(&s,e,opt.context_size));
    CHECK(session_ds4_hot_rewind_supported(s) && s->prefill_cap<(uint32_t)prompt.len);
    CHECK(s->prefill_cap<=s->graph.raw_cap);
    ds4_session_snapshot reference={0},final={0};
    prefix_trace trace={.logits=malloc((size_t)PREFIX_TRACE_TOKENS*DS4_N_VOCAB*sizeof(float))};CHECK(trace.logits);
    CHECK(!ds4_session_sync(s,&prompt,err,sizeof(err)));bounded_save(s,&reference);
    run_trace(s,temp,&trace,true,1234);bounded_save(s,&final);ds4_session_free(s);
    if(integrated)unsetenv("DS4_DS4_PREFIX_DISABLE");
    CHECK(!ds4_session_create(&s,e,opt.context_size));
    capture c={.s=s,.integrated=integrated};ds4_session_set_progress(s,capture_boundary,&c);
    ds4_tokens priming={0};ds4_tokens_copy(&priming,&prompt);
    if(edit>=0) { CHECK(edit<priming.len);priming.v[edit]=(priming.v[edit]+1)%DS4_N_VOCAB; }
    CHECK(!ds4_session_sync(s,&priming,err,sizeof(err)));ds4_tokens_free(&priming);
    ds4_session_set_progress(s,NULL,NULL);CHECK(c.boundary>0 && c.chunks>=2);
    if(edit<0)compare_state(s,&reference,"captured-cold-prompt");
    if(integrated) {
        CHECK(ds4_session_mark_rewind_point(s));
        CHECK(s->ds4_rewind.valid && s->ds4_rewind.pos==prompt.len &&
              s->ds4_prefix.valid && s->ds4_prefix.pos==c.boundary);
    }
    run_trace(s,temp,NULL,false,9876);
    CHECK(ds4_session_can_rewind_to(s,c.boundary));
    if(integrated) {
        CHECK(ds4_session_cached_prefix_pos(s,prompt.len,prompt.len)==prompt.len);
        const bool hit=edit<0 || edit>=c.boundary;
        capture resumed={.s=s,.observe_only=true,.boundary=hit?c.boundary:0};
        ds4_session_set_progress(s,capture_boundary,&resumed);
        CHECK(!ds4_session_sync(s,&prompt,err,sizeof(err)));
        ds4_session_set_progress(s,NULL,NULL);
        CHECK(resumed.chunks==c.chunks-(hit?1:0));
        CHECK(!s->ds4_rewind.valid && s->ds4_prefix.valid);
        printf("DS4_PREFIX_REUSED skipped=%d resumed_chunks=%d edit=%d\n",hit?c.boundary:0,resumed.chunks,edit);
    } else {
        ds4_session_rewind(s,c.boundary);
        CHECK(s->checkpoint_valid);compare_state(s,&c.anchor,"restored-boundary");
        CHECK(!ds4_session_sync(s,&prompt,err,sizeof(err)));
    }
    compare_state(s,&reference,"prefilled-suffix");
    run_trace(s,temp,&trace,false,1234);compare_state(s,&final,"continuation");
    if(integrated) {
        CHECK(ds4_session_cached_prefix_pos(s,c.boundary-1,prompt.len)==0);
        setenv("DS4_DS4_PREFIX_DISABLE","1",1);
        CHECK(ds4_session_cached_prefix_pos(s,prompt.len,prompt.len)==0);
        unsetenv("DS4_DS4_PREFIX_DISABLE");
        ds4_attention_frontier refused={0};
        CHECK(!session_ds4_mark_frontier(s,&refused,1));
        CHECK(!refused.valid && !refused.state);free(refused.logits);
        compare_state(s,&final,"budget-refusal-no-mutation");
        CHECK(!ds4_session_load_snapshot(s,&reference,err,sizeof(err)));
        CHECK(!s->ds4_prefix.valid && !s->ds4_rewind.valid);
        CHECK(ds4_session_cached_prefix_pos(s,prompt.len,prompt.len)==0);
        if(getenv("DS4_PREFIX_EDGES"))failure_edges(s,&prompt,&reference,c.boundary);
    }
    printf("DS4_PREFIX_PASS prompt=%d boundary=%d raw_cap=%u temp=%.2f automatic=1 integrated=%d rounds=%d tokens=%d full_payload_logits_tokens_rng_exact=1\n",
        prompt.len,c.boundary,s->graph.raw_cap,temp,integrated,trace.rounds,PREFIX_TRACE_TOKENS);
    ds4_session_free(s);ds4_session_snapshot_free(&c.anchor);ds4_session_snapshot_free(&reference);
    ds4_session_snapshot_free(&final);free(trace.logits);ds4_tokens_free(&prompt);ds4_engine_close(e);
    return 0;
}
