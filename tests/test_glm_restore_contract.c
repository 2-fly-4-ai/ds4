/* Live regression for the GLM checkpoint-lifetime fixes. Run only under the
 * guarded low-workspace launcher. No kernels, weights, or production defaults
 * change. One live session, bounded host snapshots, full-vocabulary comparisons. */
#include "../ds4.c"
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"GLM_RESTORE_FAIL line=%d %s: %s\n",__LINE__,#x,err); exit(2); } } while(0)
/* 34 recurrent KDA blocks alone occupy 136 MiB; leave bounded room for KV. */
#define LIMIT (192ull*1024*1024)
#define ROUNDS 16
static void save(ds4_session *s,ds4_session_snapshot *snap) {
    char err[512]={0};
    CHECK(ds4_session_payload_bytes(s)<=LIMIT);
    CHECK(!ds4_session_save_snapshot(s,snap,err,sizeof(err)));
}
static void equal(ds4_session *s,ds4_session_snapshot *ref,const char *stage) {
    char err[512]={0}; ds4_session_snapshot got={0}; save(s,&got);
    CHECK(got.len==ref->len && !memcmp(got.ptr,ref->ptr,got.len));
    printf("GLM_RESTORE_EQUAL stage=%s bytes=%llu\n",stage,(unsigned long long)got.len);
    ds4_session_snapshot_free(&got);
}
int main(int argc,char **argv) {
    char err[512]={0}; setvbuf(stdout,NULL,_IOLBF,0);
    CHECK(argc==2 && strstr(argv[1],"GLM-5.3-Flash-Q2-Q4K-Attention-SharedDownQ4K.gguf"));
    CHECK(getenv("DS4_GLM53_PREFILL_CHUNK") && !strcmp(getenv("DS4_GLM53_PREFILL_CHUNK"),"512"));
    ds4_engine_options opt={.model_path=argv[1],.backend=DS4_BACKEND_METAL,
        .context_size=4096,.warm_weights=true,.power_percent=100,
        .glm_mtp=true,.dspark_exact_sampling=true};
    ds4_engine *e=NULL; CHECK(!ds4_engine_open(&e,&opt));
    CHECK(ds4_model_is_glm53());
    ds4_tokens prompt={0};
    const char *task="Write a Python function that copies a file atomically and explain why it is safe.";
    const char *note="Reference note: the archive stores versioned documents with checksummed writes and recovery from committed transactions.\n";
    char *long_task=NULL;
    if(getenv("GLM_RESTORE_LONG")) {
        long_task=calloc(1,50*strlen(note)+strlen(task)+1);CHECK(long_task);
        for(int i=0;i<50;i++)strcat(long_task,note);
        strcat(long_task,task);task=long_task;
    }
    ds4_encode_chat_prompt(e,NULL,task,DS4_THINK_NONE,&prompt);free(long_task);
    CHECK(prompt.len<2048);
    if(getenv("GLM_RESTORE_LONG"))CHECK(prompt.len>512);
    printf("GLM_RESTORE_PROMPT tokens=%d chunk=512\n",prompt.len);
    ds4_session *s=NULL; CHECK(!ds4_session_create(&s,e,4096));
    CHECK(!ds4_session_sync(s,&prompt,err,sizeof(err)));
    ds4_session_snapshot initial={0},final={0}; save(s,&initial);
    const size_t rowbytes=(size_t)DS4_N_VOCAB*sizeof(float);
    float *logits=malloc(ROUNDS*rowbytes); CHECK(logits);
    int ids[ROUNDS][2],counts[ROUNDS]; uint64_t states[ROUNDS];
    for(int t=0;t<2;t++) {
        const float temp=t?.7f:0;
        CHECK(!ds4_session_load_snapshot(s,&initial,err,sizeof(err)));
        CHECK(!s->glm_rewind_valid);
        CHECK(ds4_session_mark_rewind_point(s));
        CHECK(ds4_session_can_rewind_to(s,prompt.len));
        uint64_t rng=1234; int accepted=0,singles=0;
        for(int i=0;i<ROUNDS;i++) {
            int first=ds4_session_sample(s,temp,40,.95f,.05f,&rng);
            counts[i]=ds4_session_eval_speculative(s,first,2,-1,temp,40,.95f,.05f,&rng,ids[i],2,err,sizeof(err));
            CHECK(counts[i]>0 && counts[i]<=2);
            singles+=counts[i]==1; accepted+=counts[i]==2;
            states[i]=rng;memcpy((char *)logits+i*rowbytes,s->logits,rowbytes);
        }
        save(s,&final);
        ds4_session_rewind(s,prompt.len);
        CHECK(s->checkpoint_valid); equal(s,&initial,"hot-rewind");
        /* Repeat from portable payload as well as the hot mark. */
        CHECK(!ds4_session_load_snapshot(s,&initial,err,sizeof(err)));
        equal(s,&initial,"payload-roundtrip");rng=1234;
        for(int i=0;i<ROUNDS;i++) {
            int out[2],first=ds4_session_sample(s,temp,40,.95f,.05f,&rng);
            int n=ds4_session_eval_speculative(s,first,2,-1,temp,40,.95f,.05f,&rng,out,2,err,sizeof(err));
            CHECK(n==counts[i] && !memcmp(out,ids[i],n*sizeof(int)));
            CHECK(rng==states[i] && !memcmp(s->logits,(char *)logits+i*rowbytes,rowbytes));
        }
        equal(s,&final,"mtp-continuation");
        printf("GLM_RESTORE_TRACE temp=%.1f rounds=%d singles=%d double=%d full_logits_rng_tokens_exact=1\n",temp,ROUNDS,singles,accepted);
    }
    CHECK(!ds4_session_load_snapshot(s,&initial,err,sizeof(err)));
    CHECK(ds4_session_mark_rewind_point(s));
    ds4_session_rewind(s,prompt.len-1);
    CHECK(!s->glm_rewind_valid);
    CHECK(!ds4_session_sync(s,&prompt,err,sizeof(err)));
    CHECK(!ds4_session_can_rewind_to(s,prompt.len));
    equal(s,&initial,"cross-mark-rebuild");
    CHECK(ds4_session_mark_rewind_point(s));
    ds4_session_snapshot truncated=initial;
    truncated.len=(uint64_t)DS4_SESSION_PAYLOAD_U32_FIELDS*4+(uint64_t)prompt.len*4+16;
    CHECK(ds4_session_load_snapshot(s,&truncated,err,sizeof(err))!=0);
    CHECK(!s->checkpoint_valid && !s->glm_rewind_valid);
    CHECK(!ds4_session_load_snapshot(s,&initial,err,sizeof(err)));
    equal(s,&initial,"truncated-load-recovery");
    ds4_session_invalidate(s);CHECK(!s->glm_rewind_valid);
    CHECK(!ds4_session_sync(s,&prompt,err,sizeof(err)));
    equal(s,&initial,"invalidate-rebuild");
    puts("GLM_RESTORE_PASS hot portable stale-mark partial-load cold-rebuild");
    free(logits);ds4_session_snapshot_free(&initial);ds4_session_snapshot_free(&final);
    ds4_session_free(s);ds4_tokens_free(&prompt);ds4_engine_close(e);
    return 0;
}
