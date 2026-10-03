/* Isolated whole-model cap experiment. No production defaults are changed.
 * Allocate at 64 rows, then change only the logical cap between fresh sessions.
 * Every candidate must match the 16-row baseline's state and distributions. */
#include "../ds4.c"
static void require(int ok,const char *why) {
    if(!ok){fprintf(stderr,"PREFILL_FAIL %s\n",why);exit(2);}
}
static ds4_session *prefill(ds4_engine *e,ds4_tokens *p,int cap,double *seconds) {
    char err[512]={0};ds4_session *s=NULL;
    require(!ds4_session_create(&s,e,4096),"session");
    g_qwen_pool.batch_cap=(uint32_t)cap;
    double t=now_sec();require(!ds4_session_sync(s,p,err,sizeof(err)),err);
    *seconds=now_sec()-t;
    return s;
}
int main(int argc,char **argv) {
    require(argc==2,"usage: test_darkstar_prefill_caps MODEL");
    setvbuf(stdout,NULL,_IOLBF,0);
    setenv("DS4_QWEN_PREFILL_BATCH_CAP","64",1);
    ds4_engine_options opt={.model_path=argv[1],.backend=DS4_BACKEND_METAL,
        .context_size=4096,.power_percent=100,.warm_weights=true};
    ds4_engine *e=NULL;require(!ds4_engine_open(&e,&opt),"engine");
    require(qwen_metal_ensure_pool(),"pool");
    const char *texts[]={
        "Write a Python function merging sorted arrays. Include tests and explain complexity.",
        "Write a vivid story about a sailor returning home after twenty years.",
        "Return JSON with three products, each having name, price, and a features array."};
    const int lengths[]={65,129,257};int eligible[4]={1,1,1,1};
    const int caps[]={16,16,32,64};
    size_t rowbytes=(size_t)DS4_N_VOCAB*sizeof(float);
    float *expected=malloc(17*rowbytes);require(expected!=NULL,"logits allocation");
    for(int c=0;c<3;c++) {
        ds4_tokens p={0};
        encode_chat_prompt(&e->vocab,NULL,texts[c],DS4_THINK_NONE,&p);
        int original=p.len;p.v=realloc(p.v,2048*sizeof(int));require(p.v!=NULL,"prompt allocation");
        for(int i=original;i<2048;i++)p.v[i]=p.v[i%original];p.cap=2048;p.len=lengths[c];
        int tokens[16];uint64_t states[16];void *state=NULL;size_t statebytes=0;
        for(int arm=0;arm<4;arm++) {
            setenv("DS4_QWEN_BF16_ROWS",arm?"1":"0",1);
            int cap=caps[arm];double sec=0;ds4_session *s=prefill(e,&p,cap,&sec);
            require(ds4_session_mark_rewind_point(s),"snapshot");
            int exact=1,state_exact=1,token_exact=1;float maxerr=0;
            if(!arm){statebytes=s->qwen_hot.cap;state=malloc(statebytes);require(state!=NULL,"state allocation");memcpy(state,s->qwen_hot.data,statebytes);}
            else state_exact=s->qwen_hot.cap==statebytes&&!memcmp(state,s->qwen_hot.data,statebytes);
            uint64_t rng=42;char err[512]={0};
            for(int j=0;j<=16;j++) {
                if(!arm)memcpy((char*)expected+j*rowbytes,s->logits,rowbytes);
                else {
                    float *ref=expected+(size_t)j*DS4_N_VOCAB;
                    if(memcmp(ref,s->logits,rowbytes))exact=0;
                    for(uint32_t v=0;v<DS4_N_VOCAB;v++) {
                        require(isfinite(s->logits[v]),"non-finite logits");
                        float d=fabsf(ref[v]-s->logits[v]);if(d>maxerr)maxerr=d;
                    }
                }
                if(j==16)break;
                int token=c==0?ds4_session_argmax(s):ds4_session_sample(s,.7f,40,.95f,0,&rng);
                if(!arm){tokens[j]=token;states[j]=rng;}
                else if(token!=tokens[j]||rng!=states[j])token_exact=0;
                /* Teacher forcing keeps later comparisons on the same history. */
                require(!ds4_session_eval(s,tokens[j],err,sizeof(err)),err);
            }
            eligible[arm]&=exact&&state_exact&&token_exact;
            printf("CAP_CHECK case=%d prompt=%d arm=%d cap=%d seconds=%.6f tps=%.3f logits_exact=%d state_exact=%d tokens_rng_exact=%d max_error=%g\n",c,p.len,arm,cap,sec,p.len/sec,exact,state_exact,token_exact,maxerr);
            ds4_session_free(s);
        }
        free(state);
        if(c==2) {
            p.len=2048;
            int passes=getenv("PREFILL_PASSES")?atoi(getenv("PREFILL_PASSES")):4;
            for(int pass=0;pass<passes;pass++)for(int k=0;k<4;k++) {
                int arm=pass%2?3-k:k;if(!eligible[arm])continue;
                setenv("DS4_QWEN_BF16_ROWS",arm?"1":"0",1);
                double sec=0;ds4_session *s=prefill(e,&p,caps[arm],&sec);
                if(pass==0&&!arm)memcpy(expected,s->logits,rowbytes);
                require(!memcmp(expected,s->logits,rowbytes),"2K exact prefill logits");
                printf("CAP_TIMING pass=%d arm=%d cap=%d seconds=%.6f tps=%.3f logits_exact=1\n",pass,arm,caps[arm],sec,p.len/sec);
                ds4_session_free(s);
            }
        }
        ds4_tokens_free(&p);
    }
    printf("CAP_RESULT baseline=%d eligible16=%d eligible32=%d eligible64=%d\n",eligible[0],eligible[1],eligible[2],eligible[3]);
    g_qwen_pool.batch_cap=64;free(expected);ds4_engine_close(e);return 0;
}
