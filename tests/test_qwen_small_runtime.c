/* Whole-model Metal correctness; bounded prompts, no CPU fallback. */
#ifndef QWEN_TEST_SOURCE
#define QWEN_TEST_SOURCE "../ds4.c"
#endif
#include QWEN_TEST_SOURCE
static void check(int ok,const char *why){if(!ok){fprintf(stderr,"SMALL_RUNTIME_FAIL %s\n",why);exit(2);}}
typedef struct { int seen, stop_at; } test_spec_boundary;
static bool spec_stop_after(void *ud,int token) {
 (void)token;
 test_spec_boundary *b=ud;
 return ++b->seen==b->stop_at;
}
static void layer_diag(ds4_session *s,const ds4_tokens *prompt) {
 char err[512]={0};
 const int first=ds4_session_argmax(s);
 int rows=getenv("QWEN_LAYER_DIAG_ROWS")?atoi(getenv("QWEN_LAYER_DIAG_ROWS")):2;
 check(rows>=2&&rows<=8,"layer diagnostic rows");
 const ds4_layer_weights *l=&s->engine->weights.layer[0];
 printf("LAYER_DIAG types output=%u gate=%u up=%u down=%u gdn_qkv=%u full_q=%u\n",
        s->engine->weights.output->type,l->ffn_gate->type,l->ffn_up->type,
        l->ffn_down->type,l->attn_qkv?l->attn_qkv->type:0,
        l->attn_q_b?l->attn_q_b->type:0);
 check(ds4_session_mark_rewind_point(s),"layer diagnostic mark");
 float *one=calloc(8u*DS4_N_EMBD,sizeof(float));
 float *many=calloc((size_t)rows*8u*DS4_N_EMBD,sizeof(float));
 float *scalar_logits=malloc((size_t)DS4_N_VOCAB*sizeof(float));
 float *batched_logits=malloc((size_t)rows*DS4_N_VOCAB*sizeof(float));
 check(one&&many&&scalar_logits&&batched_logits,"layer diagnostic allocation");
 for(uint32_t base=0;base<DS4_N_LAYER;base+=8) {
  uint32_t ids[8],n=DS4_N_LAYER-base<8?DS4_N_LAYER-base:8;
  for(uint32_t j=0;j<n;j++)ids[j]=base+j;
  check(qwen_hybrid_metal_forward_token_ex(scalar_logits,NULL,NULL,one,ids,n,
        &s->engine->model,&s->engine->weights,first,(uint32_t)prompt->len),"scalar diagnostic forward");
  token_vec_push(&s->checkpoint,first);
  ds4_session_rewind(s,prompt->len);
  check(s->checkpoint_valid,"scalar diagnostic rewind");
  int toks[8];for(int t=0;t<rows;t++)toks[t]=first;
  check(qwen_hybrid_metal_forward_tokens(batched_logits,NULL,NULL,many,ids,n,
        &s->engine->model,&s->engine->weights,toks,(uint32_t)rows,(uint32_t)prompt->len,true,false),"batched diagnostic forward");
  token_vec_push(&s->checkpoint,first);
  ds4_session_rewind(s,prompt->len);
  check(s->checkpoint_valid,"batched diagnostic rewind");
  for(uint32_t j=0;j<n;j++){
   uint32_t diff=0;float max=0;
   for(uint32_t d=0;d<DS4_N_EMBD;d++){
    float a=one[(size_t)j*DS4_N_EMBD+d],b=many[(size_t)j*DS4_N_EMBD+d];
    if(memcmp(&a,&b,sizeof(a)))diff++;
    float delta=fabsf(a-b);if(delta>max)max=delta;
   }
   printf("LAYER_DIAG layer=%u differing=%u max=%g\n",ids[j],diff,max);
  }
 }
 uint32_t diff=0;float max=0;
 for(uint32_t i=0;i<DS4_N_VOCAB;i++){
  float a=scalar_logits[i],b=batched_logits[i];
  if(memcmp(&a,&b,sizeof(a)))diff++;
  float delta=fabsf(a-b);if(delta>max)max=delta;
 }
 printf("LAYER_DIAG logits_differing=%u max=%g\n",diff,max);
 free(one);free(many);free(scalar_logits);free(batched_logits);
 (void)err;
}
static void sampled_mtp_check(ds4_session *s, int prompt_len) {
 const bool supported=qwen_sampled_mtp_supported(s);
 check(supported==(s->engine->weights.output->type==DS4_TENSOR_NVFP4 ||
                   s->engine->weights.output->type==DS4_TENSOR_Q8_0 ||
                   s->engine->weights.output->type==DS4_TENSOR_Q4_64A),
       "expected sampled capability for tested quants");
 const struct { float temp, p, min; int k, depth; uint64_t seed; } cases[] = {
  {.temp=.3f,.p=.9f,.min=.05f,.k=20,.depth=1,.seed=42},
  {.temp=.7f,.p=.95f,.min=0,.k=40,.depth=4,.seed=123},
  {.temp=1.0f,.p=1,.min=.1f,.k=0,.depth=7,.seed=987},
  {.temp=.7f,.p=1,.min=0,.k=1,.depth=4,.seed=7},
  {.temp=.7f,.p=.95f,.min=0,.k=40,.depth=-1,.seed=42},
 };
 char err[512]={0};
 float *rows=malloc(48u*(size_t)DS4_N_VOCAB*sizeof(float));check(rows!=NULL,"sample logits allocation");
 for(size_t c=0;c<sizeof(cases)/sizeof(cases[0]);c++) {
  int tokens[48]; uint64_t states[48];
  uint64_t rng=cases[c].seed;
  ds4_session_rewind(s,prompt_len);check(s->checkpoint_valid,"sample baseline rewind");
  for(int i=0;i<48;i++) {
   tokens[i]=ds4_session_sample(s,cases[c].temp,cases[c].k,cases[c].p,cases[c].min,&rng);
   states[i]=rng;
   check(!ds4_session_eval(s,tokens[i],err,sizeof(err)),err);
   memcpy(rows+(size_t)i*DS4_N_VOCAB,s->logits,(size_t)DS4_N_VOCAB*sizeof(float));
  }
  ds4_session_rewind(s,prompt_len);rng=cases[c].seed;
  char depth[8];snprintf(depth,sizeof(depth),"%d",cases[c].depth);
  if(cases[c].depth<0)unsetenv("DS4_QWEN_MTP_K");else setenv("DS4_QWEN_MTP_K",depth,1);
  uint64_t old_draft=s->mtp_probe_total,old_hit=s->mtp_probe_hit;
  int cycles=0;
  for(int i=0;i<48;) {
   int first=ds4_session_sample(s,cases[c].temp,cases[c].k,cases[c].p,cases[c].min,&rng),accepted[8];
   int n=ds4_session_eval_speculative(s,first,48-i,-1,cases[c].temp,cases[c].k,cases[c].p,cases[c].min,&rng,accepted,8,err,sizeof(err));
   check(n>0&&n<=48-i,err);
   for(int j=0;j<n;j++)check(accepted[j]==tokens[i+j],"sampled MTP versus serial tokens");
   check(rng==states[i+n-1],"sampled MTP RNG parity including rejected draw");
   i+=n;cycles++;
   check(s->checkpoint.len==prompt_len+i,"sampled checkpoint length");
   check(!memcmp(s->logits,rows+(size_t)(i-1)*DS4_N_VOCAB,(size_t)DS4_N_VOCAB*sizeof(float)),"sampled full logits bit parity at EVERY committed boundary");
  }
  float maxerr=0;
  for(uint32_t v=0;v<DS4_N_VOCAB;v++) {
   check(isfinite(s->logits[v]),"finite sampled boundary logits");
   float delta=fabsf(s->logits[v]-rows[47u*(size_t)DS4_N_VOCAB+v]);if(delta>maxerr)maxerr=delta;
  }
  printf("SAMPLED_MTP case=%zu depth=%d cycles=%d drafted=%llu accepted=%llu max_logit_error=%g RNG=exact tokens=exact\n",c,cases[c].depth,cycles,(unsigned long long)(s->mtp_probe_total-old_draft),(unsigned long long)(s->mtp_probe_hit-old_hit),maxerr);
  fflush(stdout);
  check(maxerr<=1e-4f,"sampled MTP full boundary logits parity");
  check(supported ? s->mtp_probe_total>old_draft : s->mtp_probe_total==old_draft,
        "sampled path drafts only on verified layouts");
 }
 /* An EOS input, one-token output budget and one-slot caller buffer must not
  * spend random draws or leave speculative state beyond the committed token. */
 for(int mode=0;mode<3;mode++) {
  ds4_session_rewind(s,prompt_len);uint64_t rng=13;
  int first=ds4_session_sample(s,.7f,40,.95f,0,&rng);
  uint64_t before=rng;
  check(!ds4_session_eval(s,first,err,sizeof(err)),err);
  memcpy(rows,s->logits,(size_t)DS4_N_VOCAB*sizeof(float));
  ds4_session_rewind(s,prompt_len);
  int accepted[8];
  int n=ds4_session_eval_speculative(s,first,mode==1?1:8,mode==0?first:-1,.7f,40,.95f,0,&rng,accepted,mode==2?1:8,err,sizeof(err));
  check(n==1&&accepted[0]==first&&rng==before,"sampled EOS/budget/cap preserves RNG");
  check(!memcmp(rows,s->logits,(size_t)DS4_N_VOCAB*sizeof(float)),"sampled EOS/budget/cap full logits");
 }
 if(supported)for(int boundary=1;boundary<=3;boundary+=2) {
  int baseline[8];uint64_t states[8],seed=77;
  ds4_session_rewind(s,prompt_len);
  for(int i=0;i<8;i++) {
   baseline[i]=ds4_session_sample(s,.7f,40,.95f,0,&seed);
   check(!ds4_session_eval(s,baseline[i],err,sizeof(err)),err);
   states[i]=seed;
   memcpy(rows+(size_t)i*DS4_N_VOCAB,s->logits,(size_t)DS4_N_VOCAB*sizeof(float));
  }
  ds4_session_rewind(s,prompt_len);seed=77;
  setenv("DS4_QWEN_MTP_K","7",1);
  int first=ds4_session_sample(s,.7f,40,.95f,0,&seed),accepted[8];
  test_spec_boundary b={.stop_at=boundary};
  ds4_session_set_qwen_spec_boundary(s,spec_stop_after,&b);
  int n=ds4_session_eval_speculative(s,first,8,-1,.7f,40,.95f,0,&seed,accepted,8,err,sizeof(err));
  ds4_session_set_qwen_spec_boundary(s,NULL,NULL);
  check(n>0&&n<=boundary,"tool boundary caps accepted batch");
  for(int j=0;j<n;j++)check(accepted[j]==baseline[j],"tool boundary token parity");
  check(seed==states[n-1],"tool boundary RNG parity");
  check(!memcmp(s->logits,rows+(size_t)(n-1)*DS4_N_VOCAB,
       (size_t)DS4_N_VOCAB*sizeof(float)),"tool boundary full logits parity");
  printf("SAMPLED_BOUNDARY stop_at=%d accepted=%d seen=%d exact=1\n",boundary,n,b.seen);
 }
 unsetenv("DS4_QWEN_MTP_K");free(rows);
}
static void greedy_tool_boundary_check(ds4_session *s, int prompt_len) {
 char err[512]={0};int tokens[8];
 float *logits=malloc(8u*(size_t)DS4_N_VOCAB*sizeof(float));check(logits!=NULL,"tool logits allocation");
 ds4_session_rewind(s,prompt_len);
 for(int i=0;i<8;i++) {
  tokens[i]=ds4_session_argmax(s);
  check(!ds4_session_eval(s,tokens[i],err,sizeof(err)),err);
  memcpy(logits+(size_t)i*DS4_N_VOCAB,s->logits,(size_t)DS4_N_VOCAB*sizeof(float));
 }
 ds4_session_rewind(s,prompt_len);
 test_spec_boundary boundary={.stop_at=3};int accepted[8];
 ds4_session_set_qwen_spec_boundary(s,spec_stop_after,&boundary);
 int n=ds4_session_eval_speculative_argmax(s,tokens[0],8,-1,accepted,8,err,sizeof(err));
 ds4_session_set_qwen_spec_boundary(s,NULL,NULL);
 check(n>0&&n<=3,"greedy tool boundary cap");
 for(int i=0;i<n;i++)check(accepted[i]==tokens[i],"greedy tool token parity");
 check(!memcmp(s->logits,logits+(size_t)(n-1)*DS4_N_VOCAB,
               (size_t)DS4_N_VOCAB*sizeof(float)),"greedy tool transition retains FULL distribution");
 printf("GREEDY_TOOL_BOUNDARY accepted=%d full_logits=exact\n",n);
 free(logits);
}
static void verifier_rows_bench(ds4_session *s, int prompt_len) {
 char err[512]={0};int tokens[8];size_t rowbytes=(size_t)DS4_N_VOCAB*sizeof(float);
 float *ref=malloc(8*rowbytes),*got=malloc(8*rowbytes);check(ref&&got,"verifier bench memory");
 check(ds4_session_mark_rewind_point(s),"verifier bench mark");
 for(int i=0;i<8;i++) {
  tokens[i]=ds4_session_argmax(s);check(!ds4_session_eval(s,tokens[i],err,sizeof(err)),err);
  memcpy((char*)ref+i*rowbytes,s->logits,rowbytes);
 }
 const int widths[]={2,3,5,8};
 for(size_t w=0;w<sizeof(widths)/sizeof(*widths);w++)for(int pass=0;pass<4;pass++)for(int a=0;a<2;a++) {
  int arm=pass%2?1-a:a,n=widths[w];
  ds4_session_rewind(s,prompt_len);check(s->checkpoint_valid,"verifier bench rewind");
  setenv("DS4_QWEN_BF16_ROWS",arm?"1":"0",1);
  double t=now_sec();
  check(qwen_hybrid_metal_forward_tokens(got,NULL,NULL,NULL,NULL,0,&s->engine->model,&s->engine->weights,tokens,n,prompt_len,true,false),"verifier bench forward");
  double elapsed=now_sec()-t;
  check(!memcmp(ref,got,n*rowbytes),"verifier every row scalar-bit parity");
  for(int i=0;i<n;i++)token_vec_push(&s->checkpoint,tokens[i]);
  printf("VERIFY_ROWS context=%d rows=%d pass=%d arm=%d ms=%.6f logits=exact\n",prompt_len,n,pass,arm,elapsed*1000);
  fflush(stdout);
 }
 unsetenv("DS4_QWEN_BF16_ROWS");free(ref);free(got);
}
static void run_model(const char *path) {
 int engine_context=getenv("QWEN_ENGINE_CONTEXT")?atoi(getenv("QWEN_ENGINE_CONTEXT")):4096;
 if(engine_context<4096)engine_context=4096;
 ds4_engine_options opt={.model_path=path,.backend=DS4_BACKEND_METAL,
   .context_size=engine_context,.power_percent=100,.warm_weights=true};
 ds4_engine *e=NULL;check(!ds4_engine_open(&e,&opt),"engine");
 qwen_mtp_weights_t head={0};qwen_mtp_bind(&head,&e->model);
 check(qwen_mtp_is_valid(&head),"usable model-shaped MTP head");
 ds4_tensor wrong_norm=*head.enorm;wrong_norm.dim[0]++;
 head.enorm=&wrong_norm;check(!qwen_mtp_is_valid(&head),"reject wrong-width sidecar");
 ds4_tokens prompt={0},other={0};char err[512]={0};
 encode_chat_prompt(&e->vocab,NULL,"Write a Python function to merge two sorted lists. Explain its time complexity.",DS4_THINK_NONE,&prompt);
 int test_context=getenv("QWEN_TEST_CONTEXT")?atoi(getenv("QWEN_TEST_CONTEXT")):0;
 if(test_context>prompt.len){
  check(test_context<=engine_context-256,"bounded test context");int original=prompt.len;
  prompt.v=realloc(prompt.v,test_context*sizeof(*prompt.v));check(prompt.v!=NULL,"extended prompt");
  for(int i=original;i<test_context;i++)prompt.v[i]=prompt.v[i%original];
  prompt.len=prompt.cap=test_context;
 }
 encode_chat_prompt(&e->vocab,NULL,"Tell a story about a lost sailor.",DS4_THINK_NONE,&other);
 ds4_session *s=NULL,*b=NULL;check(!ds4_session_create(&s,e,engine_context),"session");
 check(!ds4_session_sync(s,&prompt,err,sizeof(err)),err);
 if(getenv("QWEN_VERIFY_BENCH")) {
  verifier_rows_bench(s,prompt.len);
  ds4_session_free(s);ds4_tokens_free(&prompt);ds4_tokens_free(&other);ds4_engine_close(e);
  return;
 }
 if(getenv("QWEN_BOUNDARY_ONLY")) {
  check(ds4_session_mark_rewind_point(s),"boundary mark");
  greedy_tool_boundary_check(s,prompt.len);
  ds4_session_free(s);ds4_tokens_free(&prompt);ds4_tokens_free(&other);ds4_engine_close(e);
  return;
 }
 if(getenv("QWEN_LAYER_DIAG")) {
  layer_diag(s,&prompt);
  ds4_session_free(s);ds4_tokens_free(&prompt);ds4_tokens_free(&other);ds4_engine_close(e);
  return;
 }
 check(g_qwen_pool.max_ctx==(uint32_t)engine_context,"Metal pool follows engine context");
 check(!qwen_hybrid_metal_forward_token_ex(NULL,NULL,NULL,NULL,NULL,0,&e->model,&e->weights,prompt.v[0],g_qwen_pool.max_ctx),"scalar cache bound");
 check(!qwen_hybrid_metal_forward_tokens(NULL,NULL,NULL,NULL,NULL,0,&e->model,&e->weights,prompt.v,2,g_qwen_pool.max_ctx-1,true,false),"verifier cache bound");
 check(ds4_session_payload_bytes(s)==0,"no invalid DS4-format persistence");
 FILE *disk=tmpfile();check(disk!=NULL,"temporary checkpoint");
 check(ds4_session_save_payload(s,disk,err,sizeof(err))!=0,"reject unsupported disk save");
 check(ds4_session_load_payload(s,disk,0,err,sizeof(err))!=0,"reject unsupported disk load");
 fclose(disk);
 float *initial=malloc(DS4_N_VOCAB*4ull);memcpy(initial,s->logits,DS4_N_VOCAB*4ull);
 check(ds4_session_mark_rewind_point(s),"mark");
 int tokens[96];
 for(int i=0;i<96;i++){tokens[i]=ds4_session_argmax(s);check(!ds4_session_eval(s,tokens[i],err,sizeof(err)),err);}
 check(!ds4_session_create(&b,e,engine_context),"other session");check(!ds4_session_sync(b,&other,err,sizeof(err)),err);
 check(g_qwen_pool.owner==b,"other owner");
 ds4_session_rewind(s,prompt.len);
 check(s->checkpoint_valid&&g_qwen_pool.owner==s,"restore ownership");
 check(!memcmp(initial,s->logits,DS4_N_VOCAB*4ull),"restore exact logits");
 for(int i=0;i<96;i++){check(tokens[i]==ds4_session_argmax(s),"repeated continuation");check(!ds4_session_eval(s,tokens[i],err,sizeof(err)),err);}
 ds4_session_rewind(s,prompt.len);
 for(int i=0;i<96;) {
   int accepted[8],n=ds4_session_eval_qwen_nextn_argmax(s,ds4_session_argmax(s),96-i,ds4_token_eos(e),accepted,8,err,sizeof(err));
   check(n>0,err);
   for(int j=0;j<n;j++)check(accepted[j]==tokens[i+j],"MTP versus serial tokens");
   i+=n;
 }
 sampled_mtp_check(s,prompt.len);
 greedy_tool_boundary_check(s,prompt.len);
 ds4_session_rewind(s,prompt.len-1);check(!s->checkpoint_valid,"unmarked rewind invalidates");
 check(!ds4_session_sync(s,&other,err,sizeof(err)),err);
 check(!ds4_session_can_rewind_to(s,prompt.len),"new prompt invalidates old mark");
 check(s->mtp_probe_total>0&&s->mtp_probe_hit>0,"MTP actually drafted and accepted tokens");
 printf("SMALL_RUNTIME_PASS model=%s tokens=96 hot_bytes=%zu MTP_drafted=%llu accepted=%llu\n",
    path,s->qwen_hot.cap,(unsigned long long)s->mtp_probe_total,(unsigned long long)s->mtp_probe_hit);
 free(initial);ds4_session_free(b);ds4_session_free(s);ds4_tokens_free(&prompt);ds4_tokens_free(&other);ds4_engine_close(e);
 check(!g_qwen_pool.inited&&!g_mtp_pool.inited&&!g_qwen_mtp_sidecar_ready,"engine close clears global pools");
}
int main(int argc,char **argv) {
 check(argc>=2,"model paths");
 for(int i=1;i<argc;i++)run_model(argv[i]);
 return 0;
}
