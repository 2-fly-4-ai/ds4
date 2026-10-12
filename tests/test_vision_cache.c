#include "../ds4_vision_cache.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    ds4_vision_cache c = {0};
    int engine1=1, engine2=2;
    float data[8] = {1,2,3,4,5,6,7,8};
    ds4_vision_embedding value = {.data=data, .token_count=2, .grid_width=3, .fingerprint={42}}, got={0};
    const unsigned char key[] = {0,1,2,255};
    assert(!ds4_vision_cache_get(&c,&engine1,4,key,sizeof(key),&got));
    assert(ds4_vision_cache_put(&c,&engine1,4,key,sizeof(key),&value));
    data[0]=99; /* Cache owns a copy. */
    assert(ds4_vision_cache_get(&c,&engine1,4,key,sizeof(key),&got));
    assert(got.data[0]==1 && got.grid_width==3 && got.fingerprint[0]==42);
    got.data[0]=100; free(got.data); got=(ds4_vision_embedding){0};
    assert(ds4_vision_cache_get(&c,&engine1,4,key,sizeof(key),&got) && got.data[0]==1);
    free(got.data); got=(ds4_vision_embedding){0};
    assert(!ds4_vision_cache_get(&c,&engine1,4,key,sizeof(key)-1,&got));
    unsigned char changed[]={0,1,3,255};
    assert(!ds4_vision_cache_get(&c,&engine1,4,changed,sizeof(changed),&got));
    assert(!ds4_vision_cache_get(&c,&engine2,4,key,sizeof(key),&got) && c.count==0 && c.bytes==0);
    for(unsigned char i=0;i<8;i++) assert(ds4_vision_cache_put(&c,&engine2,4,&i,1,&value));
    unsigned char first=0,last=8,evicted=1;
    assert(ds4_vision_cache_get(&c,&engine2,4,&first,1,&got));
    free(got.data); got=(ds4_vision_embedding){0};
    assert(ds4_vision_cache_put(&c,&engine2,4,&last,1,&value));
    assert(c.count==8 && !ds4_vision_cache_get(&c,&engine2,4,&evicted,1,&got));
    assert(ds4_vision_cache_get(&c,&engine2,4,&first,1,&got));
    free(got.data); got=(ds4_vision_embedding){0};
    assert(!ds4_vision_cache_get(&c,&engine2,8,&first,1,&got) && c.count==0);
    ds4_vision_embedding invalid=value; invalid.token_count=UINT32_MAX;
    assert(!ds4_vision_cache_put(&c,&engine2,UINT32_MAX,key,4,&invalid));
    assert(!ds4_vision_cache_put(&c,&engine2,4,key,DS4_VISION_CACHE_BYTES,&value));
    /* Exercise byte-bound eviction, not just the entry bound. */
    float *large=calloc(9u*1024u*1024u,sizeof(float)); assert(large);
    ds4_vision_embedding big={.data=large,.token_count=9u*1024u*1024u};
    assert(ds4_vision_cache_put(&c,&engine2,1,&first,1,&big));
    assert(ds4_vision_cache_put(&c,&engine2,1,&last,1,&big));
    assert(c.count==1 && c.bytes==36u*1024u*1024u+1 && c.bytes<=DS4_VISION_CACHE_BYTES);
    assert(ds4_vision_cache_put(&c,&engine2,1,&last,1,&big) && c.count==1);
    free(large); ds4_vision_cache_clear(&c);
    assert(!c.count && !c.bytes && !c.owner);
    puts("VISION_CACHE_PASS identity ownership metadata LRU count_and_byte_bounds overflow clear");
    return 0;
}
