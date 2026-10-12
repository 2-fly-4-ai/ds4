#ifndef DS4_VISION_CACHE_H
#define DS4_VISION_CACHE_H

/* Private server cache. Caller serializes all access with inference_mu.
 * Entries belong to one immutable engine/preprocessing configuration and never
 * go to disk. Exact encoded bytes, not a digest alone, determine identity.
 * Returned data is a copy: request ownership and cancellation stay unchanged. */
#include "ds4.h"
#include <stdlib.h>
#include <string.h>

#define DS4_VISION_CACHE_ENTRIES 8
#define DS4_VISION_CACHE_BYTES (64u * 1024u * 1024u)

typedef struct {
    unsigned char *encoded;
    size_t encoded_bytes, embedding_bytes;
    ds4_vision_embedding embedding;
} ds4_vision_cache_entry;

typedef struct {
    const void *owner;
    uint32_t width;
    size_t bytes, count;
    ds4_vision_cache_entry entries[DS4_VISION_CACHE_ENTRIES]; /* MRU first */
} ds4_vision_cache;

static void ds4_vision_cache_remove(ds4_vision_cache *c, size_t i) {
    ds4_vision_cache_entry *e = &c->entries[i];
    c->bytes -= e->encoded_bytes + e->embedding_bytes;
    free(e->encoded);
    free(e->embedding.data);
    memmove(e, e + 1, (c->count - i - 1) * sizeof(*e));
    memset(&c->entries[--c->count], 0, sizeof(*e));
}

static void ds4_vision_cache_clear(ds4_vision_cache *c) {
    while (c->count) ds4_vision_cache_remove(c, c->count - 1);
    c->owner = NULL;
    c->width = 0;
}

static void ds4_vision_cache_bind(ds4_vision_cache *c, const void *owner, uint32_t width) {
    if (c->owner != owner || c->width != width) {
        ds4_vision_cache_clear(c);
        c->owner = owner;
        c->width = width;
    }
}

static bool ds4_vision_cache_get(ds4_vision_cache *c, const void *owner,
                                  uint32_t width, const void *encoded, size_t bytes,
                                  ds4_vision_embedding *out) {
    ds4_vision_cache_bind(c, owner, width);
    if (!owner || !width || !encoded || !bytes || !out || out->data) return false;
    for (size_t i = 0; i < c->count; i++) {
        ds4_vision_cache_entry e = c->entries[i];
        if (e.encoded_bytes != bytes || memcmp(e.encoded, encoded, bytes)) continue;
        float *data = malloc(e.embedding_bytes);
        if (!data) return false; /* A missed optimization must not fail a request. */
        memcpy(data, e.embedding.data, e.embedding_bytes);
        *out = e.embedding;
        out->data = data;
        memmove(&c->entries[1], &c->entries[0], i * sizeof(e));
        c->entries[0] = e;
        return true;
    }
    return false;
}

static bool ds4_vision_cache_put(ds4_vision_cache *c, const void *owner,
                                  uint32_t width, const void *encoded, size_t bytes,
                                  const ds4_vision_embedding *value) {
    ds4_vision_cache_bind(c, owner, width);
    if (!owner || !width || !encoded || !bytes || !value || !value->data || !value->token_count)
        return false;
    if (bytes >= DS4_VISION_CACHE_BYTES ||
        (size_t)value->token_count > (DS4_VISION_CACHE_BYTES - bytes) / sizeof(float) / width)
        return false;
    const size_t data_bytes = (size_t)value->token_count * width * sizeof(float);
    const size_t total = bytes + data_bytes;
    for (size_t i = 0; i < c->count; i++) {
        if (c->entries[i].encoded_bytes == bytes && !memcmp(c->entries[i].encoded, encoded, bytes)) {
            ds4_vision_cache_remove(c, i);
            break;
        }
    }
    /* Evict before allocating, so even insertion cannot exceed the payload cap. */
    while (c->count && (c->count == DS4_VISION_CACHE_ENTRIES || c->bytes > DS4_VISION_CACHE_BYTES - total))
        ds4_vision_cache_remove(c, c->count - 1);
    unsigned char *key = malloc(bytes);
    float *data = malloc(data_bytes);
    if (!key || !data) { free(key); free(data); return false; }
    memcpy(key, encoded, bytes);
    memcpy(data, value->data, data_bytes);
    memmove(&c->entries[1], &c->entries[0], c->count * sizeof(c->entries[0]));
    c->entries[0] = (ds4_vision_cache_entry){key, bytes, data_bytes, *value};
    c->entries[0].embedding.data = data;
    c->count++;
    c->bytes += total;
    return true;
}
#endif
