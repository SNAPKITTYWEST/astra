/* ================================================================
   ASTRA PHASE 1 — BLOCK 01
   FILE: astra_block01_core.c
   LANGUAGE: C11
   DEPENDENCIES: NONE
   PURPOSE:
     Deterministic recursive artifact discovery and binary inspection.
   ================================================================ */

#if defined(_WIN32)
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#else
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <ctype.h>

#define ASTRA_MAX_PATH        4096
#define ASTRA_MAX_NAME        1024
#define ASTRA_MAX_TENSORS     1048576
#define ASTRA_MAX_DIMS        64
#define ASTRA_MAX_FORMAT      32
#define ASTRA_DIGEST_BYTES    32
#define ASTRA_BLOCK_SIZE      65536

typedef enum {
    ASTRA_DTYPE_UNKNOWN = 0,
    ASTRA_DTYPE_F32,
    ASTRA_DTYPE_F16,
    ASTRA_DTYPE_BF16,
    ASTRA_DTYPE_F8,
    ASTRA_DTYPE_I8,
    ASTRA_DTYPE_I4,
    ASTRA_DTYPE_U8,
    ASTRA_DTYPE_I32,
    ASTRA_DTYPE_I64
} AstraDType;

typedef enum {
    ASTRA_FORMAT_UNKNOWN = 0,
    ASTRA_FORMAT_SAFETENSORS,
    ASTRA_FORMAT_NPZ,
    ASTRA_FORMAT_PT,
    ASTRA_FORMAT_PTH,
    ASTRA_FORMAT_BIN,
    ASTRA_FORMAT_GGUF,
    ASTRA_FORMAT_ONNX,
    ASTRA_FORMAT_ARCHIVE,
    ASTRA_FORMAT_RAW
} AstraFormat;

typedef struct {
    uint64_t lo;
    uint64_t hi;
} AstraU128;

typedef struct {
    uint64_t rank;
    uint64_t dims[ASTRA_MAX_DIMS];
} AstraShape;

typedef struct {
    uint64_t rank;
    uint64_t stride[ASTRA_MAX_DIMS];
} AstraStride;

typedef struct {
    uint64_t offset;
    uint64_t bytes;
} AstraStorage;

typedef struct {
    uint64_t tensor_id;
    char source[ASTRA_MAX_PATH];
    char path[ASTRA_MAX_PATH];
    char name[ASTRA_MAX_NAME];

    AstraShape shape;
    AstraStride stride;
    AstraStorage storage;

    AstraDType dtype;
    AstraFormat format;

    uint64_t elements;
    uint64_t bytes;

    char layout[64];
    char role[128];
    char parameter_group[256];

    uint8_t digest[ASTRA_DIGEST_BYTES];
} AstraTensor;

typedef struct {
    AstraTensor *items;
    uint64_t count;
    uint64_t capacity;
} AstraTensorRegistry;

typedef struct {
    char path[ASTRA_MAX_PATH];
    uint64_t size;
    AstraFormat format;
    uint8_t digest[ASTRA_DIGEST_BYTES];
} AstraArtifact;

typedef struct {
    AstraArtifact *items;
    uint64_t count;
    uint64_t capacity;
} AstraArtifactRegistry;


/* ================================================================
   SHA-256
   ================================================================ */

typedef struct {
    uint32_t state[8];
    uint64_t bit_count;
    uint8_t buffer[64];
    uint32_t buffer_size;
} AstraSHA256;

static uint32_t astra_rotr32(uint32_t x, uint32_t n)
{
    return (x >> n) | (x << (32U - n));
}

static uint32_t astra_ch(uint32_t x, uint32_t y, uint32_t z)
{
    return (x & y) ^ (~x & z);
}

static uint32_t astra_maj(uint32_t x, uint32_t y, uint32_t z)
{
    return (x & y) ^ (x & z) ^ (y & z);
}

static uint32_t astra_s0(uint32_t x)
{
    return astra_rotr32(x, 2) ^
           astra_rotr32(x, 13) ^
           astra_rotr32(x, 22);
}

static uint32_t astra_s1(uint32_t x)
{
    return astra_rotr32(x, 6) ^
           astra_rotr32(x, 11) ^
           astra_rotr32(x, 25);
}

static uint32_t astra_g0(uint32_t x)
{
    return astra_rotr32(x, 7) ^
           astra_rotr32(x, 18) ^
           (x >> 3);
}

static uint32_t astra_g1(uint32_t x)
{
    return astra_rotr32(x, 17) ^
           astra_rotr32(x, 19) ^
           (x >> 10);
}

static uint32_t astra_load_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) |
           ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) |
           (uint32_t)p[3];
}

static void astra_store_be32(uint8_t *p, uint32_t x)
{
    p[0] = (uint8_t)(x >> 24);
    p[1] = (uint8_t)(x >> 16);
    p[2] = (uint8_t)(x >> 8);
    p[3] = (uint8_t)x;
}

static const uint32_t astra_sha_k[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

static void astra_sha256_transform(AstraSHA256 *ctx,
                                   const uint8_t block[64])
{
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, h;
    uint32_t t1, t2;
    uint32_t i;

    for (i = 0; i < 16; ++i)
        w[i] = astra_load_be32(block + i * 4U);

    for (i = 16; i < 64; ++i)
        w[i] = astra_g1(w[i - 2]) +
               w[i - 7] +
               astra_g0(w[i - 15]) +
               w[i - 16];

    a = ctx->state[0];
    b = ctx->state[1];
    c = ctx->state[2];
    d = ctx->state[3];
    e = ctx->state[4];
    f = ctx->state[5];
    g = ctx->state[6];
    h = ctx->state[7];

    for (i = 0; i < 64; ++i) {
        t1 = h + astra_s1(e) + astra_ch(e, f, g)
             + astra_sha_k[i] + w[i];

        t2 = astra_s0(a) + astra_maj(a, b, c);

        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

static void astra_sha256_init(AstraSHA256 *ctx)
{
    memset(ctx, 0, sizeof(*ctx));

    ctx->state[0] = 0x6a09e667U;
    ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U;
    ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU;
    ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU;
    ctx->state[7] = 0x5be0cd19U;
}

static void astra_sha256_update(AstraSHA256 *ctx,
                                const uint8_t *data,
                                size_t length)
{
    size_t i = 0;

    ctx->bit_count += (uint64_t)length * 8ULL;

    while (i < length) {
        size_t available = 64U - ctx->buffer_size;
        size_t take = length - i;

        if (take > available)
            take = available;

        memcpy(ctx->buffer + ctx->buffer_size,
               data + i,
               take);

        ctx->buffer_size += (uint32_t)take;
        i += take;

        if (ctx->buffer_size == 64U) {
            astra_sha256_transform(ctx, ctx->buffer);
            ctx->buffer_size = 0;
        }
    }
}

static void astra_sha256_final(AstraSHA256 *ctx,
                               uint8_t digest[32])
{
    uint8_t pad[128];
    uint64_t bits;
    size_t pad_len;
    uint32_t i;

    memset(pad, 0, sizeof(pad));
    pad[0] = 0x80;

    bits = ctx->bit_count;

    if (ctx->buffer_size < 56U)
        pad_len = 56U - ctx->buffer_size;
    else
        pad_len = 120U - ctx->buffer_size;

    astra_sha256_update(ctx, pad, pad_len);

    for (i = 0; i < 8; ++i)
        ctx->buffer[56U + i] =
            (uint8_t)(bits >> (56U - i * 8U));

    astra_sha256_transform(ctx, ctx->buffer);

    for (i = 0; i < 8; ++i)
        astra_store_be32(digest + i * 4U, ctx->state[i]);
}

static int astra_sha256_file(const char *path,
                             uint8_t digest[32],
                             uint64_t *file_size)
{
    FILE *fp;
    uint8_t buffer[ASTRA_BLOCK_SIZE];
    size_t n;
    uint64_t total = 0;
    AstraSHA256 sha;

    fp = fopen(path, "rb");
    if (!fp)
        return -1;

    astra_sha256_init(&sha);

    while ((n = fread(buffer, 1, sizeof(buffer), fp)) != 0) {
        astra_sha256_update(&sha, buffer, n);
        total += (uint64_t)n;
    }

    if (ferror(fp)) {
        fclose(fp);
        return -2;
    }

    fclose(fp);

    astra_sha256_final(&sha, digest);

    if (file_size)
        *file_size = total;

    return 0;
}


/* ================================================================
   Utility
   ================================================================ */

static const char *astra_basename(const char *path)
{
    const char *a = strrchr(path, '/');
    const char *b = strrchr(path, '\\');
    const char *p = a > b ? a : b;

    return p ? p + 1 : path;
}

static void astra_lower_copy(char *dst,
                             size_t dst_size,
                             const char *src)
{
    size_t i;

    if (dst_size == 0)
        return;

    for (i = 0; i + 1 < dst_size && src[i]; ++i)
        dst[i] = (char)tolower((unsigned char)src[i]);

    dst[i] = '\0';
}

static AstraFormat astra_detect_format(const char *path)
{
    const char *name = astra_basename(path);
    const char *dot = strrchr(name, '.');
    char ext[32];

    if (!dot)
        return ASTRA_FORMAT_RAW;

    astra_lower_copy(ext, sizeof(ext), dot);

    if (strcmp(ext, ".safetensors") == 0)
        return ASTRA_FORMAT_SAFETENSORS;

    if (strcmp(ext, ".npz") == 0)
        return ASTRA_FORMAT_NPZ;

    if (strcmp(ext, ".pt") == 0)
        return ASTRA_FORMAT_PT;

    if (strcmp(ext, ".pth") == 0)
        return ASTRA_FORMAT_PTH;

    if (strcmp(ext, ".gguf") == 0)
        return ASTRA_FORMAT_GGUF;

    if (strcmp(ext, ".onnx") == 0)
        return ASTRA_FORMAT_ONNX;

    if (strcmp(ext, ".bin") == 0)
        return ASTRA_FORMAT_BIN;

    if (strcmp(ext, ".zip") == 0 ||
        strcmp(ext, ".tar") == 0 ||
        strcmp(ext, ".gz") == 0 ||
        strcmp(ext, ".tgz") == 0)
        return ASTRA_FORMAT_ARCHIVE;

    return ASTRA_FORMAT_RAW;
}

static const char *astra_format_name(AstraFormat format)
{
    switch (format) {
        case ASTRA_FORMAT_SAFETENSORS: return "safetensors";
        case ASTRA_FORMAT_NPZ:         return "npz";
        case ASTRA_FORMAT_PT:          return "pt";
        case ASTRA_FORMAT_PTH:         return "pth";
        case ASTRA_FORMAT_BIN:         return "bin";
        case ASTRA_FORMAT_GGUF:        return "gguf";
        case ASTRA_FORMAT_ONNX:        return "onnx";
        case ASTRA_FORMAT_ARCHIVE:     return "archive";
        case ASTRA_FORMAT_RAW:         return "raw";
        default:                       return "unknown";
    }
}

static uint64_t astra_dtype_bytes(AstraDType dtype)
{
    switch (dtype) {
        case ASTRA_DTYPE_F32: return 4;
        case ASTRA_DTYPE_F16: return 2;
        case ASTRA_DTYPE_BF16: return 2;
        case ASTRA_DTYPE_F8: return 1;
        case ASTRA_DTYPE_I8: return 1;
        case ASTRA_DTYPE_I4: return 1;
        case ASTRA_DTYPE_U8: return 1;
        case ASTRA_DTYPE_I32: return 4;
        case ASTRA_DTYPE_I64: return 8;
        default: return 0;
    }
}

static const char *astra_dtype_name(AstraDType dtype)
{
    switch (dtype) {
        case ASTRA_DTYPE_F32:  return "F32";
        case ASTRA_DTYPE_F16:  return "F16";
        case ASTRA_DTYPE_BF16: return "BF16";
        case ASTRA_DTYPE_F8:   return "F8";
        case ASTRA_DTYPE_I8:   return "I8";
        case ASTRA_DTYPE_I4:   return "I4";
        case ASTRA_DTYPE_U8:   return "U8";
        case ASTRA_DTYPE_I32:  return "I32";
        case ASTRA_DTYPE_I64:  return "I64";
        default:               return "UNKNOWN";
    }
}

static void astra_hex(const uint8_t *data,
                      size_t size,
                      char *out,
                      size_t out_size)
{
    static const char hex[] = "0123456789abcdef";
    size_t i;

    if (out_size == 0)
        return;

    if (out_size < size * 2U + 1U) {
        out[0] = '\0';
        return;
    }

    for (i = 0; i < size; ++i) {
        out[i * 2U]     = hex[data[i] >> 4];
        out[i * 2U + 1] = hex[data[i] & 15U];
    }

    out[size * 2U] = '\0';
}

static int astra_has_suffix(const char *s, const char *suffix)
{
    size_t a = strlen(s);
    size_t b = strlen(suffix);

    if (b > a)
        return 0;

    return strcmp(s + a - b, suffix) == 0;
}


/* ================================================================
   Registries
   ================================================================ */

static int astra_tensor_registry_init(AstraTensorRegistry *r)
{
    if (!r)
        return -1;

    r->count = 0;
    r->capacity = 1024;
    r->items = (AstraTensor *)calloc(
        r->capacity,
        sizeof(AstraTensor)
    );

    return r->items ? 0 : -2;
}

static void astra_tensor_registry_free(AstraTensorRegistry *r)
{
    if (!r)
        return;

    free(r->items);
    r->items = NULL;
    r->count = 0;
    r->capacity = 0;
}

static int astra_tensor_registry_grow(AstraTensorRegistry *r)
{
    AstraTensor *next;
    uint64_t capacity;

    if (r->capacity >= ASTRA_MAX_TENSORS)
        return -1;

    capacity = r->capacity * 2ULL;

    if (capacity > ASTRA_MAX_TENSORS)
        capacity = ASTRA_MAX_TENSORS;

    next = (AstraTensor *)realloc(
        r->items,
        capacity * sizeof(AstraTensor)
    );

    if (!next)
        return -2;

    memset(next + r->capacity,
           0,
           (capacity - r->capacity) * sizeof(AstraTensor));

    r->items = next;
    r->capacity = capacity;

    return 0;
}

static AstraTensor *astra_tensor_registry_add(
    AstraTensorRegistry *r)
{
    AstraTensor *t;

    if (!r)
        return NULL;

    if (r->count == r->capacity) {
        if (astra_tensor_registry_grow(r) != 0)
            return NULL;
    }

    t = &r->items[r->count];
    memset(t, 0, sizeof(*t));

    t->tensor_id = r->count;

    r->count++;

    return t;
}

static int astra_artifact_registry_init(AstraArtifactRegistry *r)
{
    if (!r)
        return -1;

    r->count = 0;
    r->capacity = 256;
    r->items = (AstraArtifact *)calloc(
        r->capacity,
        sizeof(AstraArtifact)
    );

    return r->items ? 0 : -2;
}

static void astra_artifact_registry_free(AstraArtifactRegistry *r)
{
    if (!r)
        return;

    free(r->items);
    r->items = NULL;
    r->count = 0;
    r->capacity = 0;
}

static int astra_artifact_registry_grow(AstraArtifactRegistry *r)
{
    AstraArtifact *next;
    uint64_t capacity;

    if (r->capacity >= ASTRA_MAX_TENSORS)
        return -1;

    capacity = r->capacity * 2ULL;

    if (capacity > ASTRA_MAX_TENSORS)
        capacity = ASTRA_MAX_TENSORS;

    next = (AstraArtifact *)realloc(
        r->items,
        capacity * sizeof(AstraArtifact)
    );

    if (!next)
        return -2;

    memset(next + r->capacity,
           0,
           (capacity - r->capacity) * sizeof(AstraArtifact));

    r->items = next;
    r->capacity = capacity;

    return 0;
}

static AstraArtifact *astra_artifact_add(AstraArtifactRegistry *r)
{
    AstraArtifact *a;

    if (r->count == r->capacity) {
        if (astra_artifact_registry_grow(r) != 0)
            return NULL;
    }

    a = &r->items[r->count++];
    memset(a, 0, sizeof(*a));

    return a;
}


/* ================================================================
   SafeTensors primitive reader
   ================================================================ */

static uint64_t astra_read_u64_le(const uint8_t *p)
{
    return ((uint64_t)p[0]) |
           ((uint64_t)p[1] << 8) |
           ((uint64_t)p[2] << 16) |
           ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) |
           ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) |
           ((uint64_t)p[7] << 56);
}

static int astra_read_file_prefix(const char *path,
                                  uint8_t *buffer,
                                  size_t capacity,
                                  size_t *received)
{
    FILE *fp;
    size_t n;

    fp = fopen(path, "rb");

    if (!fp)
        return -1;

    n = fread(buffer, 1, capacity, fp);

    if (ferror(fp)) {
        fclose(fp);
        return -2;
    }

    fclose(fp);

    if (received)
        *received = n;

    return 0;
}

static int astra_file_size(const char *path, uint64_t *size)
{
    FILE *fp;
    long end;

    fp = fopen(path, "rb");

    if (!fp)
        return -1;

    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -2;
    }

    end = ftell(fp);

    fclose(fp);

    if (end < 0)
        return -3;

    *size = (uint64_t)end;

    return 0;
}


/* ================================================================
   Minimal JSON scanner for SafeTensors metadata.

   This scanner intentionally does not construct synthetic tensors.
   It only extracts fields explicitly present in the header.
   ================================================================ */

static const char *astra_skip_ws(const char *p)
{
    while (*p &&
           (*p == ' ' ||
            *p == '\t' ||
            *p == '\r' ||
            *p == '\n'))
        ++p;

    return p;
}

static const char *astra_json_string_end(const char *p)
{
    int escaped = 0;

    if (*p != '"')
        return NULL;

    ++p;

    while (*p) {
        if (escaped) {
            escaped = 0;
        } else if (*p == '\\') {
            escaped = 1;
        } else if (*p == '"') {
            return p;
        }

        ++p;
    }

    return NULL;
}

static int astra_json_key_equals(const char *start,
                                 const char *end,
                                 const char *key)
{
    size_t n = (size_t)(end - start) + 1U;

    if (n != strlen(key) + 2U)
        return 0;

    if (start[0] != '"' ||
        start[n - 1] != '"')
        return 0;

    return strncmp(start + 1, key, n - 2U) == 0;
}

static const char *astra_json_find_key(const char *json,
                                       const char *key)
{
    const char *p = json;

    while ((p = strchr(p, '"')) != NULL) {
        const char *end = astra_json_string_end(p);

        if (!end)
            return NULL;

        if (astra_json_key_equals(p, end, key)) {
            const char *q = astra_skip_ws(end + 1);

            if (*q == ':')
                return astra_skip_ws(q + 1);
        }

        p = end + 1;
    }

    return NULL;
}

static int astra_json_read_string(const char *p,
                                  char *out,
                                  size_t out_size)
{
    const char *end;
    size_t n;

    if (!p || *p != '"')
        return -1;

    end = astra_json_string_end(p);

    if (!end)
        return -2;

    n = (size_t)(end - p - 1);

    if (n + 1 > out_size)
        return -3;

    memcpy(out, p + 1, n);
    out[n] = '\0';

    return 0;
}

static int astra_json_read_u64(const char *p,
                               uint64_t *value)
{
    char *end;
    unsigned long long v;

    if (!p || !value)
        return -1;

    v = strtoull(p, &end, 10);

    if (end == p)
        return -2;

    *value = (uint64_t)v;

    return 0;
}

static int astra_json_read_array_u64(const char *p,
                                     uint64_t *values,
                                     uint64_t *count)
{
    uint64_t n = 0;

    if (!p || *p != '[')
        return -1;

    ++p;

    p = astra_skip_ws(p);

    if (*p == ']') {
        *count = 0;
        return 0;
    }

    while (*p) {
        uint64_t value;
        char *end;

        if (n >= ASTRA_MAX_DIMS)
            return -2;

        value = strtoull(p, &end, 10);

        if (end == p)
            return -3;

        values[n++] = value;
        p = astra_skip_ws(end);

        if (*p == ']') {
            *count = n;
            return 0;
        }

        if (*p != ',')
            return -4;

        p = astra_skip_ws(p + 1);
    }

    return -5;
}


/* ================================================================
   SafeTensors parser
   ================================================================ */

static AstraDType astra_safetensors_dtype(const char *s)
{
    if (strcmp(s, "F32") == 0)
        return ASTRA_DTYPE_F32;

    if (strcmp(s, "F16") == 0)
        return ASTRA_DTYPE_F16;

    if (strcmp(s, "BF16") == 0)
        return ASTRA_DTYPE_BF16;

    if (strcmp(s, "F8_E4M3") == 0 ||
        strcmp(s, "F8_E5M2") == 0)
        return ASTRA_DTYPE_F8;

    if (strcmp(s, "I8") == 0)
        return ASTRA_DTYPE_I8;

    if (strcmp(s, "I32") == 0)
        return ASTRA_DTYPE_I32;

    if (strcmp(s, "I64") == 0)
        return ASTRA_DTYPE_I64;

    if (strcmp(s, "U8") == 0)
        return ASTRA_DTYPE_U8;

    return ASTRA_DTYPE_UNKNOWN;
}

static int astra_parse_safetensors(const char *path,
                                   AstraTensorRegistry *registry)
{
    FILE *fp;
    uint64_t file_size;
    uint8_t len_bytes[8];
    uint64_t header_size;
    char *header;
    size_t read_count;
    const char *p;

    if (astra_file_size(path, &file_size) != 0)
        return -1;

    if (file_size < 8)
        return -2;

    fp = fopen(path, "rb");

    if (!fp)
        return -3;

    if (fread(len_bytes, 1, 8, fp) != 8) {
        fclose(fp);
        return -4;
    }

    header_size = astra_read_u64_le(len_bytes);

    if (header_size > file_size - 8ULL) {
        fclose(fp);
        return -5;
    }

    if (header_size > SIZE_MAX - 1U) {
        fclose(fp);
        return -6;
    }

    header = (char *)malloc((size_t)header_size + 1U);

    if (!header) {
        fclose(fp);
        return -7;
    }

    read_count = fread(header, 1, (size_t)header_size, fp);

    fclose(fp);

    if (read_count != (size_t)header_size) {
        free(header);
        return -8;
    }

    header[header_size] = '\0';

    p = header;

    while ((p = strchr(p, '"')) != NULL) {
        const char *key_end;
        char tensor_name[ASTRA_MAX_NAME];
        const char *object;
        const char *dtype_value;
        const char *shape_value;
        const char *data_offsets;
        char dtype_string[64];
        uint64_t shape[ASTRA_MAX_DIMS];
        uint64_t rank = 0;
        uint64_t offsets[2] = {0, 0};
        AstraTensor *tensor;
        size_t key_len;

        key_end = astra_json_string_end(p);

        if (!key_end)
            break;

        key_len = (size_t)(key_end - p - 1);

        if (key_len == 0) {
            p = key_end + 1;
            continue;
        }

        if (key_len >= sizeof(tensor_name)) {
            p = key_end + 1;
            continue;
        }

        memcpy(tensor_name, p + 1, key_len);
        tensor_name[key_len] = '\0';

        object = astra_skip_ws(key_end + 1);

        if (*object != ':') {
            p = key_end + 1;
            continue;
        }

        object = astra_skip_ws(object + 1);

        if (*object != '{') {
            p = key_end + 1;
            continue;
        }

        dtype_value = astra_json_find_key(object, "dtype");
        shape_value = astra_json_find_key(object, "shape");
        data_offsets = astra_json_find_key(object, "data_offsets");

        if (!dtype_value ||
            !shape_value ||
            !data_offsets) {
            p = key_end + 1;
            continue;
        }

        if (astra_json_read_string(dtype_value,
                                   dtype_string,
                                   sizeof(dtype_string)) != 0) {
            p = key_end + 1;
            continue;
        }

        if (astra_json_read_array_u64(shape_value,
                                      shape,
                                      &rank) != 0) {
            p = key_end + 1;
            continue;
        }

        {
            uint64_t offset_count = 0;

            if (astra_json_read_array_u64(
                    data_offsets,
                    offsets,
                    &offset_count) != 0 ||
                offset_count != 2) {
                p = key_end + 1;
                continue;
            }
        }

        tensor = astra_tensor_registry_add(registry);

        if (!tensor) {
            free(header);
            return -9;
        }

        strncpy(tensor->source,
                path,
                sizeof(tensor->source) - 1U);

        strncpy(tensor->path,
                path,
                sizeof(tensor->path) - 1U);

        strncpy(tensor->name,
                tensor_name,
                sizeof(tensor->name) - 1U);

        tensor->format = ASTRA_FORMAT_SAFETENSORS;
        tensor->dtype = astra_safetensors_dtype(dtype_string);

        tensor->shape.rank = rank;

        {
            uint64_t i;
            uint64_t elements = 1;

            for (i = 0; i < rank; ++i) {
                tensor->shape.dims[i] = shape[i];

                if (shape[i] != 0 &&
                    elements > UINT64_MAX / shape[i]) {
                    elements = 0;
                    break;
                }

                elements *= shape[i];
            }

            tensor->elements = elements;
        }

        tensor->storage.offset =
            8ULL + header_size + offsets[0];

        tensor->storage.bytes =
            offsets[1] >= offsets[0]
                ? offsets[1] - offsets[0]
                : 0;

        tensor->bytes = tensor->storage.bytes;

        {
            uint64_t i;
            uint64_t running = 1;

            for (i = rank; i > 0; --i) {
                tensor->stride.stride[i - 1] = running;
                running *= tensor->shape.dims[i - 1];
            }

            tensor->stride.rank = rank;
        }

        strncpy(tensor->layout,
                "row-major-contiguous-if-strides-match",
                sizeof(tensor->layout) - 1U);

        strncpy(tensor->parameter_group,
                tensor_name,
                sizeof(tensor->parameter_group) - 1U);

        if (strstr(tensor_name, "embed") ||
            strstr(tensor_name, "token")) {
            strncpy(tensor->role,
                    "embedding_candidate",
                    sizeof(tensor->role) - 1U);
        } else if (strstr(tensor_name, "norm") ||
                   strstr(tensor_name, "ln_") ||
                   strstr(tensor_name, "layernorm")) {
            strncpy(tensor->role,
                    "normalization_candidate",
                    sizeof(tensor->role) - 1U);
        } else if (strstr(tensor_name, "q_proj") ||
                   strstr(tensor_name, "k_proj") ||
                   strstr(tensor_name, "v_proj")) {
            strncpy(tensor->role,
                    "attention_projection_candidate",
                    sizeof(tensor->role) - 1U);
        } else if (strstr(tensor_name, "mlp") ||
                   strstr(tensor_name, "ffn") ||
                   strstr(tensor_name, "gate") ||
                   strstr(tensor_name, "up_proj") ||
                   strstr(tensor_name, "down_proj")) {
            strncpy(tensor->role,
                    "mlp_candidate",
                    sizeof(tensor->role) - 1U);
        } else {
            strncpy(tensor->role,
                    "unclassified_parameter",
                    sizeof(tensor->role) - 1U);
        }

        p = key_end + 1;
    }

    free(header);

    return 0;
}


/* ================================================================
   GGUF discovery
   ================================================================ */

static int astra_parse_gguf(const char *path,
                            AstraTensorRegistry *registry)
{
    FILE *fp;
    uint8_t header[24];
    uint32_t magic;
    uint32_t version;
    uint64_t tensor_count;
    uint64_t metadata_count;
    uint64_t i;

    fp = fopen(path, "rb");

    if (!fp)
        return -1;

    if (fread(header, 1, sizeof(header), fp) != sizeof(header)) {
        fclose(fp);
        return -2;
    }

    magic =
        ((uint32_t)header[0]) |
        ((uint32_t)header[1] << 8) |
        ((uint32_t)header[2] << 16) |
        ((uint32_t)header[3] << 24);

    version =
        ((uint32_t)header[4]) |
        ((uint32_t)header[5] << 8) |
        ((uint32_t)header[6] << 16) |
        ((uint32_t)header[7] << 24);

    tensor_count = astra_read_u64_le(header + 8);
    metadata_count = astra_read_u64_le(header + 16);

    if (magic != 0x46554747U) {
        fclose(fp);
        return -3;
    }

    if (version == 0 ||
        tensor_count > ASTRA_MAX_TENSORS) {
        fclose(fp);
        return -4;
    }

    /*
       GGUF contains variable-length metadata and tensor descriptors.
       Phase 1 validates the container and records its existence.
       Tensor descriptor decoding is Phase 2.
    */

    (void)metadata_count;
    (void)i;

    fclose(fp);

    (void)registry;

    return 0;
}


/* ================================================================
   Artifact discovery
   ================================================================ */

static int astra_register_artifact(const char *path,
                                   AstraArtifactRegistry *artifacts)
{
    AstraArtifact *artifact;

    artifact = astra_artifact_add(artifacts);

    if (!artifact)
        return -1;

    strncpy(artifact->path,
            path,
            sizeof(artifact->path) - 1U);

    artifact->format = astra_detect_format(path);

    if (astra_sha256_file(path,
                          artifact->digest,
                          &artifact->size) != 0) {
        artifacts->count--;
        return -2;
    }

    return 0;
}

#if defined(_WIN32)

static int astra_discover_directory(const char *root,
                                    AstraArtifactRegistry *artifacts)
{
    char pattern[ASTRA_MAX_PATH];
    WIN32_FIND_DATAA fd;
    HANDLE h;

    if (snprintf(pattern,
                 sizeof(pattern),
                 "%s\\*",
                 root) >= (int)sizeof(pattern))
        return -1;

    h = FindFirstFileA(pattern, &fd);

    if (h == INVALID_HANDLE_VALUE)
        return -2;

    do {
        char child[ASTRA_MAX_PATH];

        if (strcmp(fd.cFileName, ".") == 0 ||
            strcmp(fd.cFileName, "..") == 0)
            continue;

        if (snprintf(child,
                     sizeof(child),
                     "%s\\%s",
                     root,
                     fd.cFileName) >= (int)sizeof(child))
            continue;

        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            astra_discover_directory(child, artifacts);
        } else {
            astra_register_artifact(child, artifacts);
        }

    } while (FindNextFileA(h, &fd));

    FindClose(h);

    return 0;
}

#else

static int astra_discover_directory(const char *root,
                                    AstraArtifactRegistry *artifacts)
{
    DIR *dir;
    struct dirent *entry;

    dir = opendir(root);

    if (!dir)
        return -1;

    while ((entry = readdir(dir)) != NULL) {
        char child[ASTRA_MAX_PATH];
        struct stat st;

        if (strcmp(entry->d_name, ".") == 0 ||
            strcmp(entry->d_name, "..") == 0)
            continue;

        if (snprintf(child,
                     sizeof(child),
                     "%s/%s",
                     root,
                     entry->d_name) >= (int)sizeof(child))
            continue;

        if (stat(child, &st) != 0)
            continue;

        if (S_ISDIR(st.st_mode)) {
            astra_discover_directory(child, artifacts);
        } else if (S_ISREG(st.st_mode)) {
            astra_register_artifact(child, artifacts);
        }
    }

    closedir(dir);

    return 0;
}

#endif


/* ================================================================
   Artifact dispatch
   ================================================================ */

static int astra_parse_artifact(
    const AstraArtifact *artifact,
    AstraTensorRegistry *registry)
{
    switch (artifact->format) {
        case ASTRA_FORMAT_SAFETENSORS:
            return astra_parse_safetensors(
                artifact->path,
                registry);

        case ASTRA_FORMAT_GGUF:
            return astra_parse_gguf(
                artifact->path,
                registry);

        case ASTRA_FORMAT_NPZ:
        case ASTRA_FORMAT_PT:
        case ASTRA_FORMAT_PTH:
        case ASTRA_FORMAT_BIN:
        case ASTRA_FORMAT_ONNX:
        case ASTRA_FORMAT_ARCHIVE:
        case ASTRA_FORMAT_RAW:
        case ASTRA_FORMAT_UNKNOWN:
        default:
            /*
               No dimensions are fabricated for formats whose
               container grammar is not implemented in Phase 1.
               The artifact remains registered and hashed.
            */
            return 0;
    }
}


/* ================================================================
   Deterministic registry output
   ================================================================ */

static void astra_print_tensor(const AstraTensor *t)
{
    uint64_t i;
    char digest[65];

    astra_hex(t->digest,
              sizeof(t->digest),
              digest,
              sizeof(digest));

    printf("TENSOR\n");
    printf("tensor_id=%llu\n",
           (unsigned long long)t->tensor_id);
    printf("source=%s\n", t->source);
    printf("path=%s\n", t->path);
    printf("name=%s\n", t->name);
    printf("dtype=%s\n", astra_dtype_name(t->dtype));
    printf("rank=%llu\n",
           (unsigned long long)t->shape.rank);

    printf("shape=");
    for (i = 0; i < t->shape.rank; ++i) {
        if (i)
            putchar(',');
        printf("%llu",
               (unsigned long long)t->shape.dims[i]);
    }
    putchar('\n');

    printf("stride=");
    for (i = 0; i < t->stride.rank; ++i) {
        if (i)
            putchar(',');
        printf("%llu",
               (unsigned long long)t->stride.stride[i]);
    }
    putchar('\n');

    printf("elements=%llu\n",
           (unsigned long long)t->elements);

    printf("bytes=%llu\n",
           (unsigned long long)t->bytes);

    printf("offset=%llu\n",
           (unsigned long long)t->storage.offset);

    printf("layout=%s\n", t->layout);
    printf("role=%s\n", t->role);
    printf("parameter_group=%s\n",
           t->parameter_group);
    printf("digest=%s\n", digest);
}

static void astra_print_artifact(
    const AstraArtifact *a)
{
    char digest[65];

    astra_hex(a->digest,
              sizeof(a->digest),
              digest,
              sizeof(digest));

    printf("ARTIFACT\n");
    printf("path=%s\n", a->path);
    printf("format=%s\n",
           astra_format_name(a->format));
    printf("bytes=%llu\n",
           (unsigned long long)a->size);
    printf("sha256=%s\n", digest);
}


/* ================================================================
   Main
   ================================================================ */

int main(int argc, char **argv)
{
    AstraArtifactRegistry artifacts;
    AstraTensorRegistry tensors;
    uint64_t i;

    if (argc < 2) {
        fprintf(stderr,
                "usage: %s <artifact-root>\n",
                argv[0]);
        return 2;
    }

    if (astra_artifact_registry_init(&artifacts) != 0)
        return 3;

    if (astra_tensor_registry_init(&tensors) != 0) {
        astra_artifact_registry_free(&artifacts);
        return 4;
    }

    if (astra_discover_directory(
            argv[1],
            &artifacts) != 0) {
        fprintf(stderr,
                "artifact discovery failed: %s\n",
                argv[1]);

        astra_tensor_registry_free(&tensors);
        astra_artifact_registry_free(&artifacts);

        return 5;
    }

    for (i = 0; i < artifacts.count; ++i) {
        astra_print_artifact(&artifacts.items[i]);

        if (astra_parse_artifact(
                &artifacts.items[i],
                &tensors) != 0) {
            fprintf(stderr,
                    "parse failure: %s\n",
                    artifacts.items[i].path);
        }
    }

    for (i = 0; i < tensors.count; ++i)
        astra_print_tensor(&tensors.items[i]);

    printf("ASTRA_PHASE=1\n");
    printf("ARTIFACT_COUNT=%llu\n",
           (unsigned long long)artifacts.count);
    printf("TENSOR_COUNT=%llu\n",
           (unsigned long long)tensors.count);

    astra_tensor_registry_free(&tensors);
    astra_artifact_registry_free(&artifacts);

    return 0;
}
