/* ================================================================
   ASTRA PHASE 1 — BLOCK 03
   FILE: astra_block03_registry.c
   LANGUAGE: C11
   DEPENDENCIES: NONE
   ================================================================ */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define ASTRA_REGISTRY_INITIAL_CAPACITY 1024
#define ASTRA_REGISTRY_MAX_CAPACITY     1048576
#define ASTRA_NAME_CAPACITY             1024
#define ASTRA_PATH_CAPACITY             4096
#define ASTRA_MAX_DIMS                  64

typedef enum {
    ASTRA_UNKNOWN = 0,
    ASTRA_F32,
    ASTRA_F16,
    ASTRA_BF16,
    ASTRA_F8,
    ASTRA_I8,
    ASTRA_I4,
    ASTRA_U8,
    ASTRA_I32,
    ASTRA_I64
} AstraRegistryDType;

typedef struct {
    uint64_t rank;
    uint64_t value[ASTRA_MAX_DIMS];
} AstraRegistryShape;

typedef struct {
    uint64_t rank;
    uint64_t value[ASTRA_MAX_DIMS];
} AstraRegistryStride;

typedef struct {
    uint64_t id;
    char name[ASTRA_NAME_CAPACITY];
    char source[ASTRA_PATH_CAPACITY];

    AstraRegistryDType dtype;

    AstraRegistryShape shape;
    AstraRegistryStride stride;

    uint64_t elements;
    uint64_t bytes;
    uint64_t offset;

    uint8_t digest[32];
} AstraRegistryTensor;

typedef struct {
    AstraRegistryTensor *data;
    size_t size;
    size_t capacity;
} AstraRegistry;

static int astra_registry_create(AstraRegistry *r)
{
    if (!r)
        return 0;

    r->data = calloc(
        ASTRA_REGISTRY_INITIAL_CAPACITY,
        sizeof(*r->data)
    );

    if (!r->data)
        return 0;

    r->size = 0;
    r->capacity =
        ASTRA_REGISTRY_INITIAL_CAPACITY;

    return 1;
}

static void astra_registry_destroy(AstraRegistry *r)
{
    if (!r)
        return;

    free(r->data);

    r->data = NULL;
    r->size = 0;
    r->capacity = 0;
}

static int astra_registry_reserve(AstraRegistry *r,
                                  size_t requested)
{
    AstraRegistryTensor *p;
    size_t capacity;

    if (requested <= r->capacity)
        return 1;

    capacity = r->capacity;

    while (capacity < requested) {
        if (capacity >= ASTRA_REGISTRY_MAX_CAPACITY)
            return 0;

        capacity *= 2;
    }

    if (capacity > ASTRA_REGISTRY_MAX_CAPACITY)
        capacity = ASTRA_REGISTRY_MAX_CAPACITY;

    p = realloc(
        r->data,
        capacity * sizeof(*p)
    );

    if (!p)
        return 0;

    memset(
        p + r->capacity,
        0,
        (capacity - r->capacity) * sizeof(*p)
    );

    r->data = p;
    r->capacity = capacity;

    return 1;
}

static AstraRegistryTensor *astra_registry_insert(
    AstraRegistry *r)
{
    AstraRegistryTensor *t;

    if (!r)
        return NULL;

    if (!astra_registry_reserve(
            r,
            r->size + 1))
        return NULL;

    t = &r->data[r->size];

    memset(t, 0, sizeof(*t));

    t->id = (uint64_t)r->size;

    ++r->size;

    return t;
}

static uint64_t astra_registry_elements(
    const AstraRegistryShape *shape)
{
    uint64_t result = 1;
    uint64_t i;

    if (shape->rank == 0)
        return 0;

    for (i = 0; i < shape->rank; ++i) {
        if (shape->value[i] != 0 &&
            result > UINT64_MAX /
                     shape->value[i])
            return 0;

        result *= shape->value[i];
    }

    return result;
}

static int astra_registry_contiguous(
    const AstraRegistryTensor *t)
{
    uint64_t expected = 1;
    uint64_t i;

    if (t->shape.rank != t->stride.rank)
        return 0;

    for (i = t->shape.rank; i > 0; --i) {
        if (t->stride.value[i - 1] != expected)
            return 0;

        expected *= t->shape.value[i - 1];
    }

    return 1;
}

static void astra_registry_compute_stride(
    AstraRegistryTensor *t)
{
    uint64_t running = 1;
    uint64_t i;

    t->stride.rank = t->shape.rank;

    for (i = t->shape.rank; i > 0; --i) {
        t->stride.value[i - 1] = running;
        running *= t->shape.value[i - 1];
    }
}

static uint64_t astra_registry_dtype_size(
    AstraRegistryDType dtype)
{
    switch (dtype) {
        case ASTRA_F32:
            return 4;

        case ASTRA_F16:
        case ASTRA_BF16:
            return 2;

        case ASTRA_F8:
        case ASTRA_I8:
        case ASTRA_I4:
        case ASTRA_U8:
            return 1;

        case ASTRA_I32:
            return 4;

        case ASTRA_I64:
            return 8;

        default:
            return 0;
    }
}

static int astra_registry_validate(
    const AstraRegistryTensor *t)
{
    uint64_t expected_bytes;
    uint64_t element_size;

    if (!t)
        return 0;

    if (t->shape.rank > ASTRA_MAX_DIMS)
        return 0;

    if (t->stride.rank != t->shape.rank)
        return 0;

    if (t->elements == 0)
        return 0;

    element_size =
        astra_registry_dtype_size(t->dtype);

    if (element_size == 0)
        return 0;

    if (t->elements >
        UINT64_MAX / element_size)
        return 0;

    expected_bytes =
        t->elements * element_size;

    if (t->bytes != 0 &&
        t->bytes < expected_bytes)
        return 0;

    return 1;
}
