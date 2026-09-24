/* ================================================================
   ASTRA PHASE 2 — BLOCK 05
   FILE: astra_block08_validation.c
   LANGUAGE: C11
   DEPENDENCIES: NONE
   ================================================================ */

#include <stdint.h>
#include <stddef.h>

typedef struct {
    uint64_t rank;
    uint64_t dims[64];
} AstraValidationShape;

typedef struct {
    uint64_t rank;
    uint64_t stride[64];
} AstraValidationStride;

typedef struct {
    AstraValidationShape shape;
    AstraValidationStride stride;

    uint64_t elements;
    uint64_t bytes;
    uint64_t offset;

    uint32_t dtype_size;
} AstraValidationTensor;

static int astra_validate_shape(
    const AstraValidationTensor *t)
{
    uint64_t product = 1;
    uint64_t i;

    if (!t)
        return 0;

    if (t->shape.rank > 64)
        return 0;

    if (t->stride.rank !=
        t->shape.rank)
        return 0;

    for (i = 0;
         i < t->shape.rank;
         ++i) {
        if (t->shape.dims[i] == 0)
            return 0;

        if (product >
            UINT64_MAX /
            t->shape.dims[i])
            return 0;

        product *=
            t->shape.dims[i];
    }

    if (product != t->elements)
        return 0;

    return 1;
}

static int astra_validate_stride(
    const AstraValidationTensor *t)
{
    uint64_t expected = 1;
    uint64_t i;

    if (!t)
        return 0;

    for (i = t->shape.rank;
         i > 0;
         --i) {
        if (t->stride.stride[i - 1] !=
            expected)
            return 0;

        if (expected >
            UINT64_MAX /
            t->shape.dims[i - 1])
            return 0;

        expected *=
            t->shape.dims[i - 1];
    }

    return 1;
}

static int astra_validate_storage(
    const AstraValidationTensor *t)
{
    uint64_t expected;

    if (!t)
        return 0;

    if (t->dtype_size == 0)
        return 0;

    if (t->elements >
        UINT64_MAX /
        t->dtype_size)
        return 0;

    expected =
        t->elements *
        t->dtype_size;

    if (t->bytes < expected)
        return 0;

    if (t->offset >
        UINT64_MAX -
        t->bytes)
        return 0;

    return 1;
}

int astra_validate_tensor(
    const AstraValidationTensor *t)
{
    if (!astra_validate_shape(t))
        return 0;

    if (!astra_validate_stride(t))
        return 0;

    if (!astra_validate_storage(t))
        return 0;

    return 1;
}
