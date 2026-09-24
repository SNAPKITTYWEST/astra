/* ================================================================
   ASTRA PHASE 2 — BLOCK 04
   FILE: astra_block07_manifest.c
   LANGUAGE: C11
   DEPENDENCIES: NONE
   ================================================================ */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define ASTRA_MANIFEST_LINE 8192

typedef struct {
    uint64_t id;
    const char *name;
    const char *source;
    uint64_t rank;
    const uint64_t *shape;
    const uint64_t *stride;
    uint64_t elements;
    uint64_t bytes;
    uint64_t offset;
    const char *dtype;
} AstraManifestTensor;

static void astra_json_escape(
    FILE *fp,
    const char *s)
{
    const unsigned char *p =
        (const unsigned char *)s;

    fputc('"', fp);

    while (*p) {
        switch (*p) {
            case '"':
                fputs("\\\"", fp);
                break;

            case '\\':
                fputs("\\\\", fp);
                break;

            case '\n':
                fputs("\\n", fp);
                break;

            case '\r':
                fputs("\\r", fp);
                break;

            case '\t':
                fputs("\\t", fp);
                break;

            default:
                if (*p < 32)
                    fprintf(
                        fp,
                        "\\u%04x",
                        (unsigned)*p);
                else
                    fputc(*p, fp);
                break;
        }

        ++p;
    }

    fputc('"', fp);
}

static void astra_manifest_shape(
    FILE *fp,
    const uint64_t *values,
    uint64_t rank)
{
    uint64_t i;

    fputc('[', fp);

    for (i = 0; i < rank; ++i) {
        if (i)
            fputc(',', fp);

        fprintf(
            fp,
            "%llu",
            (unsigned long long)values[i]);
    }

    fputc(']', fp);
}

static void astra_manifest_tensor(
    FILE *fp,
    const AstraManifestTensor *t,
    int comma)
{
    if (comma)
        fputs(",\n", fp);

    fputs("    {\n", fp);

    fprintf(
        fp,
        "      \"tensor_id\": %llu,\n",
        (unsigned long long)t->id);

    fputs("      \"name\": ", fp);
    astra_json_escape(fp, t->name);
    fputs(",\n", fp);

    fputs("      \"source\": ", fp);
    astra_json_escape(fp, t->source);
    fputs(",\n", fp);

    fprintf(
        fp,
        "      \"rank\": %llu,\n",
        (unsigned long long)t->rank);

    fputs("      \"shape\": ", fp);
    astra_manifest_shape(
        fp,
        t->shape,
        t->rank);
    fputs(",\n", fp);

    fputs("      \"stride\": ", fp);
    astra_manifest_shape(
        fp,
        t->stride,
        t->rank);
    fputs(",\n", fp);

    fputs("      \"dtype\": ", fp);
    astra_json_escape(fp, t->dtype);
    fputs(",\n", fp);

    fprintf(
        fp,
        "      \"elements\": %llu,\n",
        (unsigned long long)t->elements);

    fprintf(
        fp,
        "      \"bytes\": %llu,\n",
        (unsigned long long)t->bytes);

    fprintf(
        fp,
        "      \"offset\": %llu\n",
        (unsigned long long)t->offset);

    fputs("    }", fp);
}

int astra_write_manifest(
    const char *path,
    const AstraManifestTensor *tensors,
    uint64_t count)
{
    FILE *fp;
    uint64_t i;

    fp = fopen(path, "wb");

    if (!fp)
        return 0;

    fputs("{\n", fp);
    fputs("  \"astra_phase\": 2,\n", fp);
    fputs("  \"tensor_count\": ", fp);

    fprintf(
        fp,
        "%llu,\n",
        (unsigned long long)count);

    fputs("  \"tensors\": [\n", fp);

    for (i = 0; i < count; ++i)
        astra_manifest_tensor(
            fp,
            &tensors[i],
            i != 0);

    fputs("\n  ]\n", fp);
    fputs("}\n", fp);

    if (fclose(fp) != 0)
        return 0;

    return 1;
}
