/* ================================================================
   ASTRA PHASE 2 — BLOCK 01
   FILE: astra_block04_tensor_formats.c
   LANGUAGE: C11
   DEPENDENCIES: NONE
   PURPOSE:
     Binary tensor-format decoding primitives.
   ================================================================ */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ASTRA_MAX_DIMS 64
#define ASTRA_MAX_NAME 1024
#define ASTRA_MAX_PATH 4096
#define ASTRA_MAX_META 4096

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

typedef struct {
    uint64_t rank;
    uint64_t dims[ASTRA_MAX_DIMS];
} AstraShape;

typedef struct {
    uint64_t rank;
    uint64_t stride[ASTRA_MAX_DIMS];
} AstraStride;

typedef struct {
    uint64_t id;
    char source[ASTRA_MAX_PATH];
    char name[ASTRA_MAX_NAME];

    AstraDType dtype;
    AstraShape shape;
    AstraStride stride;

    uint64_t elements;
    uint64_t bytes;
    uint64_t offset;

    uint8_t digest[32];
} AstraTensor;

typedef struct {
    AstraTensor *data;
    uint64_t count;
    uint64_t capacity;
} AstraTensorTable;


/* ================================================================
   Checked integer arithmetic
   ================================================================ */

static int astra_u64_add(uint64_t a,
                         uint64_t b,
                         uint64_t *out)
{
    if (UINT64_MAX - a < b)
        return 0;

    *out = a + b;
    return 1;
}

static int astra_u64_mul(uint64_t a,
                         uint64_t b,
                         uint64_t *out)
{
    if (a != 0 && b > UINT64_MAX / a)
        return 0;

    *out = a * b;
    return 1;
}


/* ================================================================
   Exact endian readers
   ================================================================ */

static uint16_t astra_u16le(const uint8_t *p)
{
    return
        (uint16_t)p[0] |
        ((uint16_t)p[1] << 8);
}

static uint32_t astra_u32le(const uint8_t *p)
{
    return
        (uint32_t)p[0] |
        ((uint32_t)p[1] << 8) |
        ((uint32_t)p[2] << 16) |
        ((uint32_t)p[3] << 24);
}

static uint64_t astra_u64le(const uint8_t *p)
{
    return
        (uint64_t)p[0] |
        ((uint64_t)p[1] << 8) |
        ((uint64_t)p[2] << 16) |
        ((uint64_t)p[3] << 24) |
        ((uint64_t)p[4] << 32) |
        ((uint64_t)p[5] << 40) |
        ((uint64_t)p[6] << 48) |
        ((uint64_t)p[7] << 56);
}

static uint16_t astra_u16be(const uint8_t *p)
{
    return
        ((uint16_t)p[0] << 8) |
        (uint16_t)p[1];
}

static uint32_t astra_u32be(const uint8_t *p)
{
    return
        ((uint32_t)p[0] << 24) |
        ((uint32_t)p[1] << 16) |
        ((uint32_t)p[2] << 8) |
        (uint32_t)p[3];
}

static uint64_t astra_u64be(const uint8_t *p)
{
    return
        ((uint64_t)p[0] << 56) |
        ((uint64_t)p[1] << 48) |
        ((uint64_t)p[2] << 40) |
        ((uint64_t)p[3] << 32) |
        ((uint64_t)p[4] << 24) |
        ((uint64_t)p[5] << 16) |
        ((uint64_t)p[6] << 8) |
        (uint64_t)p[7];
}


/* ================================================================
   SafeTensors dtype
   ================================================================ */

static AstraDType astra_safetensors_dtype(
    const char *name)
{
    if (strcmp(name, "F32") == 0)
        return ASTRA_DTYPE_F32;

    if (strcmp(name, "F16") == 0)
        return ASTRA_DTYPE_F16;

    if (strcmp(name, "BF16") == 0)
        return ASTRA_DTYPE_BF16;

    if (strcmp(name, "F8_E4M3") == 0)
        return ASTRA_DTYPE_F8;

    if (strcmp(name, "F8_E5M2") == 0)
        return ASTRA_DTYPE_F8;

    if (strcmp(name, "I8") == 0)
        return ASTRA_DTYPE_I8;

    if (strcmp(name, "I32") == 0)
        return ASTRA_DTYPE_I32;

    if (strcmp(name, "I64") == 0)
        return ASTRA_DTYPE_I64;

    if (strcmp(name, "U8") == 0)
        return ASTRA_DTYPE_U8;

    return ASTRA_DTYPE_UNKNOWN;
}


/* ================================================================
   Shape / stride
   ================================================================ */

static int astra_shape_set(
    AstraShape *shape,
    const uint64_t *dims,
    uint64_t rank)
{
    if (!shape || !dims)
        return 0;

    if (rank > ASTRA_MAX_DIMS)
        return 0;

    shape->rank = rank;

    if (rank)
        memcpy(shape->dims,
               dims,
               rank * sizeof(uint64_t));

    return 1;
}

static int astra_compute_elements(
    const AstraShape *shape,
    uint64_t *elements)
{
    uint64_t result = 1;
    uint64_t i;

    if (!shape || !elements)
        return 0;

    for (i = 0; i < shape->rank; ++i) {
        if (!astra_u64_mul(
                result,
                shape->dims[i],
                &result))
            return 0;
    }

    *elements = result;

    return 1;
}

static int astra_compute_contiguous_stride(
    const AstraShape *shape,
    AstraStride *stride)
{
    uint64_t running = 1;
    uint64_t i;

    if (!shape || !stride)
        return 0;

    stride->rank = shape->rank;

    for (i = shape->rank; i > 0; --i) {
        stride->stride[i - 1] = running;

        if (!astra_u64_mul(
                running,
                shape->dims[i - 1],
                &running))
            return 0;
    }

    return 1;
}


/* ================================================================
   SafeTensors header scanner
   ================================================================ */

static int astra_file_read_exact(
    FILE *fp,
    void *buffer,
    size_t bytes)
{
    return fread(buffer, 1, bytes, fp) == bytes;
}

static int astra_json_string(
    const uint8_t *data,
    uint64_t size,
    uint64_t *cursor,
    char *out,
    size_t out_size)
{
    uint64_t p;
    size_t n = 0;

    if (!data || !cursor || !out)
        return 0;

    p = *cursor;

    if (p >= size || data[p] != '"')
        return 0;

    ++p;

    while (p < size) {
        uint8_t c = data[p++];

        if (c == '"') {
            out[n] = '\0';
            *cursor = p;
            return 1;
        }

        if (c == '\\') {
            if (p >= size)
                return 0;

            c = data[p++];

            switch (c) {
                case '"':  c = '"';  break;
                case '\\': c = '\\'; break;
                case '/':  c = '/';  break;
                case 'b':  c = '\b'; break;
                case 'f':  c = '\f'; break;
                case 'n':  c = '\n'; break;
                case 'r':  c = '\r'; break;
                case 't':  c = '\t'; break;

                default:
                    return 0;
            }
        }

        if (n + 1 >= out_size)
            return 0;

        out[n++] = (char)c;
    }

    return 0;
}

static void astra_json_skip_ws(
    const uint8_t *data,
    uint64_t size,
    uint64_t *cursor)
{
    while (*cursor < size) {
        uint8_t c = data[*cursor];

        if (c == ' ' ||
            c == '\t' ||
            c == '\r' ||
            c == '\n')
            ++(*cursor);
        else
            break;
    }
}

static int astra_json_skip_value(
    const uint8_t *data,
    uint64_t size,
    uint64_t *cursor)
{
    uint8_t c;

    astra_json_skip_ws(data, size, cursor);

    if (*cursor >= size)
        return 0;

    c = data[*cursor];

    if (c == '"') {
        char discard[2];

        return astra_json_string(
            data,
            size,
            cursor,
            discard,
            sizeof(discard));
    }

    if (c == '{') {
        uint64_t depth = 0;
        int string_mode = 0;
        int escape = 0;

        do {
            c = data[(*cursor)++];

            if (string_mode) {
                if (escape)
                    escape = 0;
                else if (c == '\\')
                    escape = 1;
                else if (c == '"')
                    string_mode = 0;
                continue;
            }

            if (c == '"') {
                string_mode = 1;
            } else if (c == '{') {
                ++depth;
            } else if (c == '}') {
                if (depth == 0)
                    return 0;
                --depth;
            }

        } while (*cursor < size && depth);

        return depth == 0;
    }

    if (c == '[') {
        uint64_t depth = 0;
        int string_mode = 0;
        int escape = 0;

        do {
            c = data[(*cursor)++];

            if (string_mode) {
                if (escape)
                    escape = 0;
                else if (c == '\\')
                    escape = 1;
                else if (c == '"')
                    string_mode = 0;
                continue;
            }

            if (c == '"') {
                string_mode = 1;
            } else if (c == '[') {
                ++depth;
            } else if (c == ']') {
                if (depth == 0)
                    return 0;
                --depth;
            }

        } while (*cursor < size && depth);

        return depth == 0;
    }

    while (*cursor < size) {
        c = data[*cursor];

        if (c == ',' ||
            c == '}' ||
            c == ']')
            return 1;

        ++(*cursor);
    }

    return 1;
}


/* ================================================================
   SafeTensors complete tensor object parser
   ================================================================ */

static int astra_safetensors_parse_tensor(
    const uint8_t *json,
    uint64_t json_size,
    uint64_t *cursor,
    AstraTensor *tensor,
    const char *source,
    const char *name)
{
    char key[128];
    char dtype_name[64] = "";
    uint64_t shape[ASTRA_MAX_DIMS];
    uint64_t offsets[2];
    uint64_t rank = 0;
    uint64_t offset_count = 0;
    uint64_t elements;
    uint64_t p;

    memset(tensor, 0, sizeof(*tensor));

    strncpy(tensor->source,
            source,
            sizeof(tensor->source) - 1);

    strncpy(tensor->name,
            name,
            sizeof(tensor->name) - 1);

    p = *cursor;

    astra_json_skip_ws(
        json,
        json_size,
        &p);

    if (p >= json_size || json[p] != '{')
        return 0;

    ++p;

    for (;;) {
        astra_json_skip_ws(
            json,
            json_size,
            &p);

        if (p >= json_size)
            return 0;

        if (json[p] == '}') {
            ++p;
            break;
        }

        if (!astra_json_string(
                json,
                json_size,
                &p,
                key,
                sizeof(key)))
            return 0;

        astra_json_skip_ws(
            json,
            json_size,
            &p);

        if (p >= json_size || json[p] != ':')
            return 0;

        ++p;

        astra_json_skip_ws(
            json,
            json_size,
            &p);

        if (strcmp(key, "dtype") == 0) {
            if (!astra_json_string(
                    json,
                    json_size,
                    &p,
                    dtype_name,
                    sizeof(dtype_name)))
                return 0;

        } else if (strcmp(key, "shape") == 0) {
            if (p >= json_size || json[p] != '[')
                return 0;

            ++p;

            for (;;) {
                uint64_t value = 0;
                char *end;
                char number[32];
                size_t n = 0;

                astra_json_skip_ws(
                    json,
                    json_size,
                    &p);

                if (json[p] == ']') {
                    ++p;
                    break;
                }

                while (p < json_size &&
                       json[p] >= '0' &&
                       json[p] <= '9') {
                    if (n + 1 >= sizeof(number))
                        return 0;

                    number[n++] =
                        (char)json[p++];

                }

                if (n == 0)
                    return 0;

                number[n] = '\0';

                value = strtoull(
                    number,
                    &end,
                    10);

                if (!end || *end)
                    return 0;

                if (rank >= ASTRA_MAX_DIMS)
                    return 0;

                shape[rank++] = value;

                astra_json_skip_ws(
                    json,
                    json_size,
                    &p);

                if (json[p] == ',') {
                    ++p;
                    continue;
                }

                if (json[p] == ']') {
                    ++p;
                    break;
                }

                return 0;
            }

        } else if (strcmp(key, "data_offsets") == 0) {
            if (p >= json_size || json[p] != '[')
                return 0;

            ++p;

            for (;;) {
                char number[32];
                size_t n = 0;

                astra_json_skip_ws(
                    json,
                    json_size,
                    &p);

                if (json[p] == ']') {
                    ++p;
                    break;
                }

                while (p < json_size &&
                       json[p] >= '0' &&
                       json[p] <= '9') {
                    if (n + 1 >= sizeof(number))
                        return 0;

                    number[n++] =
                        (char)json[p++];
                }

                if (n == 0 ||
                    offset_count >= 2)
                    return 0;

                number[n] = '\0';

                offsets[offset_count++] =
                    strtoull(number, NULL, 10);

                astra_json_skip_ws(
                    json,
                    json_size,
                    &p);

                if (json[p] == ',') {
                    ++p;
                    continue;
                }

                if (json[p] == ']') {
                    ++p;
                    break;
                }

                return 0;
            }

        } else {
            if (!astra_json_skip_value(
                    json,
                    json_size,
                    &p))
                return 0;
        }

        astra_json_skip_ws(
            json,
            json_size,
            &p);

        if (p < json_size && json[p] == ',')
            ++p;
    }

    tensor->dtype =
        astra_safetensors_dtype(dtype_name);

    if (tensor->dtype ==
        ASTRA_DTYPE_UNKNOWN)
        return 0;

    if (offset_count != 2)
        return 0;

    if (!astra_shape_set(
            &tensor->shape,
            shape,
            rank))
        return 0;

    if (!astra_compute_elements(
            &tensor->shape,
            &elements))
        return 0;

    tensor->elements = elements;

    tensor->offset = offsets[0];
    tensor->bytes =
        offsets[1] >= offsets[0]
            ? offsets[1] - offsets[0]
            : 0;

    if (!astra_compute_contiguous_stride(
            &tensor->shape,
            &tensor->stride))
        return 0;

    *cursor = p;

    return 1;
}


/* ================================================================
   SafeTensors complete container reader
   ================================================================ */

int astra_parse_safetensors_file(
    const char *path,
    AstraTensorTable *table)
{
    FILE *fp;
    uint8_t prefix[8];
    uint64_t header_size;
    uint8_t *header;
    uint64_t cursor = 0;
    uint64_t file_size;
    uint64_t tensor_id = 0;

    if (!path || !table)
        return -1;

    fp = fopen(path, "rb");

    if (!fp)
        return -2;

    if (!astra_file_read_exact(
            fp,
            prefix,
            sizeof(prefix))) {
        fclose(fp);
        return -3;
    }

    header_size = astra_u64le(prefix);

    if (header_size >
        SIZE_MAX - 1ULL) {
        fclose(fp);
        return -4;
    }

    header = malloc(
        (size_t)header_size + 1U);

    if (!header) {
        fclose(fp);
        return -5;
    }

    if (!astra_file_read_exact(
            fp,
            header,
            (size_t)header_size)) {
        free(header);
        fclose(fp);
        return -6;
    }

    header[header_size] = 0;

    if (fseek(fp, 0, SEEK_END) != 0) {
        free(header);
        fclose(fp);
        return -7;
    }

    {
        long end = ftell(fp);

        if (end < 0) {
            free(header);
            fclose(fp);
            return -8;
        }

        file_size = (uint64_t)end;
    }

    fclose(fp);

    while (cursor < header_size) {
        char name[ASTRA_MAX_NAME];
        uint64_t object_cursor;
        AstraTensor tensor;

        astra_json_skip_ws(
            header,
            header_size,
            &cursor);

        if (cursor >= header_size)
            break;

        if (header[cursor] == '{' ||
            header[cursor] == '}') {
            ++cursor;
            continue;
        }

        if (header[cursor] == ',') {
            ++cursor;
            continue;
        }

        if (header[cursor] != '"') {
            ++cursor;
            continue;
        }

        if (!astra_json_string(
                header,
                header_size,
                &cursor,
                name,
                sizeof(name)))
            break;

        astra_json_skip_ws(
            header,
            header_size,
            &cursor);

        if (cursor >= header_size ||
            header[cursor] != ':')
            break;

        ++cursor;

        astra_json_skip_ws(
            header,
            header_size,
            &cursor);

        if (cursor >= header_size)
            break;

        if (strcmp(name, "__metadata__") == 0) {
            if (!astra_json_skip_value(
                    header,
                    header_size,
                    &cursor))
                break;

            continue;
        }

        object_cursor = cursor;

        if (!astra_safetensors_parse_tensor(
                header,
                header_size,
                &cursor,
                &tensor,
                path,
                name)) {
            cursor = object_cursor;

            if (!astra_json_skip_value(
                    header,
                    header_size,
                    &cursor))
                break;

            continue;
        }

        tensor.id = tensor_id++;

        if (table->count == table->capacity) {
            uint64_t new_capacity =
                table->capacity
                    ? table->capacity * 2
                    : 256;

            AstraTensor *new_data =
                realloc(
                    table->data,
                    new_capacity *
                    sizeof(AstraTensor));

            if (!new_data) {
                free(header);
                return -9;
            }

            table->data = new_data;
            table->capacity = new_capacity;
        }

        table->data[table->count++] = tensor;
    }

    free(header);

    (void)file_size;

    return 0;
}


/* ================================================================
   Raw binary descriptor
   ================================================================ */

typedef struct {
    uint64_t offset;
    uint64_t bytes;
    AstraDType dtype;
    AstraShape shape;
    int shape_known;
    int dtype_known;
} AstraRawDescriptor;

static int astra_raw_descriptor_validate(
    const AstraRawDescriptor *d)
{
    uint64_t elements;

    if (!d)
        return 0;

    if (!d->shape_known ||
        !d->dtype_known)
        return 0;

    if (!astra_compute_elements(
            &d->shape,
            &elements))
        return 0;

    if (elements == 0)
        return 0;

    if (d->offset >
        UINT64_MAX - d->bytes)
        return 0;

    return 1;
}


/* ================================================================
   Generic tensor table
   ================================================================ */

static void astra_tensor_table_init(
    AstraTensorTable *table)
{
    table->data = NULL;
    table->count = 0;
    table->capacity = 0;
}

static void astra_tensor_table_destroy(
    AstraTensorTable *table)
{
    if (!table)
        return;

    free(table->data);

    table->data = NULL;
    table->count = 0;
    table->capacity = 0;
}

static AstraTensor *astra_tensor_table_push(
    AstraTensorTable *table)
{
    AstraTensor *new_data;
    uint64_t new_capacity;

    if (table->count < table->capacity)
        return &table->data[table->count++];

    new_capacity =
        table->capacity
            ? table->capacity * 2
            : 256;

    new_data =
        realloc(
            table->data,
            new_capacity *
            sizeof(AstraTensor));

    if (!new_data)
        return NULL;

    table->data = new_data;
    table->capacity = new_capacity;

    memset(
        &table->data[table->count],
        0,
        sizeof(AstraTensor));

    return &table->data[table->count++];
}


/* ================================================================
   Format identification
   ================================================================ */

static int astra_magic_is(
    const uint8_t *data,
    size_t size,
    const char *magic,
    size_t magic_size)
{
    if (size < magic_size)
        return 0;

    return memcmp(
        data,
        magic,
        magic_size) == 0;
}

typedef enum {
    ASTRA_FORMAT_UNKNOWN = 0,
    ASTRA_FORMAT_SAFETENSORS,
    ASTRA_FORMAT_GGUF,
    ASTRA_FORMAT_ZIP,
    ASTRA_FORMAT_ONNX,
    ASTRA_FORMAT_RAW
} AstraFormat;

static AstraFormat astra_identify_bytes(
    const uint8_t *data,
    size_t size)
{
    if (size >= 4 &&
        data[0] == 'G' &&
        data[1] == 'G' &&
        data[2] == 'U' &&
        data[3] == 'F')
        return ASTRA_FORMAT_GGUF;

    if (size >= 4 &&
        data[0] == 'P' &&
        data[1] == 'K' &&
        (data[2] == 3 ||
         data[2] == 5 ||
         data[2] == 7))
        return ASTRA_FORMAT_ZIP;

    if (size >= 8 &&
        memcmp(data,
               "\x08\x00\x00\x00\x6d\x6f\x64\x65",
               8) == 0)
        return ASTRA_FORMAT_ONNX;

    if (size >= 8)
        return ASTRA_FORMAT_SAFETENSORS;

    return ASTRA_FORMAT_RAW;
}


/* ================================================================
   Phase 2 public entry
   ================================================================ */

int astra_phase2_format_dispatch(
    const char *path,
    AstraTensorTable *table)
{
    uint8_t prefix[16];
    size_t received = 0;
    AstraFormat format;

    if (!path || !table)
        return -1;

    {
        FILE *fp = fopen(path, "rb");

        if (!fp)
            return -3;

        received =
            fread(prefix,
                   1,
                   sizeof(prefix),
                   fp);

        fclose(fp);
    }

    format =
        astra_identify_bytes(
            prefix,
            received);

    if (format == ASTRA_FORMAT_SAFETENSORS) {
        return astra_parse_safetensors_file(
            path,
            table);
    }

    return 0;
}
