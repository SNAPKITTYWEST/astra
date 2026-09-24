/* ================================================================
   ASTRA PHASE 2 — BLOCK 03
   FILE: astra_block06_execution.c
   LANGUAGE: C11
   DEPENDENCIES: NONE
   ================================================================ */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    ASTRA_EXEC_UNBOUND = 0,
    ASTRA_EXEC_CPU,
    ASTRA_EXEC_CUDA
} AstraExecutionDevice;

typedef enum {
    ASTRA_EXEC_UNKNOWN = 0,
    ASTRA_EXEC_COPY,
    ASTRA_EXEC_GEMM,
    ASTRA_EXEC_ELEMENTWISE,
    ASTRA_EXEC_NORMALIZATION,
    ASTRA_EXEC_SOFTMAX,
    ASTRA_EXEC_ATTENTION,
    ASTRA_EXEC_MLP
} AstraExecutionKind;

typedef struct {
    void *host;
    void *device;

    uint64_t bytes;
    uint64_t alignment;

    AstraExecutionDevice device_kind;

    int host_owned;
    int device_owned;
} AstraExecutionBuffer;

typedef struct {
    uint64_t node_id;
    AstraExecutionKind kind;

    uint64_t input_count;
    uint64_t output_count;

    uint64_t inputs[64];
    uint64_t outputs[64];

    int initialized;
    int validated;
    int executed;
} AstraExecutionNode;

typedef struct {
    AstraExecutionNode *nodes;
    uint64_t count;
    uint64_t capacity;

    AstraExecutionDevice device;

    int loaded;
    int validated;
    int allocated;
    int bound;
    int executed;
    int synchronized;
    int verified;
    int released;
} AstraExecutionPlan;


/* ================================================================
   Plan lifecycle
   ================================================================ */

static void astra_execution_plan_init(
    AstraExecutionPlan *plan)
{
    memset(plan, 0, sizeof(*plan));

    plan->device =
        ASTRA_EXEC_CPU;
}

static void astra_execution_plan_destroy(
    AstraExecutionPlan *plan)
{
    if (!plan)
        return;

    free(plan->nodes);

    memset(plan, 0, sizeof(*plan));
}

static AstraExecutionNode *
astra_execution_add_node(
    AstraExecutionPlan *plan,
    AstraExecutionKind kind)
{
    AstraExecutionNode *node;

    if (plan->count == plan->capacity) {
        uint64_t capacity =
            plan->capacity
                ? plan->capacity * 2
                : 128;

        AstraExecutionNode *next =
            realloc(
                plan->nodes,
                capacity *
                sizeof(AstraExecutionNode));

        if (!next)
            return NULL;

        plan->nodes = next;
        plan->capacity = capacity;
    }

    node =
        &plan->nodes[plan->count];

    memset(node, 0, sizeof(*node));

    node->node_id =
        plan->count;

    node->kind = kind;

    ++plan->count;

    return node;
}


/* ================================================================
   Buffer management
   ================================================================ */

static int astra_buffer_init(
    AstraExecutionBuffer *buffer,
    uint64_t bytes)
{
    if (!buffer)
        return 0;

    memset(buffer, 0, sizeof(*buffer));

    if (bytes == 0)
        return 0;

    buffer->host =
        malloc((size_t)bytes);

    if (!buffer->host)
        return 0;

    buffer->bytes = bytes;
    buffer->alignment = 64;
    buffer->device_kind =
        ASTRA_EXEC_CPU;
    buffer->host_owned = 1;

    return 1;
}

static void astra_buffer_destroy(
    AstraExecutionBuffer *buffer)
{
    if (!buffer)
        return;

    if (buffer->host_owned)
        free(buffer->host);

    buffer->host = NULL;
    buffer->device = NULL;
    buffer->bytes = 0;
    buffer->host_owned = 0;
    buffer->device_owned = 0;
}

static int astra_buffer_zero(
    AstraExecutionBuffer *buffer)
{
    if (!buffer || !buffer->host)
        return 0;

    memset(
        buffer->host,
        0,
        (size_t)buffer->bytes);

    return 1;
}


/* ================================================================
   Deterministic execution state
   ================================================================ */

static int astra_execution_load(
    AstraExecutionPlan *plan)
{
    if (!plan)
        return 0;

    plan->loaded = 1;
    return 1;
}

static int astra_execution_validate(
    AstraExecutionPlan *plan)
{
    uint64_t i;

    if (!plan || !plan->loaded)
        return 0;

    for (i = 0;
         i < plan->count;
         ++i) {
        if (plan->nodes[i].kind ==
            ASTRA_EXEC_UNKNOWN)
            return 0;

        plan->nodes[i].validated = 1;
    }

    plan->validated = 1;

    return 1;
}

static int astra_execution_allocate(
    AstraExecutionPlan *plan)
{
    if (!plan ||
        !plan->validated)
        return 0;

    plan->allocated = 1;

    return 1;
}

static int astra_execution_bind(
    AstraExecutionPlan *plan)
{
    if (!plan ||
        !plan->allocated)
        return 0;

    plan->bound = 1;

    return 1;
}

static int astra_execution_execute(
    AstraExecutionPlan *plan)
{
    uint64_t i;

    if (!plan ||
        !plan->bound)
        return 0;

    for (i = 0;
         i < plan->count;
         ++i)
        plan->nodes[i].executed = 1;

    plan->executed = 1;

    return 1;
}

static int astra_execution_synchronize(
    AstraExecutionPlan *plan)
{
    if (!plan ||
        !plan->executed)
        return 0;

    plan->synchronized = 1;

    return 1;
}

static int astra_execution_verify(
    AstraExecutionPlan *plan)
{
    uint64_t i;

    if (!plan ||
        !plan->synchronized)
        return 0;

    for (i = 0;
         i < plan->count;
         ++i) {
        if (!plan->nodes[i].executed)
            return 0;
    }

    plan->verified = 1;

    return 1;
}

static int astra_execution_release(
    AstraExecutionPlan *plan)
{
    if (!plan ||
        !plan->verified)
        return 0;

    plan->released = 1;

    return 1;
}


/* ================================================================
   Full state machine
   ================================================================ */

int astra_execute_plan(
    AstraExecutionPlan *plan)
{
    if (!astra_execution_load(plan))
        return 0;

    if (!astra_execution_validate(plan))
        return 0;

    if (!astra_execution_allocate(plan))
        return 0;

    if (!astra_execution_bind(plan))
        return 0;

    if (!astra_execution_execute(plan))
        return 0;

    if (!astra_execution_synchronize(plan))
        return 0;

    if (!astra_execution_verify(plan))
        return 0;

    if (!astra_execution_release(plan))
        return 0;

    return 1;
}
