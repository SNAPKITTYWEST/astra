/* ================================================================
   ASTRA PHASE 2 — BLOCK 02
   FILE: astra_block05_graph.c
   LANGUAGE: C11
   DEPENDENCIES: NONE
   ================================================================ */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define ASTRA_GRAPH_MAX_NAME 256
#define ASTRA_GRAPH_MAX_INPUTS 64
#define ASTRA_GRAPH_MAX_OUTPUTS 64

typedef enum {
    ASTRA_OP_UNKNOWN = 0,
    ASTRA_OP_INPUT,
    ASTRA_OP_OUTPUT,
    ASTRA_OP_EMBEDDING,
    ASTRA_OP_LINEAR,
    ASTRA_OP_GEMM,
    ASTRA_OP_RMSNORM,
    ASTRA_OP_LAYERNORM,
    ASTRA_OP_SOFTMAX,
    ASTRA_OP_ROPE,
    ASTRA_OP_RESIDUAL,
    ASTRA_OP_ACTIVATION,
    ASTRA_OP_ATTENTION,
    ASTRA_OP_MLP,
    ASTRA_OP_QUANTIZE,
    ASTRA_OP_DEQUANTIZE
} AstraOperatorType;

typedef struct {
    uint64_t tensor_id;
    char name[ASTRA_GRAPH_MAX_NAME];
} AstraGraphTensorRef;

typedef struct {
    uint64_t node_id;
    AstraOperatorType type;

    char name[ASTRA_GRAPH_MAX_NAME];

    AstraGraphTensorRef
        inputs[ASTRA_GRAPH_MAX_INPUTS];

    AstraGraphTensorRef
        outputs[ASTRA_GRAPH_MAX_OUTPUTS];

    uint64_t input_count;
    uint64_t output_count;

    uint64_t parent_count;
    uint64_t parents[ASTRA_GRAPH_MAX_INPUTS];

    uint64_t child_count;
    uint64_t children[ASTRA_GRAPH_MAX_OUTPUTS];
} AstraGraphNode;

typedef struct {
    AstraGraphNode *nodes;
    uint64_t count;
    uint64_t capacity;
} AstraOperatorGraph;

static void astra_graph_init(
    AstraOperatorGraph *graph)
{
    graph->nodes = NULL;
    graph->count = 0;
    graph->capacity = 0;
}

static void astra_graph_destroy(
    AstraOperatorGraph *graph)
{
    free(graph->nodes);

    graph->nodes = NULL;
    graph->count = 0;
    graph->capacity = 0;
}

static AstraGraphNode *astra_graph_add(
    AstraOperatorGraph *graph,
    AstraOperatorType type,
    const char *name)
{
    AstraGraphNode *node;

    if (graph->count == graph->capacity) {
        uint64_t capacity =
            graph->capacity
                ? graph->capacity * 2
                : 256;

        AstraGraphNode *next =
            realloc(
                graph->nodes,
                capacity *
                sizeof(AstraGraphNode));

        if (!next)
            return NULL;

        graph->nodes = next;
        graph->capacity = capacity;
    }

    node =
        &graph->nodes[graph->count];

    memset(node, 0, sizeof(*node));

    node->node_id = graph->count;
    node->type = type;

    if (name)
        strncpy(
            node->name,
            name,
            sizeof(node->name) - 1);

    ++graph->count;

    return node;
}

static int astra_graph_add_input(
    AstraGraphNode *node,
    uint64_t tensor_id,
    const char *name)
{
    AstraGraphTensorRef *ref;

    if (node->input_count >=
        ASTRA_GRAPH_MAX_INPUTS)
        return 0;

    ref =
        &node->inputs[node->input_count++];

    ref->tensor_id = tensor_id;

    if (name)
        strncpy(
            ref->name,
            name,
            sizeof(ref->name) - 1);

    return 1;
}

static int astra_graph_add_output(
    AstraGraphNode *node,
    uint64_t tensor_id,
    const char *name)
{
    AstraGraphTensorRef *ref;

    if (node->output_count >=
        ASTRA_GRAPH_MAX_OUTPUTS)
        return 0;

    ref =
        &node->outputs[node->output_count++];

    ref->tensor_id = tensor_id;

    if (name)
        strncpy(
            ref->name,
            name,
            sizeof(ref->name) - 1);

    return 1;
}

static int astra_graph_edge(
    AstraOperatorGraph *graph,
    uint64_t parent,
    uint64_t child)
{
    AstraGraphNode *p;
    AstraGraphNode *c;

    if (parent >= graph->count ||
        child >= graph->count)
        return 0;

    p = &graph->nodes[parent];
    c = &graph->nodes[child];

    if (p->child_count >=
        ASTRA_GRAPH_MAX_OUTPUTS)
        return 0;

    if (c->parent_count >=
        ASTRA_GRAPH_MAX_INPUTS)
        return 0;

    p->children[p->child_count++] = child;
    c->parents[c->parent_count++] = parent;

    return 1;
}


/* ================================================================
   Tensor-name evidence classification
   ================================================================ */

static int astra_contains(
    const char *s,
    const char *needle)
{
    return s &&
           needle &&
           strstr(s, needle) != NULL;
}

static AstraOperatorType
astra_classify_tensor_role(const char *name)
{
    if (!name)
        return ASTRA_OP_UNKNOWN;

    if (astra_contains(name, "q_proj") ||
        astra_contains(name, "query"))
        return ASTRA_OP_LINEAR;

    if (astra_contains(name, "k_proj") ||
        astra_contains(name, "key"))
        return ASTRA_OP_LINEAR;

    if (astra_contains(name, "v_proj") ||
        astra_contains(name, "value"))
        return ASTRA_OP_LINEAR;

    if (astra_contains(name, "o_proj") ||
        astra_contains(name, "out_proj"))
        return ASTRA_OP_LINEAR;

    if (astra_contains(name, "rms_norm") ||
        astra_contains(name, "rmsnorm"))
        return ASTRA_OP_RMSNORM;

    if (astra_contains(name, "layer_norm") ||
        astra_contains(name, "layernorm"))
        return ASTRA_OP_LAYERNORM;

    if (astra_contains(name, "embed"))
        return ASTRA_OP_EMBEDDING;

    if (astra_contains(name, "up_proj") ||
        astra_contains(name, "gate_proj") ||
        astra_contains(name, "down_proj"))
        return ASTRA_OP_MLP;

    if (astra_contains(name, "mlp") ||
        astra_contains(name, "ffn"))
        return ASTRA_OP_MLP;

    return ASTRA_OP_UNKNOWN;
}


/* ================================================================
   Evidence-preserving graph construction
   ================================================================ */

typedef struct {
    uint64_t tensor_id;
    const char *name;
} AstraNamedTensor;

static void astra_graph_from_tensor_names(
    AstraOperatorGraph *graph,
    const AstraNamedTensor *tensors,
    uint64_t count)
{
    uint64_t i;

    for (i = 0; i < count; ++i) {
        AstraOperatorType type;
        AstraGraphNode *node;

        type =
            astra_classify_tensor_role(
                tensors[i].name);

        if (type == ASTRA_OP_UNKNOWN)
            continue;

        node =
            astra_graph_add(
                graph,
                type,
                tensors[i].name);

        if (!node)
            return;

        astra_graph_add_input(
            node,
            tensors[i].tensor_id,
            tensors[i].name);

        astra_graph_add_output(
            node,
            tensors[i].tensor_id,
            tensors[i].name);
    }
}


/* ================================================================
   Topological ordering
   ================================================================ */

static int astra_graph_topological(
    const AstraOperatorGraph *graph,
    uint64_t *order,
    uint64_t order_capacity)
{
    uint64_t *indegree;
    uint64_t *queue;
    uint64_t head = 0;
    uint64_t tail = 0;
    uint64_t output = 0;
    uint64_t i;

    if (order_capacity < graph->count)
        return 0;

    indegree =
        calloc(
            graph->count,
            sizeof(uint64_t));

    queue =
        malloc(
            graph->count *
            sizeof(uint64_t));

    if (!indegree || !queue) {
        free(indegree);
        free(queue);
        return 0;
    }

    for (i = 0; i < graph->count; ++i)
        indegree[i] =
            graph->nodes[i].parent_count;

    for (i = 0; i < graph->count; ++i) {
        if (indegree[i] == 0)
            queue[tail++] = i;
    }

    while (head < tail) {
        uint64_t node_id =
            queue[head++];

        const AstraGraphNode *node =
            &graph->nodes[node_id];

        order[output++] = node_id;

        for (i = 0;
             i < node->child_count;
             ++i) {
            uint64_t child =
                node->children[i];

            if (indegree[child] == 0) {
                free(indegree);
                free(queue);
                return 0;
            }

            --indegree[child];

            if (indegree[child] == 0)
                queue[tail++] = child;
        }
    }

    free(indegree);
    free(queue);

    return output == graph->count;
}


/* ================================================================
   Cycle detection
   ================================================================ */

static int astra_graph_visit(
    const AstraOperatorGraph *graph,
    uint64_t node,
    uint8_t *state)
{
    uint64_t i;

    if (state[node] == 1)
        return 0;

    if (state[node] == 2)
        return 1;

    state[node] = 1;

    for (i = 0;
         i < graph->nodes[node].child_count;
         ++i) {
        if (!astra_graph_visit(
                graph,
                graph->nodes[node].children[i],
                state))
            return 0;
    }

    state[node] = 2;

    return 1;
}

static int astra_graph_acyclic(
    const AstraOperatorGraph *graph)
{
    uint8_t *state;
    uint64_t i;
    int valid = 1;

    state =
        calloc(
            graph->count,
            sizeof(uint8_t));

    if (!state)
        return 0;

    for (i = 0;
         i < graph->count;
         ++i) {
        if (state[i] == 0 &&
            !astra_graph_visit(
                graph,
                i,
                state)) {
            valid = 0;
            break;
        }
    }

    free(state);

    return valid;
}
