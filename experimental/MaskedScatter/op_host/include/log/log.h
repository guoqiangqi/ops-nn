/**
 * CANN Log utilities - STUB for standalone build
 * Provides minimal logging compatible with CANN API
 */
#ifndef __LOG_H__
#define __LOG_H__

#include <cstdio>
#include <cstdarg>

// ============================================================================
// OP_LOG macro - simple printf wrapper for standalone build
// In full CANN: maps to DLog/slog framework
// ============================================================================

#define OP_LOGE(ctx, fmt, ...) \
    do { fprintf(stderr, "[ERROR] %s: " fmt "\n", ctx, ##__VA_ARGS__); } while(0)

#define OP_LOGW(ctx, fmt, ...) \
    do { fprintf(stderr, "[WARN]  %s: " fmt "\n", ctx, ##__VA_ARGS__); } while(0)

#define OP_LOGI(ctx, fmt, ...) \
    do { fprintf(stdout, "[INFO]  %s: " fmt "\n", ctx, ##__VA_ARGS__); } while(0)

#define OP_LOGD(ctx, fmt, ...) \
    do { fprintf(stdout, "[DEBUG] %s: " fmt "\n", ctx, ##__VA_ARGS__); } while(0)

#define OP_CHECK_NULL_WITH_CONTEXT(ctx, ptr) \
    do { if (!(ptr)) { OP_LOGE(#ctx, "null pointer"); return ge::GRAPH_FAILED; } } while(0)

#define OP_CHECK_IF(cond, logger, action) \
    do { if (cond) { logger; action; } } while(0)

#endif  // __LOG_H__
