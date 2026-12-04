package org.flexlb.config;

import lombok.Getter;
import lombok.Setter;

/**
 * Configures zero-manual-weight auto-weighting and weight-snapshot publication for separated
 * Embedding frontends.
 */
@Getter
@Setter
public final class EmbeddingWeightConfig {
    /** Whether periodic embedding auto-weight snapshot computation is active. */
    private boolean enabled = true;

    /**
     * Skip KV-cache status polling when FlexLB manages a pure Embedding cluster that does not
     * maintain KV caches.
     */
    private boolean skipCacheStatusPoll;

    /** Snapshot recomputation interval in milliseconds. */
    private long refreshIntervalMs = 1_000L;

    /** Advisory TTL in milliseconds attached to published snapshots for frontend staleness checks. */
    private long snapshotTtlMs = 15_000L;

    /** EWMA smoothing factor alpha in (0, 1] for pure execution throughput and waiting queue. */
    private double ewmaAlpha = 0.15;

    /** Multiplicative queue-depth dampening coefficient beta >= 0. */
    private double queuePenaltyBeta = 0.25;

    /** Waiting query length threshold below which no queue penalty is applied. */
    private double queueThreshold = 1.0;

    /** Maximum relative weight change allowed per refresh cycle (e.g. 0.15 = +/-15%). */
    private double maxStepChangeRatio = 0.15;

    /** Lower bound ratio relative to normalized mean weight (1.0) so slow cards keep probe traffic. */
    private double minWeightRatio = 0.10;

    /** Upper bound ratio relative to normalized mean weight (1.0). */
    private double maxWeightRatio = 10.0;

    /** Number of observed engine steps before a new node leaves warmup median weighting. */
    private long warmupSteps = 20L;

    /** Lower clamp on reported step latency (ms) to prevent division by near-zero spikes. */
    private double minStepLatencyMs = 0.1;

    /**
     * Port offset from discovered worker HTTP port to Embedding gRPC port (default +7 for RTP-LLM
     * embedding_rpc_server_port). Set to 0 to publish the discovered grpcPort verbatim.
     */
    private int targetPortOffset = 7;

    /**
     * Optional explicit port offset from discovered worker HTTP port to the gRPC port serving
     * {@code RpcService::GetWorkerStatus}. When {@code null}, pure-embedding deployments
     * ({@code enabled=true} and {@code skipCacheStatusPoll=true} with {@code targetPortOffset > 0})
     * default to {@link #targetPortOffset}; standard deployments keep the discovery default
     * ({@code grpcPort = httpPort + 1}). Explicit {@code worker_status_port} in
     * {@code MODEL_SERVICE_CONFIG} always takes precedence.
     */
    private Integer workerStatusPortOffset;

    /**
     * Resolves the default {@code workerStatusPort} offset relative to {@code httpPort}, or
     * {@code null} when discovery should keep its standard {@code grpcPort} default.
     */
    public Integer resolveDefaultWorkerStatusPortOffset() {
        if (workerStatusPortOffset != null) {
            return workerStatusPortOffset;
        }
        if (enabled && skipCacheStatusPoll && targetPortOffset > 0) {
            return targetPortOffset;
        }
        return null;
    }
}
