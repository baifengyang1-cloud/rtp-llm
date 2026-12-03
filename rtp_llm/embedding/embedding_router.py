"""Weighted remote backend router for separated Embedding frontends.

Supports:
1. Multi-group weighted routing configured via ``EMBEDDING_BACKEND_WEIGHTS``
   (Option B: a small CPU frontend pool routes across heterogeneous GPU
   deployments with per-card or per-group weights).
2. Single-group fallback via ``HostService`` (``MODEL_SERVICE_CONFIG``
   ``pd_fusion_endpoint``) when ``ROLE_TYPE=FRONTEND`` is enabled without
   explicit ``EMBEDDING_BACKEND_WEIGHTS``.
"""

from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

EMBEDDING_BACKEND_WEIGHTS_ENV = "EMBEDDING_BACKEND_WEIGHTS"
EMBEDDING_RPC_PORT_OFFSET_ENV = "EMBEDDING_RPC_PORT_OFFSET"
EMBEDDING_LB_STRATEGY_ENV = "EMBEDDING_LB_STRATEGY"
EMBEDDING_ROUTE_RETRY_COUNT_ENV = "EMBEDDING_ROUTE_RETRY_COUNT"
EMBEDDING_ROUTE_TIMEOUT_MS_ENV = "EMBEDDING_ROUTE_TIMEOUT_MS"
EMBEDDING_UNHEALTHY_COOLDOWN_S_ENV = "EMBEDDING_UNHEALTHY_COOLDOWN_S"
EMBEDDING_HOST_REFRESH_INTERVAL_S_ENV = "EMBEDDING_HOST_REFRESH_INTERVAL_S"

DEFAULT_EMBEDDING_RPC_PORT_OFFSET = 7
DEFAULT_LB_STRATEGY = "weighted_least_inflight"
DEFAULT_RETRY_COUNT = 1
DEFAULT_TIMEOUT_MS = 0
DEFAULT_UNHEALTHY_COOLDOWN_S = 5.0
DEFAULT_HOST_REFRESH_INTERVAL_S = 5.0

VALID_LB_STRATEGIES = frozenset(
    {"weighted_least_inflight", "weighted_round_robin", "weighted_random"}
)
VALID_WEIGHT_MODES = frozenset({"per_host", "group"})

HostPortProvider = Callable[[bool], Sequence[Tuple[str, int]]]


@dataclass(frozen=True)
class EmbeddingBackendGroupConfig:
    name: str
    domain: str
    weight: float = 1.0
    weight_mode: str = "per_host"
    port_offset: int = DEFAULT_EMBEDDING_RPC_PORT_OFFSET
    use_local: bool = False


@dataclass(frozen=True)
class EmbeddingRouterConfig:
    groups: Tuple[EmbeddingBackendGroupConfig, ...]
    strategy: str = DEFAULT_LB_STRATEGY
    port_offset: int = DEFAULT_EMBEDDING_RPC_PORT_OFFSET
    retry_count: int = DEFAULT_RETRY_COUNT
    timeout_ms: int = DEFAULT_TIMEOUT_MS
    unhealthy_cooldown_s: float = DEFAULT_UNHEALTHY_COOLDOWN_S
    host_refresh_interval_s: float = DEFAULT_HOST_REFRESH_INTERVAL_S
    use_local: bool = False


@dataclass(frozen=True)
class BackendTarget:
    address: str
    group: str
    weight: float
    http_address: str


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _parse_int(value: Any, default: int, *, min_value: Optional[int] = None) -> int:
    if value is None or value == "":
        result = default
    else:
        result = int(value)
    if min_value is not None and result < min_value:
        raise ValueError(f"Expected integer >= {min_value}, got {result}")
    return result


def _parse_float(
    value: Any, default: float, *, min_value: Optional[float] = None
) -> float:
    if value is None or value == "":
        result = default
    else:
        result = float(value)
    if min_value is not None and result < min_value:
        raise ValueError(f"Expected float >= {min_value}, got {result}")
    return result


def _parse_local_host_ports(domain: str) -> List[Tuple[str, int]]:
    hosts: List[Tuple[str, int]] = []
    for raw_item in domain.split(","):
        item = raw_item.strip()
        if not item:
            continue
        ip, port_str = item.rsplit(":", 1)
        hosts.append((ip.strip(), int(port_str.strip())))
    return hosts


def _make_vip_provider(domain: str, use_local: bool) -> HostPortProvider:
    if use_local:
        static_hosts = tuple(_parse_local_host_ports(domain))
        return lambda refresh=False: static_hosts

    def _get_hosts(refresh: bool = False) -> List[Tuple[str, int]]:
        nonlocal wrapper
        if wrapper is None:
            from rtp_llm.server.host_service import VipServerWrapper

            wrapper = VipServerWrapper(domain, use_local=False)
        raw_hosts = wrapper.get_hosts(refresh=refresh)
        return [(host.ip, int(host.port)) for host in raw_hosts]

    wrapper: Any = None
    return _get_hosts


def parse_embedding_router_config(
    raw_json: str,
    env: Optional[Dict[str, str]] = None,
) -> EmbeddingRouterConfig:
    """Parse ``EMBEDDING_BACKEND_WEIGHTS`` JSON and optional env overrides."""
    environ = os.environ if env is None else env
    parsed = json.loads(raw_json)

    if isinstance(parsed, list):
        raw_groups = parsed
        root: Dict[str, Any] = {}
    elif isinstance(parsed, dict):
        raw_groups = parsed.get("groups")
        if not isinstance(raw_groups, list):
            raise ValueError(
                "EMBEDDING_BACKEND_WEIGHTS object must contain a 'groups' list"
            )
        root = parsed
    else:
        raise ValueError(
            "EMBEDDING_BACKEND_WEIGHTS must be a JSON list of groups or an object with 'groups'"
        )

    if not raw_groups:
        raise ValueError("EMBEDDING_BACKEND_WEIGHTS must define at least one group")

    default_port_offset = _parse_int(
        environ.get(EMBEDDING_RPC_PORT_OFFSET_ENV, root.get("port_offset")),
        DEFAULT_EMBEDDING_RPC_PORT_OFFSET,
        min_value=0,
    )
    strategy = str(
        environ.get(EMBEDDING_LB_STRATEGY_ENV)
        or root.get("strategy")
        or DEFAULT_LB_STRATEGY
    ).strip()
    if strategy not in VALID_LB_STRATEGIES:
        raise ValueError(
            f"Unsupported embedding LB strategy {strategy!r}; "
            f"expected one of {sorted(VALID_LB_STRATEGIES)}"
        )

    retry_count = _parse_int(
        environ.get(EMBEDDING_ROUTE_RETRY_COUNT_ENV, root.get("retry_count")),
        DEFAULT_RETRY_COUNT,
        min_value=0,
    )
    timeout_ms = _parse_int(
        environ.get(EMBEDDING_ROUTE_TIMEOUT_MS_ENV, root.get("timeout_ms")),
        DEFAULT_TIMEOUT_MS,
        min_value=0,
    )
    unhealthy_cooldown_s = _parse_float(
        environ.get(
            EMBEDDING_UNHEALTHY_COOLDOWN_S_ENV, root.get("unhealthy_cooldown_s")
        ),
        DEFAULT_UNHEALTHY_COOLDOWN_S,
        min_value=0.0,
    )
    host_refresh_interval_s = _parse_float(
        environ.get(
            EMBEDDING_HOST_REFRESH_INTERVAL_S_ENV,
            root.get("host_refresh_interval_s"),
        ),
        DEFAULT_HOST_REFRESH_INTERVAL_S,
        min_value=0.0,
    )
    default_use_local = _parse_bool(root.get("use_local"), default=False)
    default_weight_mode = str(root.get("weight_mode") or "per_host").strip()
    if default_weight_mode not in VALID_WEIGHT_MODES:
        raise ValueError(
            f"Unsupported weight_mode {default_weight_mode!r}; "
            f"expected one of {sorted(VALID_WEIGHT_MODES)}"
        )

    groups: List[EmbeddingBackendGroupConfig] = []
    for idx, item in enumerate(raw_groups):
        if not isinstance(item, dict):
            raise ValueError(f"Group entry at index {idx} must be a JSON object")
        domain = str(item.get("domain") or "").strip()
        if not domain:
            raise ValueError(f"Group entry at index {idx} is missing 'domain'")
        name = str(item.get("name") or domain).strip()
        weight = _parse_float(item.get("weight"), 1.0)
        if weight <= 0:
            raise ValueError(f"Group {name!r} weight must be > 0, got {weight}")
        weight_mode = str(item.get("weight_mode") or default_weight_mode).strip()
        if weight_mode not in VALID_WEIGHT_MODES:
            raise ValueError(
                f"Group {name!r} has unsupported weight_mode {weight_mode!r}; "
                f"expected one of {sorted(VALID_WEIGHT_MODES)}"
            )
        port_offset = _parse_int(
            item.get("port_offset"), default_port_offset, min_value=0
        )
        use_local = _parse_bool(item.get("use_local"), default=default_use_local)
        groups.append(
            EmbeddingBackendGroupConfig(
                name=name,
                domain=domain,
                weight=weight,
                weight_mode=weight_mode,
                port_offset=port_offset,
                use_local=use_local,
            )
        )

    return EmbeddingRouterConfig(
        groups=tuple(groups),
        strategy=strategy,
        port_offset=default_port_offset,
        retry_count=retry_count,
        timeout_ms=timeout_ms,
        unhealthy_cooldown_s=unhealthy_cooldown_s,
        host_refresh_interval_s=host_refresh_interval_s,
        use_local=default_use_local,
    )


class EmbeddingRouter:
    """Weighted remote backend router for EmbeddingRpcService."""

    def __init__(
        self,
        config: EmbeddingRouterConfig,
        providers: Optional[Dict[str, HostPortProvider]] = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        rng: Optional[random.Random] = None,
        background_refresh: Optional[bool] = None,
    ) -> None:
        self.config = config
        self._clock = clock
        self._rng = rng or random.Random()
        self._lock = threading.Lock()
        self._providers: List[Tuple[EmbeddingBackendGroupConfig, HostPortProvider]] = []
        for group in config.groups:
            if providers and group.name in providers:
                provider = providers[group.name]
            elif providers and group.domain in providers:
                provider = providers[group.domain]
            else:
                provider = _make_vip_provider(group.domain, group.use_local)
            self._providers.append((group, provider))

        self._cached_targets: List[BackendTarget] = []
        self._last_refresh_at: float = -1e18
        self._inflight: Dict[str, int] = {}
        self._cooldown_until: Dict[str, float] = {}
        self._swrr_current: Dict[str, float] = {}

        if background_refresh is None:
            has_dynamic_vip = any(not g.use_local for g in config.groups)
            self._background_refresh = (
                providers is None
                and clock is time.monotonic
                and config.host_refresh_interval_s > 0
                and has_dynamic_vip
            )
        else:
            self._background_refresh = bool(background_refresh)

        self._stop_event = threading.Event()
        self._refresh_wakeup = threading.Event()
        self._initial_refresh_done = threading.Event()
        self._refresh_thread: Optional[threading.Thread] = None

        if self._background_refresh:
            self._refresh_thread = threading.Thread(
                target=self._refresh_loop,
                name="embedding-router-refresh",
                daemon=True,
            )
            self._refresh_thread.start()

        logging.info(
            "Initialized EmbeddingRouter: strategy=%s groups=%d retry=%d "
            "timeout_ms=%d cooldown_s=%.1f refresh_s=%.1f bg_refresh=%s",
            config.strategy,
            len(config.groups),
            config.retry_count,
            config.timeout_ms,
            config.unhealthy_cooldown_s,
            config.host_refresh_interval_s,
            self._background_refresh,
        )

    @classmethod
    def from_env(
        cls,
        env: Optional[Dict[str, str]] = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        rng: Optional[random.Random] = None,
        background_refresh: Optional[bool] = None,
    ) -> Optional["EmbeddingRouter"]:
        environ = os.environ if env is None else env
        raw_json = (environ.get(EMBEDDING_BACKEND_WEIGHTS_ENV) or "").strip()
        if not raw_json:
            return None
        config = parse_embedding_router_config(raw_json, env=environ)
        return cls(
            config,
            clock=clock,
            rng=rng,
            background_refresh=background_refresh,
        )

    @classmethod
    def from_host_service(
        cls,
        host_service: Any,
        env: Optional[Dict[str, str]] = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        rng: Optional[random.Random] = None,
        background_refresh: Optional[bool] = None,
    ) -> Optional["EmbeddingRouter"]:
        """Fallback single-group router backed by HostService PDFUSION VIP."""
        if host_service is None:
            return None
        from rtp_llm.config.generate_config import RoleType as GenerateRoleType

        role_vip_map = getattr(host_service, "role_vip_map", None) or {}
        pdfusion_vip = role_vip_map.get(GenerateRoleType.PDFUSION)
        if pdfusion_vip is None or not getattr(pdfusion_vip, "domain", ""):
            return None

        environ = os.environ if env is None else env
        port_offset = _parse_int(
            environ.get(EMBEDDING_RPC_PORT_OFFSET_ENV),
            DEFAULT_EMBEDDING_RPC_PORT_OFFSET,
            min_value=0,
        )
        strategy = str(
            environ.get(EMBEDDING_LB_STRATEGY_ENV) or DEFAULT_LB_STRATEGY
        ).strip()
        if strategy not in VALID_LB_STRATEGIES:
            raise ValueError(
                f"Unsupported embedding LB strategy {strategy!r}; "
                f"expected one of {sorted(VALID_LB_STRATEGIES)}"
            )
        retry_count = _parse_int(
            environ.get(EMBEDDING_ROUTE_RETRY_COUNT_ENV),
            DEFAULT_RETRY_COUNT,
            min_value=0,
        )
        timeout_ms = _parse_int(
            environ.get(EMBEDDING_ROUTE_TIMEOUT_MS_ENV),
            DEFAULT_TIMEOUT_MS,
            min_value=0,
        )
        unhealthy_cooldown_s = _parse_float(
            environ.get(EMBEDDING_UNHEALTHY_COOLDOWN_S_ENV),
            DEFAULT_UNHEALTHY_COOLDOWN_S,
            min_value=0.0,
        )
        host_refresh_interval_s = _parse_float(
            environ.get(EMBEDDING_HOST_REFRESH_INTERVAL_S_ENV),
            DEFAULT_HOST_REFRESH_INTERVAL_S,
            min_value=0.0,
        )

        group = EmbeddingBackendGroupConfig(
            name="pdfusion",
            domain=pdfusion_vip.domain,
            weight=1.0,
            weight_mode="per_host",
            port_offset=port_offset,
            use_local=bool(getattr(pdfusion_vip, "use_local", False)),
        )
        config = EmbeddingRouterConfig(
            groups=(group,),
            strategy=strategy,
            port_offset=port_offset,
            retry_count=retry_count,
            timeout_ms=timeout_ms,
            unhealthy_cooldown_s=unhealthy_cooldown_s,
            host_refresh_interval_s=host_refresh_interval_s,
            use_local=group.use_local,
        )

        def _provider(refresh: bool = False) -> List[Tuple[str, int]]:
            return [(h.ip, int(h.port)) for h in pdfusion_vip.get_hosts(refresh=refresh)]

        use_bg = (
            background_refresh
            if background_refresh is not None
            else (
                not group.use_local
                and host_refresh_interval_s > 0
                and clock is time.monotonic
            )
        )
        return cls(
            config,
            providers={"pdfusion": _provider},
            clock=clock,
            rng=rng,
            background_refresh=use_bg,
        )

    @property
    def retry_count(self) -> int:
        return self.config.retry_count

    @property
    def timeout_seconds(self) -> Optional[float]:
        if self.config.timeout_ms <= 0:
            return None
        return self.config.timeout_ms / 1000.0

    def _discover_targets(self, *, refresh: bool) -> List[BackendTarget]:
        targets: List[BackendTarget] = []
        seen_addresses: Set[str] = set()
        for group, provider in self._providers:
            try:
                raw_hosts = list(provider(refresh))
            except Exception as exc:
                logging.warning(
                    "EmbeddingRouter failed to discover hosts for group=%s domain=%s: %s",
                    group.name,
                    group.domain,
                    exc,
                )
                continue
            if not raw_hosts:
                continue

            unique_hosts: List[Tuple[str, int]] = []
            group_seen: Set[str] = set()
            for ip, http_port in raw_hosts:
                rpc_addr = f"{ip}:{int(http_port) + group.port_offset}"
                if rpc_addr in seen_addresses or rpc_addr in group_seen:
                    continue
                group_seen.add(rpc_addr)
                unique_hosts.append((ip, int(http_port)))

            if not unique_hosts:
                continue

            if group.weight_mode == "group":
                per_host_weight = group.weight / len(unique_hosts)
            else:
                per_host_weight = group.weight

            for ip, http_port in unique_hosts:
                rpc_addr = f"{ip}:{http_port + group.port_offset}"
                seen_addresses.add(rpc_addr)
                targets.append(
                    BackendTarget(
                        address=rpc_addr,
                        group=group.name,
                        weight=per_host_weight,
                        http_address=f"{ip}:{http_port}",
                    )
                )
        return targets

    def close(self) -> None:
        if not self._background_refresh:
            return
        self._stop_event.set()
        self._refresh_wakeup.set()
        thread = self._refresh_thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=2.0)

    def _refresh_once(self, *, force: bool = True) -> List[BackendTarget]:
        discovered = self._discover_targets(refresh=force)
        now = self._clock()
        with self._lock:
            if discovered or force:
                self._cached_targets = discovered
                self._last_refresh_at = now
                active_addrs = {t.address for t in discovered}
                for stale in list(self._swrr_current.keys()):
                    if stale not in active_addrs:
                        self._swrr_current.pop(stale, None)
            elif not self._cached_targets:
                self._last_refresh_at = now
            return list(self._cached_targets)

    def _refresh_loop(self) -> None:
        try:
            self._refresh_once(force=True)
        except Exception as exc:
            logging.warning("EmbeddingRouter initial background refresh failed: %s", exc)
        finally:
            self._initial_refresh_done.set()

        interval = max(0.05, float(self.config.host_refresh_interval_s))
        min_gap = min(1.0, interval)
        while not self._stop_event.is_set():
            self._refresh_wakeup.wait(timeout=interval)
            if self._stop_event.is_set():
                break
            self._refresh_wakeup.clear()
            elapsed = self._clock() - self._last_refresh_at
            if elapsed < min_gap:
                if self._stop_event.wait(timeout=min_gap - elapsed):
                    break
            try:
                self._refresh_once(force=True)
            except Exception as exc:
                logging.warning("EmbeddingRouter background refresh failed: %s", exc)

    def get_targets(self, *, refresh: bool = False) -> List[BackendTarget]:
        if self._background_refresh:
            with self._lock:
                if self._cached_targets or self._initial_refresh_done.is_set():
                    if refresh and not self._cached_targets:
                        self._refresh_wakeup.set()
                    return list(self._cached_targets)
            # Cold start only: wait briefly for the initial background discovery.
            self._initial_refresh_done.wait(
                timeout=min(2.0, max(0.2, self.config.host_refresh_interval_s))
            )
            with self._lock:
                return list(self._cached_targets)

        now = self._clock()
        with self._lock:
            need_refresh = (
                refresh
                or not self._cached_targets
                or (now - self._last_refresh_at) >= self.config.host_refresh_interval_s
            )
            if not need_refresh:
                return list(self._cached_targets)

        return self._refresh_once(force=refresh)

    def has_available_host(self, *, refresh: bool = False) -> bool:
        return bool(self.get_targets(refresh=refresh))

    def _select_swrr_locked(self, candidates: Sequence[BackendTarget]) -> BackendTarget:
        total_weight = 0.0
        best: Optional[BackendTarget] = None
        best_score = -float("inf")
        for target in candidates:
            score = self._swrr_current.get(target.address, 0.0) + target.weight
            self._swrr_current[target.address] = score
            total_weight += target.weight
            if score > best_score:
                best_score = score
                best = target
        assert best is not None
        self._swrr_current[best.address] -= total_weight
        return best

    def _select_candidate_locked(
        self, candidates: Sequence[BackendTarget]
    ) -> BackendTarget:
        if len(candidates) == 1:
            return candidates[0]

        strategy = self.config.strategy
        if strategy == "weighted_random":
            weights = [target.weight for target in candidates]
            return self._rng.choices(candidates, weights=weights, k=1)[0]
        if strategy == "weighted_round_robin":
            return self._select_swrr_locked(candidates)

        # Default: weighted_least_inflight.
        # Compute normalized load = inflight / weight; break ties (including the
        # idle inflight==0 regime) with Smooth Weighted Round-Robin so traffic
        # matches exact weight ratios at low QPS and sheds slow/busy nodes at peak.
        min_load = float("inf")
        scored: List[Tuple[float, BackendTarget]] = []
        for target in candidates:
            load = self._inflight.get(target.address, 0) / target.weight
            scored.append((load, target))
            if load < min_load:
                min_load = load

        tied = [target for load, target in scored if load <= min_load + 1e-9]
        if len(tied) == 1:
            return tied[0]
        return self._select_swrr_locked(tied)

    def acquire(
        self,
        *,
        exclude: Optional[Iterable[str]] = None,
        refresh: bool = False,
    ) -> Optional[BackendTarget]:
        targets = self.get_targets(refresh=refresh)
        if not targets and not refresh:
            if self._background_refresh:
                self._refresh_wakeup.set()
            else:
                targets = self.get_targets(refresh=True)
        if not targets:
            return None

        excluded = set(exclude) if exclude else set()
        now = self._clock()
        with self._lock:
            eligible = [t for t in targets if t.address not in excluded]
            if not eligible:
                return None

            healthy = [
                t for t in eligible if self._cooldown_until.get(t.address, 0.0) <= now
            ]
            if healthy:
                pool = healthy
            else:
                # All eligible backends are currently in cooldown; fall back to
                # the least-recently-failed candidates rather than hard-failing.
                pool = eligible
                logging.warning(
                    "EmbeddingRouter all %d eligible backends in cooldown; "
                    "falling back to cooling pool",
                    len(eligible),
                )

            chosen = self._select_candidate_locked(pool)
            self._inflight[chosen.address] = self._inflight.get(chosen.address, 0) + 1
            return chosen

    def release(
        self,
        target: BackendTarget,
        *,
        success: bool = True,
        transient_error: bool = False,
    ) -> None:
        now = self._clock()
        with self._lock:
            cur = self._inflight.get(target.address, 0)
            if cur <= 1:
                self._inflight.pop(target.address, None)
            else:
                self._inflight[target.address] = cur - 1

            if success:
                self._cooldown_until.pop(target.address, None)
            elif transient_error and self.config.unhealthy_cooldown_s > 0:
                self._cooldown_until[target.address] = (
                    now + self.config.unhealthy_cooldown_s
                )
                logging.warning(
                    "EmbeddingRouter marked backend %s (group=%s) unhealthy for %.1fs",
                    target.address,
                    target.group,
                    self.config.unhealthy_cooldown_s,
                )

    def get_stats(self) -> Dict[str, Any]:
        now = self._clock()
        with self._lock:
            return {
                "strategy": self.config.strategy,
                "targets": [
                    {
                        "address": t.address,
                        "group": t.group,
                        "weight": t.weight,
                        "inflight": self._inflight.get(t.address, 0),
                        "healthy": self._cooldown_until.get(t.address, 0.0) <= now,
                    }
                    for t in self._cached_targets
                ],
            }
