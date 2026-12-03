import asyncio
import json
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from rtp_llm.embedding.embedding_router import (
    EMBEDDING_BACKEND_WEIGHTS_ENV,
    EMBEDDING_LB_STRATEGY_ENV,
    EMBEDDING_ROUTE_RETRY_COUNT_ENV,
    EMBEDDING_ROUTE_TIMEOUT_MS_ENV,
    EMBEDDING_RPC_PORT_OFFSET_ENV,
    EMBEDDING_UNHEALTHY_COOLDOWN_S_ENV,
    EmbeddingRouter,
    parse_embedding_router_config,
)


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestParseEmbeddingRouterConfig(unittest.TestCase):
    def test_parse_simple_list_defaults(self):
        raw = json.dumps(
            [
                {"name": "ea119", "domain": "vip.ea119", "weight": 1.28},
                {"name": "ea120", "domain": "vip.ea120", "weight": 1.0},
            ]
        )
        cfg = parse_embedding_router_config(raw, env={})
        self.assertEqual(cfg.strategy, "weighted_least_inflight")
        self.assertEqual(cfg.port_offset, 7)
        self.assertEqual(cfg.retry_count, 1)
        self.assertEqual(cfg.timeout_ms, 0)
        self.assertEqual(cfg.unhealthy_cooldown_s, 5.0)
        self.assertEqual(len(cfg.groups), 2)
        self.assertEqual(cfg.groups[0].weight_mode, "per_host")
        self.assertEqual(cfg.groups[0].port_offset, 7)

    def test_parse_object_and_env_overrides(self):
        raw = json.dumps(
            {
                "strategy": "weighted_round_robin",
                "port_offset": 7,
                "retry_count": 2,
                "timeout_ms": 3000,
                "unhealthy_cooldown_s": 10.0,
                "weight_mode": "group",
                "use_local": True,
                "groups": [
                    {"name": "g1", "domain": "10.0.0.1:20000", "weight": 12.8},
                    {
                        "name": "g2",
                        "domain": "10.0.0.2:30000",
                        "weight": 7.0,
                        "port_offset": 0,
                        "weight_mode": "per_host",
                    },
                ],
            }
        )
        env = {
            EMBEDDING_LB_STRATEGY_ENV: "weighted_least_inflight",
            EMBEDDING_RPC_PORT_OFFSET_ENV: "9",
            EMBEDDING_ROUTE_RETRY_COUNT_ENV: "3",
            EMBEDDING_ROUTE_TIMEOUT_MS_ENV: "4500",
            EMBEDDING_UNHEALTHY_COOLDOWN_S_ENV: "12.5",
        }
        cfg = parse_embedding_router_config(raw, env=env)
        self.assertEqual(cfg.strategy, "weighted_least_inflight")
        self.assertEqual(cfg.port_offset, 9)
        self.assertEqual(cfg.retry_count, 3)
        self.assertEqual(cfg.timeout_ms, 4500)
        self.assertEqual(cfg.unhealthy_cooldown_s, 12.5)
        self.assertEqual(cfg.groups[0].port_offset, 9)
        self.assertEqual(cfg.groups[0].weight_mode, "group")
        self.assertTrue(cfg.groups[0].use_local)
        self.assertEqual(cfg.groups[1].port_offset, 0)
        self.assertEqual(cfg.groups[1].weight_mode, "per_host")

    def test_parse_validation_errors(self):
        with self.assertRaises(ValueError):
            parse_embedding_router_config("[]", env={})
        with self.assertRaises(ValueError):
            parse_embedding_router_config(
                json.dumps([{"name": "bad", "domain": "d", "weight": 0}]), env={}
            )
        with self.assertRaises(ValueError):
            parse_embedding_router_config(
                json.dumps([{"name": "bad", "weight": 1.0}]), env={}
            )
        with self.assertRaises(ValueError):
            parse_embedding_router_config(
                json.dumps({"strategy": "unknown", "groups": [{"domain": "d"}]}),
                env={},
            )
        with self.assertRaises(ValueError):
            parse_embedding_router_config(
                json.dumps(
                    [{"domain": "d", "weight": 1.0, "weight_mode": "invalid"}]
                ),
                env={},
            )


class TestEmbeddingRouterSelection(unittest.TestCase):
    def test_heterogeneous_per_host_ratio_matches_na175_topology(self):
        # na175: MI308X(4 * 2.35 = 9.4), ZW810E(7 * 1.28 = 8.96),
        #        ZW810E_SKU(2 * 1.28 = 2.56), ZW610(2 * 1.00 = 2.0)
        # total = 22.92 -> shares: 41.01%, 39.09%, 11.17%, 8.73%
        raw = json.dumps(
            {
                "strategy": "weighted_least_inflight",
                "use_local": True,
                "groups": [
                    {
                        "name": "mi308x",
                        "domain": ",".join(f"10.1.0.{i}:30050" for i in range(1, 5)),
                        "weight": 2.35,
                    },
                    {
                        "name": "zw810e",
                        "domain": ",".join(f"10.2.0.{i}:25560" for i in range(1, 8)),
                        "weight": 1.28,
                    },
                    {
                        "name": "zw810e_sku",
                        "domain": ",".join(f"10.3.0.{i}:20810" for i in range(1, 3)),
                        "weight": 1.28,
                    },
                    {
                        "name": "zw610",
                        "domain": ",".join(f"10.4.0.{i}:25090" for i in range(1, 3)),
                        "weight": 1.00,
                    },
                ],
            }
        )
        router = EmbeddingRouter(parse_embedding_router_config(raw, env={}))

        counts = Counter()
        total_requests = 2292
        for _ in range(total_requests):
            target = router.acquire()
            self.assertIsNotNone(target)
            assert target is not None
            counts[target.group] += 1
            router.release(target, success=True)

        self.assertAlmostEqual(counts["mi308x"] / total_requests, 9.4 / 22.92, delta=0.01)
        self.assertAlmostEqual(
            counts["zw810e"] / total_requests, 8.96 / 22.92, delta=0.01
        )
        self.assertAlmostEqual(
            counts["zw810e_sku"] / total_requests, 2.56 / 22.92, delta=0.01
        )
        self.assertAlmostEqual(counts["zw610"] / total_requests, 2.0 / 22.92, delta=0.01)

    def test_port_offset_applied_to_rpc_address(self):
        raw = json.dumps(
            [
                {
                    "name": "ea120",
                    "domain": "11.0.0.1:29660,11.0.0.2:29660",
                    "weight": 1.0,
                    "use_local": True,
                }
            ]
        )
        router = EmbeddingRouter(parse_embedding_router_config(raw, env={}))
        targets = router.get_targets()
        self.assertEqual(
            {t.address for t in targets}, {"11.0.0.1:29667", "11.0.0.2:29667"}
        )

    def test_group_weight_mode_splits_across_hosts(self):
        raw = json.dumps(
            {
                "strategy": "weighted_round_robin",
                "weight_mode": "group",
                "use_local": True,
                "groups": [
                    {
                        "name": "g1",
                        "domain": "10.0.0.1:20000,10.0.0.2:20000",
                        "weight": 6.0,
                    },
                    {"name": "g2", "domain": "10.0.1.1:20000", "weight": 4.0},
                ],
            }
        )
        router = EmbeddingRouter(parse_embedding_router_config(raw, env={}))
        counts = Counter()
        for _ in range(1000):
            target = router.acquire()
            assert target is not None
            counts[target.group] += 1
            router.release(target, success=True)
        self.assertAlmostEqual(counts["g1"] / 1000, 0.6, delta=0.01)
        self.assertAlmostEqual(counts["g2"] / 1000, 0.4, delta=0.01)

    def test_per_host_mode_adapts_when_group_scales_down(self):
        clock = FakeClock()
        hosts_a = [("10.0.0.1", 20000), ("10.0.0.2", 20000), ("10.0.0.3", 20000), ("10.0.0.4", 20000)]
        hosts_b = [("10.0.1.1", 20000), ("10.0.1.2", 20000)]

        cfg = parse_embedding_router_config(
            json.dumps(
                {
                    "host_refresh_interval_s": 5.0,
                    "groups": [
                        {"name": "a", "domain": "vip.a", "weight": 1.0},
                        {"name": "b", "domain": "vip.b", "weight": 1.0},
                    ],
                }
            ),
            env={},
        )
        router = EmbeddingRouter(
            cfg,
            providers={"a": lambda refresh=False: hosts_a, "b": lambda refresh=False: hosts_b},
            clock=clock,
        )

        # Initially 4:2 => 2/3 vs 1/3
        c1 = Counter()
        for _ in range(300):
            t = router.acquire()
            assert t is not None
            c1[t.group] += 1
            router.release(t, success=True)
        self.assertAlmostEqual(c1["a"] / 300, 4 / 6, delta=0.02)

        # Drop 2 hosts from group a -> now 2:2 => 50/50
        hosts_a[:] = hosts_a[:2]
        clock.advance(6.0)
        c2 = Counter()
        for _ in range(300):
            t = router.acquire()
            assert t is not None
            c2[t.group] += 1
            router.release(t, success=True)
        self.assertAlmostEqual(c2["a"] / 300, 0.5, delta=0.02)

    def test_weighted_least_inflight_sheds_busy_host(self):
        raw = json.dumps(
            {
                "strategy": "weighted_least_inflight",
                "use_local": True,
                "groups": [
                    {"name": "fast", "domain": "10.0.0.1:20000", "weight": 2.0},
                    {"name": "slow", "domain": "10.0.0.2:20000", "weight": 1.0},
                ],
            }
        )
        router = EmbeddingRouter(parse_embedding_router_config(raw, env={}))

        # Hold 6 concurrent requests without releasing: fast should take 4, slow 2.
        held = [router.acquire() for _ in range(6)]
        counts = Counter(t.group for t in held if t is not None)
        self.assertEqual(counts["fast"], 4)
        self.assertEqual(counts["slow"], 2)
        for t in held:
            assert t is not None
            router.release(t, success=True)

    def test_cooldown_circuit_breaker_and_recovery(self):
        clock = FakeClock()
        raw = json.dumps(
            {
                "unhealthy_cooldown_s": 5.0,
                "use_local": True,
                "groups": [
                    {"name": "g1", "domain": "10.0.0.1:20000", "weight": 1.0},
                    {"name": "g2", "domain": "10.0.0.2:20000", "weight": 1.0},
                ],
            }
        )
        router = EmbeddingRouter(
            parse_embedding_router_config(raw, env={}), clock=clock
        )

        # Mark 10.0.0.1:20007 unhealthy
        t1 = router.acquire(exclude={"10.0.0.2:20007"})
        assert t1 is not None
        self.assertEqual(t1.address, "10.0.0.1:20007")
        router.release(t1, success=False, transient_error=True)

        # All requests during cooldown go to 10.0.0.2:20007
        for _ in range(10):
            t = router.acquire()
            assert t is not None
            self.assertEqual(t.address, "10.0.0.2:20007")
            router.release(t, success=True)

        # Mark 10.0.0.2:20007 unhealthy too -> fallback still returns a host
        t2 = router.acquire()
        assert t2 is not None
        router.release(t2, success=False, transient_error=True)
        fallback = router.acquire()
        self.assertIsNotNone(fallback)
        assert fallback is not None
        router.release(fallback, success=False, transient_error=True)

        # Advance past cooldown -> both hosts eligible again
        clock.advance(6.0)
        seen = set()
        for _ in range(10):
            t = router.acquire()
            assert t is not None
            seen.add(t.address)
            router.release(t, success=True)
        self.assertEqual(seen, {"10.0.0.1:20007", "10.0.0.2:20007"})

    def test_from_env_none_when_unset(self):
        self.assertIsNone(EmbeddingRouter.from_env(env={}))
        router = EmbeddingRouter.from_env(
            env={
                EMBEDDING_BACKEND_WEIGHTS_ENV: json.dumps(
                    [{"domain": "10.0.0.1:20000", "weight": 1.0, "use_local": True}]
                )
            }
        )
        self.assertIsNotNone(router)
        assert router is not None
        self.assertTrue(router.has_available_host())

    def test_background_refresh_never_blocks_acquire_or_health(self):
        import threading
        import time

        slow_entered = threading.Event()
        slow_release = threading.Event()
        calls = {"slow": 0}

        def fast_provider(refresh=False):
            return [("10.0.0.1", 20000)]

        def slow_empty_provider(refresh=False):
            calls["slow"] += 1
            if calls["slow"] >= 2:
                slow_entered.set()
                slow_release.wait(timeout=2.0)
            return []

        raw = json.dumps(
            {
                "host_refresh_interval_s": 0.05,
                "groups": [
                    {"name": "fast", "domain": "vip.fast", "weight": 2.35},
                    {"name": "empty", "domain": "vip.empty", "weight": 1.0},
                ],
            }
        )
        router = EmbeddingRouter(
            parse_embedding_router_config(raw, env={}),
            providers={"fast": fast_provider, "empty": slow_empty_provider},
            background_refresh=True,
        )
        try:
            self.assertTrue(slow_entered.wait(timeout=2.0))
            t0 = time.monotonic()
            self.assertTrue(router.has_available_host(refresh=True))
            target = router.acquire(refresh=True)
            elapsed = time.monotonic() - t0
            self.assertIsNotNone(target)
            assert target is not None
            self.assertEqual(target.address, "10.0.0.1:20007")
            self.assertLess(elapsed, 0.1)
            router.release(target, success=True)
        finally:
            slow_release.set()
            router.close()

    def test_background_refresh_updates_hosts_asynchronously(self):
        import time

        hosts_a = [("10.0.0.1", 20000)]
        hosts_b = []

        raw = json.dumps(
            {
                "host_refresh_interval_s": 0.05,
                "groups": [
                    {"name": "a", "domain": "vip.a", "weight": 1.0},
                    {"name": "b", "domain": "vip.b", "weight": 2.0},
                ],
            }
        )
        router = EmbeddingRouter(
            parse_embedding_router_config(raw, env={}),
            providers={
                "a": lambda refresh=False: list(hosts_a),
                "b": lambda refresh=False: list(hosts_b),
            },
            background_refresh=True,
        )
        try:
            self.assertEqual([t.address for t in router.get_targets()], ["10.0.0.1:20007"])
            hosts_b.append(("10.0.0.2", 30000))
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                addrs = [t.address for t in router.get_targets()]
                if len(addrs) == 2:
                    break
                time.sleep(0.02)
            self.assertEqual(
                [t.address for t in router.get_targets()],
                ["10.0.0.1:20007", "10.0.0.2:30007"],
            )
        finally:
            router.close()
            assert router._refresh_thread is not None
            self.assertFalse(router._refresh_thread.is_alive())


class TestEmbeddingEndpointRemoteRouting(unittest.IsolatedAsyncioTestCase):
    async def test_generate_embeddings_grpc_retries_on_unavailable(self):
        try:
            import grpc
            import torch
            from rtp_llm.embedding.embedding_endpoint import EmbeddingEndpoint
        except ImportError:
            self.skipTest("grpc/torch not installed in local test environment")

        class FakeRpcError(grpc.RpcError):
            def __init__(self, code, details="boom"):
                super().__init__()
                self._code = code
                self._details = details

            def code(self):
                return self._code

            def details(self):
                return self._details

        clock = FakeClock()
        cfg = parse_embedding_router_config(
            json.dumps(
                {
                    "retry_count": 1,
                    "timeout_ms": 2000,
                    "unhealthy_cooldown_s": 5.0,
                    "use_local": True,
                    "groups": [
                        {"name": "g1", "domain": "10.0.0.1:20000", "weight": 10.0},
                        {"name": "g2", "domain": "10.0.0.2:20000", "weight": 1.0},
                    ],
                }
            ),
            env={},
        )
        router = EmbeddingRouter(cfg, clock=clock)

        endpoint = object.__new__(EmbeddingEndpoint)
        endpoint.address = "localhost:9999"
        endpoint.host_service = None
        endpoint._router = router

        called_addrs = []
        fake_response = SimpleNamespace(output_is_tensor=True, output_t=MagicMock())

        async def fake_invoke(address, request, timeout=None):
            called_addrs.append((address, timeout))
            if address == "10.0.0.1:20007":
                raise FakeRpcError(grpc.StatusCode.UNAVAILABLE, "conn refused")
            return fake_response

        endpoint._invoke_embedding_rpc = fake_invoke
        fake_input = SimpleNamespace(
            token_ids=torch.tensor([1, 2]),
            token_type_ids=torch.tensor([0, 0]),
            input_lengths=torch.tensor([2]),
            multimodal_inputs=[],
            input_length=2,
        )
        fake_output = SimpleNamespace(outputs=None, input_length=0)

        with patch(
            "rtp_llm.embedding.embedding_endpoint.tensor_pb_to_torch",
            return_value=torch.tensor([[0.5, 0.5]]),
        ):
            res = await endpoint.generate_embeddings_grpc(fake_input, fake_output)

        self.assertEqual(len(called_addrs), 2)
        self.assertEqual(called_addrs[0], ("10.0.0.1:20007", 2.0))
        self.assertEqual(called_addrs[1], ("10.0.0.2:20007", 2.0))
        self.assertIsNotNone(res)
        # First host should now be in cooldown
        stats = {t["address"]: t for t in router.get_stats()["targets"]}
        self.assertFalse(stats["10.0.0.1:20007"]["healthy"])
        self.assertTrue(stats["10.0.0.2:20007"]["healthy"])


if __name__ == "__main__":
    unittest.main()
