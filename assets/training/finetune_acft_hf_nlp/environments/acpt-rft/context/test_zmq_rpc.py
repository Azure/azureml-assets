# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Tests for authenticated rollout RPC behavior without GPU dependencies."""

import ast
import asyncio
import math
import pickle
from pathlib import Path
from queue import Queue
import runpy
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Optional
import unittest
from unittest.mock import Mock, patch

import zmq
import zmq.asyncio

from zmq_auth import sign_message, verify_message


def _load_method(filename, class_name, method_name, namespace):
    source = Path(__file__).with_name(filename).read_text(encoding="utf-8")
    cls = next(
        node for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    method = next(
        node for node in cls.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == method_name
    )
    scope = dict(namespace)
    exec(compile(ast.Module(body=[method], type_ignores=[]), filename, "exec"), scope)
    return scope[method_name]


class _Socket:
    def __init__(self, response=None):
        self.response = response
        self.sent = None

    def send_multipart(self, frames, flags):
        self.sent = frames

    def recv_multipart(self):
        if self.response is None:
            raise AssertionError("an unready socket was read")
        return self.response


class _Poller:
    def __init__(self):
        self.sockets = []

    def register(self, socket, flags):
        self.sockets.append(socket)

    def unregister(self, socket):
        self.sockets.remove(socket)

    def poll(self, timeout=None):
        return [(socket, zmq.POLLIN) for socket in self.sockets if socket.response is not None]


class RolloutRpcTests(unittest.TestCase):
    """Exercise the real executor method with lightweight sockets."""

    @classmethod
    def setUpClass(cls):
        """Load the executor method without importing GPU dependencies."""
        cls.rpc = staticmethod(_load_method(
            "vllm_async_server",
            "ExternalZeroMQDistributedExecutor",
            "collective_rpc",
            {
                "Any": Any,
                "Callable": Callable,
                "Optional": Optional,
                "math": math,
                "pickle": pickle,
                "sign_message": sign_message,
                "time": time,
                "verify_message": verify_message,
                "zmq": zmq,
            },
        ))
        cls.worker_loop = staticmethod(_load_method(
            "vllm_rollout",
            "vLLMAsyncRollout",
            "_loop_forever",
            {
                "logger": Mock(),
                "pickle": pickle,
                "sign_message": sign_message,
                "verify_message": verify_message,
            },
        ))

    def executor(self, sockets, keys):
        """Create the executor state used by the RPC method."""
        return SimpleNamespace(
            rpc_lock=threading.Lock(),
            _closed=False,
            _rpc_failure=None,
            sockets=sockets,
            keys=keys,
            frame_sizes=[32] * len(sockets),
            sequences=[0] * len(sockets),
        )

    def test_worker_failure_is_raised(self):
        """A failed state-changing RPC cannot be reported as success."""
        key = b"k" * 32
        response = sign_message(key, 0, pickle.dumps((False, RuntimeError("adapter failed"))), "response")
        executor = self.executor([_Socket(response)], [key])
        with patch.object(zmq, "Poller", _Poller):
            with self.assertRaisesRegex(RuntimeError, "adapter failed"):
                self.rpc(executor, "add_lora")
        self.assertTrue(executor._closed)

    def test_nonblocking_failure_is_returned_in_futures(self):
        """Nonblocking calls surface worker errors through the expected future."""
        key = b"k" * 32
        response = sign_message(key, 0, pickle.dumps((False, RuntimeError("worker failed"))), "response")
        executor = self.executor([_Socket(response)], [key])
        with patch.object(zmq, "Poller", _Poller):
            future = self.rpc(executor, "execute_model", non_block=True)[0]
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                future.result()
            future = self.rpc(executor, "sample_tokens", non_block=True)[0]
            with self.assertRaisesRegex(RuntimeError, "executor is closed") as error:
                future.result()
        self.assertRegex(str(error.exception.__cause__), "worker failed")

    def test_invalid_response_does_not_wait_for_other_workers(self):
        """Authentication failures are checked before waiting on a stalled peer."""
        key = b"k" * 32
        invalid = sign_message(b"x" * 32, 0, pickle.dumps((True, None)), "response")
        executor = self.executor([_Socket(invalid), _Socket()], [key, key])
        with patch.object(zmq, "Poller", _Poller):
            with self.assertRaisesRegex(RuntimeError, "Invalid authenticated"):
                self.rpc(executor, "execute_model")
        self.assertTrue(executor._closed)

    def test_rpc_honors_timeout(self):
        """An RPC deadline closes the executor rather than waiting forever."""
        executor = self.executor([_Socket()], [b"k" * 32])
        with patch.object(zmq, "Poller", _Poller):
            with self.assertRaises(TimeoutError):
                self.rpc(executor, "execute_model", timeout=0)
        self.assertTrue(executor._closed)

    def test_timeout_waiting_for_lock_does_not_close_executor(self):
        """A caller timing out before sending leaves the current RPC intact."""
        executor = self.executor([_Socket()], [b"k" * 32])
        with executor.rpc_lock:
            with self.assertRaisesRegex(TimeoutError, "RPC lock"):
                self.rpc(executor, "execute_model", timeout=0)
            future = self.rpc(executor, "execute_model", timeout=0, non_block=True)[0]
            with self.assertRaisesRegex(TimeoutError, "RPC lock"):
                future.result()
        self.assertFalse(executor._closed)

    def test_large_rpc_is_split_for_each_worker(self):
        """The executor uses the worker's advertised frame size."""
        key = b"k" * 32
        sockets = [
            _Socket(sign_message(key, 0, pickle.dumps((True, result)), "response"))
            for result in ("first", "second")
        ]
        executor = self.executor(sockets, [key, key])
        executor.frame_sizes = [32, 64]
        with patch.object(zmq, "Poller", _Poller):
            self.assertEqual(self.rpc(executor, "execute_model", args=("x" * 160,)), ["first", "second"])
        for socket, frame_size in zip(sockets, executor.frame_sizes):
            self.assertGreater(len(socket.sent), 3)
            self.assertTrue(all(len(frame) <= frame_size for frame in socket.sent))
            message = verify_message(key, 0, socket.sent, "request")
            self.assertEqual(pickle.loads(message), ("execute_model", ("x" * 160,), {}))

    def test_existing_worker_patch_is_upgraded_idempotently(self):
        """Previously patched workers forward the caller IP after an upgrade."""
        patch_script = runpy.run_path(str(Path(__file__).with_name("verl_rft_compat_patches")))
        updated = patch_script["_VERL_ASYNC_NEW"]
        previous = updated.replace(
            patch_script["_VERL_ZMQ_FORWARDER_NEW"],
            patch_script["_VERL_ZMQ_FORWARDER_OLD"],
        )
        upgrade = patch_script["_upgrade_zmq_forwarder"]
        self.assertNotEqual(previous, updated)
        self.assertEqual(upgrade(previous, "fsdp_workers.py"), updated)
        self.assertEqual(upgrade(updated, "fsdp_workers.py"), updated)

        cls = ast.parse(upgrade(previous, "fsdp_workers.py")).body[0]
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                      and node.name == "get_zeromq_address")
        method.decorator_list = []
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "fsdp_workers.py", "exec"), namespace)
        worker = SimpleNamespace(rollout=SimpleNamespace(get_zeromq_address=Mock(return_value="credentials")))
        self.assertEqual(namespace["get_zeromq_address"](worker, "10.0.0.3"), "credentials")
        worker.rollout.get_zeromq_address.assert_called_once_with("10.0.0.3")

    def test_responses_preserve_worker_order(self):
        """Polling out of order does not reorder the returned worker results."""
        key = b"k" * 32
        sockets = [
            _Socket(sign_message(key, 0, pickle.dumps((True, result)), "response"))
            for result in ("first", "second")
        ]

        class ReversePoller(_Poller):
            def poll(self, timeout=None):
                return list(reversed(super().poll(timeout)))

        executor = self.executor(sockets, [key, key])
        with patch.object(zmq, "Poller", ReversePoller):
            self.assertEqual(self.rpc(executor, "execute_model"), ["first", "second"])

    def test_real_sockets_handle_large_rpc_and_worker_failure(self):
        """Real executor and worker methods exchange chunked RPCs and errors."""
        key = b"k" * 32
        ready = Queue()
        errors = []

        async def execute(method, *args, **kwargs):
            if method == "fail":
                raise ValueError("worker failed")
            return len(args[0])

        def serve():
            async def run():
                context = zmq.asyncio.Context()
                socket = context.socket(zmq.REP)
                try:
                    socket.setsockopt(zmq.MAXMSGSIZE, 64)
                    port = socket.bind_to_random_port("tcp://127.0.0.1")
                    worker = SimpleNamespace(
                        socket=socket,
                        _zmq_auth_key=key,
                        _zmq_request_sequence=0,
                        _execute_method=execute,
                    )
                    task = asyncio.create_task(self.worker_loop(worker))
                    ready.put((port, asyncio.get_running_loop(), task))
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                finally:
                    socket.close(linger=0)
                    context.term()

            try:
                with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
                    runner.run(run())
            except Exception as error:
                errors.append(error)
                ready.put(None)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        context = zmq.Context()
        client = context.socket(zmq.REQ)
        event_loop = task = None
        try:
            server = ready.get(timeout=5)
            if server is None:
                raise errors[0]
            port, event_loop, task = server
            client.connect(f"tcp://127.0.0.1:{port}")
            executor = self.executor([client], [key])
            executor.frame_sizes = [64]
            self.assertEqual(self.rpc(executor, "length", args=("x" * 256,), timeout=5), [256])
            with self.assertRaisesRegex(ValueError, "worker failed"):
                self.rpc(executor, "fail", timeout=5)
        finally:
            client.close(linger=0)
            context.term()
            if event_loop is not None:
                event_loop.call_soon_threadsafe(task.cancel)
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])

    def test_worker_signs_errors_and_keeps_serving(self):
        """A worker sends an explicit failure and can process another RPC."""
        key = b"k" * 32
        request = pickle.dumps(("method", (), {}))
        frames = [
            sign_message(key, sequence, request, "request")
            for sequence in range(3)
        ]

        class UnserializableError(Exception):
            def __reduce__(self):
                raise TypeError("cannot serialize")

        class AsyncSocket:
            def __init__(self):
                self.sent = []

            async def recv_multipart(self):
                if not frames:
                    raise asyncio.CancelledError()
                return frames.pop(0)

            async def send_multipart(self, response):
                self.sent.append(response)

        calls = []

        async def execute(method, *args, **kwargs):
            calls.append(method)
            if len(calls) == 1:
                raise RuntimeError("worker failed")
            if len(calls) == 2:
                raise UnserializableError("cannot pickle worker error")
            return "next"

        socket = AsyncSocket()
        worker = SimpleNamespace(
            socket=socket,
            _zmq_auth_key=key,
            _zmq_request_sequence=0,
            _execute_method=execute,
        )
        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(self.worker_loop(worker))
        failed = pickle.loads(verify_message(key, 0, socket.sent[0], "response"))
        fallback = pickle.loads(verify_message(key, 1, socket.sent[1], "response"))
        succeeded = pickle.loads(verify_message(key, 2, socket.sent[2], "response"))
        self.assertFalse(failed[0])
        self.assertIsInstance(failed[1], RuntimeError)
        self.assertFalse(fallback[0])
        self.assertIsInstance(fallback[1], RuntimeError)
        self.assertIn("cannot pickle worker error", str(fallback[1]))
        self.assertEqual(succeeded, (True, "next"))


if __name__ == "__main__":
    unittest.main()
