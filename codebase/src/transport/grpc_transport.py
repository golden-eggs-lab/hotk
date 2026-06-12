import logging
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import grpc

from transport.inbox import Inbox, ReceivedEnvelope
from transport import fedtopk_transport_pb2 as pb2
from transport import fedtopk_transport_pb2_grpc as pb2_grpc

logger = logging.getLogger('fedtopk')


def _now_unix_ns() -> int:
    return time.time_ns()


@dataclass(frozen=True)
class GrpcTransportConfig:
    # gRPC default message limit is 4MB; FedTopK can easily exceed that.
    max_message_bytes: int = 256 * 1024 * 1024  # 256MB
    server_threads: int = 8
    send_timeout_s: float = 30.0
    keepalive_time_ms: int = 30_000
    keepalive_timeout_ms: int = 10_000


class _TransportService(pb2_grpc.TransportServiceServicer):
    def __init__(self, inbox: Inbox, role_number: int) -> None:
        self._inbox = inbox
        self._role_number = int(role_number)

    def _decode_payload(self, env: pb2.Envelope) -> object:
        if env.codec == pb2.CODEC_PICKLE or env.codec == pb2.CODEC_UNSPECIFIED:
            return pickle.loads(env.payload)
        raise ValueError(f"Unsupported codec: {env.codec}")

    def Send(self, request: pb2.Envelope, context) -> pb2.Ack:  # noqa: N802 (gRPC signature)
        try:
            t0 = time.monotonic()
            payload_obj = self._decode_payload(request)
            t_decode = time.monotonic() - t0
            if request.msg_code == 'MMB':
                logger.debug(
                    f"[COMM] recv {request.msg_code} {request.src}→{request.dst}: "
                    f"unpickle={t_decode*1000:.1f}ms size={len(request.payload)} bytes"
                )
            recv = ReceivedEnvelope(
                src=int(request.src),
                dst=int(request.dst),
                msg_code=str(request.msg_code),
                payload=payload_obj,
                send_time_unix_ns=int(request.send_time_unix_ns),
                round_id=int(request.round_id),
            )
            self._inbox.put(recv)
            return pb2.Ack(ok=True, error="")
        except Exception as e:
            return pb2.Ack(ok=False, error=str(e))

    def SendBatch(self, request: pb2.EnvelopeBatch, context) -> pb2.Ack:  # noqa: N802
        try:
            for item in request.items:
                payload_obj = self._decode_payload(item)
                recv = ReceivedEnvelope(
                    src=int(item.src),
                    dst=int(item.dst),
                    msg_code=str(item.msg_code),
                    payload=payload_obj,
                    send_time_unix_ns=int(item.send_time_unix_ns),
                    round_id=int(item.round_id),
                )
                self._inbox.put(recv)
            return pb2.Ack(ok=True, error="")
        except Exception as e:
            return pb2.Ack(ok=False, error=str(e))


class GrpcTransport:
    """
    Point-to-point transport over gRPC.

    - Each role runs a gRPC server bound to its own port.
    - Each role keeps cached channels/stubs to other roles for sending.
    - Received envelopes are delivered into an Inbox for local consumption.
    """

    def __init__(
        self,
        addresses: list,
        role_number: int,
        inbox: Inbox,
        config: Optional[GrpcTransportConfig] = None,
        bind_host: str = "0.0.0.0",
    ) -> None:
        self.addresses = addresses
        self.role_number = int(role_number)
        self.inbox = inbox
        self.config = config or GrpcTransportConfig()
        self.bind_host = bind_host

        self._server = None
        self._server_thread: Optional[threading.Thread] = None

        # Cached channels/stubs keyed by (host, port)
        self._channels: Dict[Tuple[str, int], grpc.Channel] = {}
        self._stubs: Dict[Tuple[str, int], pb2_grpc.TransportServiceStub] = {}
        self._lock = threading.Lock()

    def _grpc_options(self):
        c = self.config
        return [
            ("grpc.max_send_message_length", int(c.max_message_bytes)),
            ("grpc.max_receive_message_length", int(c.max_message_bytes)),
            ("grpc.keepalive_time_ms", int(c.keepalive_time_ms)),
            ("grpc.keepalive_timeout_ms", int(c.keepalive_timeout_ms)),
            ("grpc.keepalive_permit_without_calls", 1),
            ("grpc.http2.max_pings_without_data", 0),
            ("grpc.http2.min_time_between_pings_ms", int(c.keepalive_time_ms)),
            ("grpc.http2.min_ping_interval_without_data_ms", int(c.keepalive_time_ms)),
            # Disable IPv6 to work with Docker DNS (only provides IPv4)
            ("grpc.dns_enable_srv_queries", 0),
        ]

    def start_server(self) -> None:
        """Start this role's gRPC server (idempotent)."""
        with self._lock:
            if self._server is not None:
                return

            server = grpc.server(
                ThreadPoolExecutor(max_workers=int(self.config.server_threads)),
                options=self._grpc_options(),
            )
            pb2_grpc.add_TransportServiceServicer_to_server(
                _TransportService(self.inbox, self.role_number),
                server,
            )

            host, port = self.addresses[self.role_number]
            bind_addr = f"{self.bind_host}:{int(port)}"
            server.add_insecure_port(bind_addr)
            server.start()

            self._server = server

    def stop_server(self, grace_s: float = 1.0) -> None:
        with self._lock:
            if self._server is None:
                return
            self._server.stop(grace_s)
            self._server = None

    def _get_stub(self, host: str, port: int, wait_ready: bool = False, timeout_s: float = 10.0) -> pb2_grpc.TransportServiceStub:
        key = (str(host), int(port))
        with self._lock:
            stub = self._stubs.get(key)
            if stub is not None:
                return stub

            # Resolve hostname to IP address for Docker containers
            # This avoids IPv6 DNS resolution issues
            import socket
            try:
                # Try to resolve hostname to IPv4 address
                ip_addr = socket.gethostbyname(host)
                target = f"{ip_addr}:{port}"
            except socket.gaierror:
                # If DNS resolution fails, use hostname directly (let gRPC handle it)
                target = f"{host}:{port}"
            
            channel = grpc.insecure_channel(target, options=self._grpc_options())
            
            # Wait for channel to be ready if requested (for first connection)
            if wait_ready:
                try:
                    logger.debug(f"Waiting for channel to {target} to be ready (timeout={timeout_s}s)...")
                    grpc.channel_ready_future(channel).result(timeout=timeout_s)
                    logger.debug(f"Channel to {target} is ready")
                except grpc.FutureTimeoutError:
                    logger.warning(f"Channel to {target} not ready after {timeout_s}s, proceeding anyway")
            
            stub = pb2_grpc.TransportServiceStub(channel)
            self._channels[key] = channel
            self._stubs[key] = stub
            return stub

    def _drop_stub(self, host: str, port: int) -> None:
        """Drop cached channel/stub so retries can recreate a fresh connection."""
        key = (str(host), int(port))
        with self._lock:
            channel = self._channels.pop(key, None)
            self._stubs.pop(key, None)
        if channel is not None:
            try:
                channel.close()
            except Exception:
                pass

    def send(
        self,
        destination_role_number: int,
        msg_code: str,
        payload_obj: object,
        round_id: int = -1,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        wait_ready: bool = False,
        ready_timeout: float = 10.0,
    ) -> int:
        dst = int(destination_role_number)
        host, port = self.addresses[dst]
        stub = self._get_stub(host, int(port), wait_ready=wait_ready, timeout_s=ready_timeout)

        t0 = time.monotonic()
        payload_bytes = pickle.dumps(payload_obj, protocol=-1)
        t_pickle = time.monotonic() - t0
        payload_size = len(payload_bytes)

        env = pb2.Envelope(
            src=int(self.role_number),
            dst=dst,
            msg_code=str(msg_code),
            round_id=int(round_id),
            send_time_unix_ns=_now_unix_ns(),
            codec=pb2.CODEC_PICKLE,
            payload=payload_bytes,
        )
        for attempt in range(max_retries + 1):
            try:
                t1 = time.monotonic()
                ack = stub.Send(env, timeout=float(self.config.send_timeout_s))
                t_rpc = time.monotonic() - t1
                if not ack.ok:
                    raise RuntimeError(f"gRPC send failed: {ack.error}")
                if msg_code == 'MMB':
                    logger.debug(
                        f"[COMM] send {msg_code} {self.role_number}→{dst}: "
                        f"pickle={t_pickle*1000:.1f}ms rpc={t_rpc*1000:.1f}ms "
                        f"size={payload_size} bytes"
                    )
                return payload_size
            except grpc.RpcError as e:
                if e.code() == grpc.StatusCode.UNAVAILABLE and attempt < max_retries:
                    logger.warning(f"gRPC UNAVAILABLE from role {self.role_number} to {dst} (attempt {attempt+1}/{max_retries}), retrying in {retry_delay}s...")
                    # Drop cached channel/stub and recreate on retry. This is important
                    # in containerized deployments where sockets can reset during startup.
                    self._drop_stub(host, int(port))
                    stub = self._get_stub(host, int(port), wait_ready=True, timeout_s=ready_timeout)
                    time.sleep(retry_delay)
                    continue
                else:
                    raise

    def send_batch(
        self,
        destination_role_number: int,
        msg_code: str,
        payload_list: list,
        round_id: int = -1,
    ) -> None:
        """Convenience: send multiple payload objects in one RPC batch."""
        dst = int(destination_role_number)
        host, port = self.addresses[dst]
        stub = self._get_stub(host, int(port))

        items = []
        ts = _now_unix_ns()
        for payload_obj in payload_list:
            payload_bytes = pickle.dumps(payload_obj, protocol=-1)
            items.append(
                pb2.Envelope(
                    src=int(self.role_number),
                    dst=dst,
                    msg_code=str(msg_code),
                    round_id=int(round_id),
                    send_time_unix_ns=ts,
                    codec=pb2.CODEC_PICKLE,
                    payload=payload_bytes,
                )
            )
        batch = pb2.EnvelopeBatch(items=items)
        ack = stub.SendBatch(batch, timeout=float(self.config.send_timeout_s))
        if not ack.ok:
            raise RuntimeError(f"gRPC send_batch failed: {ack.error}")
