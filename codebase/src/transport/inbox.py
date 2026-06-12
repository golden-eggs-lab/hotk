import time
import threading
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, Optional, Tuple


@dataclass(frozen=True)
class ReceivedEnvelope:
    """A received transport envelope with decoded Python payload."""

    src: int
    dst: int
    msg_code: str
    payload: object
    send_time_unix_ns: int
    round_id: int = -1


class Inbox:
    """
    Thread-safe mailbox for received messages.

    Supports optional filtering by msg_code(s) and round_id. Messages that do not
    match the requested filter are buffered (not dropped), enabling safe
    out-of-order reception without re-queueing into the transport.
    """

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._queue: Deque[ReceivedEnvelope] = deque()
        # Buffered messages indexed by (msg_code, round_id) for fast retrieval.
        self._buffer: Dict[Tuple[Optional[str], int], Deque[ReceivedEnvelope]] = {}

    def put(self, env: ReceivedEnvelope) -> None:
        with self._cv:
            self._queue.append(env)
            self._cv.notify_all()

    def _buffer_key(self, msg_code: Optional[str], round_id: int) -> Tuple[Optional[str], int]:
        return (msg_code, round_id)

    def _pop_buffered(
        self, msg_codes: Optional[Iterable[str]], round_id: Optional[int]
    ) -> Optional[ReceivedEnvelope]:
        msg_code_set = None if msg_codes is None else set(msg_codes)

        # Try exact keys first when both filters are provided.
        if msg_code_set is not None and round_id is not None:
            for code in msg_code_set:
                key = self._buffer_key(code, round_id)
                dq = self._buffer.get(key)
                if dq:
                    return dq.popleft()
            return None

        # Otherwise scan buffered buckets. The number of phase-skewed messages is
        # expected to be small, and preserving FIFO within each bucket is enough
        # for the current protocol message types.
        for key, dq in list(self._buffer.items()):
            if not dq:
                continue
            key_code, key_round = key
            code_ok = (msg_code_set is None) or (key_code in msg_code_set)
            round_ok = (round_id is None) or (key_round == round_id)
            if code_ok and round_ok:
                return dq.popleft()
        return None

    def get(
        self,
        msg_codes: Optional[Iterable[str]] = None,
        round_id: Optional[int] = None,
        timeout_s: Optional[float] = None,
    ) -> ReceivedEnvelope:
        """
        Block until a message matching the filter is available.

        Args:
            msg_codes: allowed msg_code set (None means any)
            round_id: required round id (None means any)
            timeout_s: timeout in seconds (None means block forever)
        """
        deadline = None if timeout_s is None else (time.time() + float(timeout_s))
        msg_code_set = None if msg_codes is None else set(msg_codes)

        with self._cv:
            # First, try buffered messages.
            buffered = self._pop_buffered(msg_code_set, round_id)
            if buffered is not None:
                return buffered

            while True:
                # Scan the incoming queue for a match. Non-matching messages are buffered.
                n = len(self._queue)
                for _ in range(n):
                    env = self._queue.popleft()
                    code_ok = (msg_code_set is None) or (env.msg_code in msg_code_set)
                    round_ok = (round_id is None) or (env.round_id == round_id)
                    if code_ok and round_ok:
                        return env

                    # Buffer for later.
                    key_code = env.msg_code
                    key_round = env.round_id
                    key = self._buffer_key(key_code, key_round)
                    if key not in self._buffer:
                        self._buffer[key] = deque()
                    self._buffer[key].append(env)

                if deadline is not None:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        raise TimeoutError("Inbox.get timed out waiting for matching message")
                    self._cv.wait(timeout=remaining)
                else:
                    self._cv.wait()
