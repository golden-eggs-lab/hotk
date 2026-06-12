import hashlib
import os
import random
import secrets
import threading

import gmpy2


_ENV_NAME = "FEDTOPK_SEED"
_LOCK = threading.Lock()
_COUNTERS = {}
_RNGS = {}


def configured_seed():
    value = os.environ.get(_ENV_NAME)
    if value is None or value == "":
        return None
    return value


def _role_tag():
    role = os.environ.get("ROLE", "")
    node = os.environ.get("NODE_ID", "")
    container = os.environ.get("CONTAINER_NAME", "")
    return f"{role}:{node}:{container}"


def derive_seed(*parts, bits=64):
    base = configured_seed()
    if base is None:
        return None
    text = "|".join([str(base), _role_tag(), *(str(p) for p in parts)])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    value = int.from_bytes(digest, "big")
    if bits is not None:
        value &= (1 << int(bits)) - 1
    return value


def gmp_random_state(*parts):
    seed = derive_seed("gmp", *parts, bits=63)
    if seed is None:
        seed = hash(gmpy2.random_state())
    return gmpy2.random_state(int(seed))


def seed_python_random(*parts):
    seed = derive_seed("python", *parts, bits=64)
    if seed is not None:
        random.seed(seed)
    return seed


def rng(*parts):
    seed = derive_seed("rng", *parts, bits=64)
    if seed is None:
        return random
    key = tuple(str(p) for p in parts)
    with _LOCK:
        inst = _RNGS.get(key)
        if inst is None:
            inst = random.Random(seed)
            _RNGS[key] = inst
        return inst


def next_seed(*parts, bits=31):
    base = configured_seed()
    if base is None:
        return secrets.randbits(int(bits))
    key = tuple(str(p) for p in parts)
    with _LOCK:
        count = _COUNTERS.get(key, 0)
        _COUNTERS[key] = count + 1
    return derive_seed("counter", *parts, count, bits=bits)


def randbelow(upper, *parts):
    if upper <= 0:
        raise ValueError("upper must be positive")
    if configured_seed() is None:
        return secrets.randbelow(upper)
    return rng("randbelow", *parts).randrange(upper)


def randint(a, b, *parts):
    a_i = int(a)
    b_i = int(b)
    if configured_seed() is None:
        return random.randint(a_i, b_i)
    return rng("randint", *parts).randint(a_i, b_i)


def randrange(stop, *parts):
    if configured_seed() is None:
        return random.randrange(stop)
    return rng("randrange", *parts).randrange(stop)


def shuffle(seq, *parts):
    if configured_seed() is None:
        random.shuffle(seq)
    else:
        rng("shuffle", *parts).shuffle(seq)


def stateless_seed(*parts, bits=64):
    seed = derive_seed("stateless", *parts, bits=bits)
    if seed is None:
        return None
    return int(seed)


def stateless_gmp_random_state(*parts):
    seed = stateless_seed("gmp", *parts, bits=63)
    if seed is None:
        return None
    return gmpy2.random_state(seed)


def stateless_randbelow(upper, *parts):
    if upper <= 0:
        raise ValueError("upper must be positive")
    if configured_seed() is None:
        return secrets.randbelow(upper)
    extra_bits = max(int(upper).bit_length() + 64, 128)
    return derive_seed("stateless_randbelow", *parts, bits=extra_bits) % upper
