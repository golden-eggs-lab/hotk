"""
Fast binary codecs for mixnet payloads.

Currently covers:
  1. MMB comparator batches.
  2. Secure EntryStorage batches used by KV/KM/RF refresh transport.
"""

import struct
import gmpy2
import logging
from messages import EntryStorage
from security.ec_elgamal import ECPoint

log = logging.getLogger('fedtopk')

_HEADER_FMT = '<III'
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
_EC_MMB_MAGIC = b'ECMB'
_EC_MMB_HEADER_FMT = '<4sII'
_EC_MMB_HEADER_SIZE = struct.calcsize(_EC_MMB_HEADER_FMT)
_ENTRY_MAGIC = b'ENTR'
_ENTRY_HEADER_FMT = '<4sIIII'
_ENTRY_HEADER_SIZE = struct.calcsize(_ENTRY_HEADER_FMT)
_EC_ENTRY_MAGIC = b'ECEN'
_EC_ENTRY_HEADER_FMT = '<4sIII'
_EC_ENTRY_HEADER_SIZE = struct.calcsize(_EC_ENTRY_HEADER_FMT)
_I64_NONE = -(1 << 63)
_EC_POINT_LEN = 65


def _ec_point_to_fixed_bytes(pt):
    if pt.is_inf():
        return b'\x00' * _EC_POINT_LEN
    data = pt._to_bytes()
    if len(data) != _EC_POINT_LEN:
        raise ValueError(f'Unexpected EC point length: {len(data)}')
    return data


def _ec_point_from_fixed_bytes(data):
    if len(data) != _EC_POINT_LEN:
        raise ValueError(f'Invalid EC point byte length: {len(data)}')
    if data == (b'\x00' * _EC_POINT_LEN):
        return ECPoint()
    return ECPoint._from_bytes(data)


def encode_mmb_batch(batch_pairs, p):
    """Encode MMB batch pairs into compact binary bytes.

    Args:
        batch_pairs: list of [ratio_encoding, []] where ratio_encoding
                     is a list of [gmpy2.mpz, gmpy2.mpz].
        p: ElGamal group modulus (determines byte width).

    Returns:
        bytes object containing the encoded payload.
    """
    if not batch_pairs:
        return b''

    num_pairs = len(batch_pairs)
    encoding_len = len(batch_pairs[0][0])
    mpz_byte_len = (int(p).bit_length() + 7) // 8

    body_size = num_pairs * encoding_len * 2 * mpz_byte_len
    buf = bytearray(_HEADER_SIZE + body_size)

    struct.pack_into(_HEADER_FMT, buf, 0, num_pairs, encoding_len, mpz_byte_len)

    offset = _HEADER_SIZE
    stride = mpz_byte_len
    for pair in batch_pairs:
        ratio_enc = pair[0]
        for c1, c2 in ratio_enc:
            buf[offset:offset + stride] = int(c1).to_bytes(stride, 'big')
            offset += stride
            buf[offset:offset + stride] = int(c2).to_bytes(stride, 'big')
            offset += stride

    return bytes(buf)


def decode_mmb_batch(data):
    """Decode binary bytes back into MMB batch pairs.

    Args:
        data: bytes produced by encode_mmb_batch.

    Returns:
        list of [ratio_encoding, []] matching the original structure.
    """
    if not data:
        return []

    if len(data) >= 4 and bytes(data[:4]) == _EC_MMB_MAGIC:
        return decode_ec_mmb_batch(data)

    num_pairs, encoding_len, mpz_byte_len = struct.unpack_from(_HEADER_FMT, data, 0)

    mv = memoryview(data)
    offset = _HEADER_SIZE
    stride = mpz_byte_len
    _mpz = gmpy2.mpz

    batch_pairs = [None] * num_pairs
    for i in range(num_pairs):
        ratio_encoding = [None] * encoding_len
        for j in range(encoding_len):
            c1 = _mpz(int.from_bytes(mv[offset:offset + stride], 'big'))
            offset += stride
            c2 = _mpz(int.from_bytes(mv[offset:offset + stride], 'big'))
            offset += stride
            ratio_encoding[j] = [c1, c2]
        batch_pairs[i] = [ratio_encoding, []]

    return batch_pairs


def encode_ec_mmb_batch(batch_pairs):
    """Encode EC MMB batch pairs into compact binary bytes."""
    if not batch_pairs:
        return b''

    num_pairs = len(batch_pairs)
    encoding_len = len(batch_pairs[0][0])
    body_size = num_pairs * encoding_len * 2 * _EC_POINT_LEN
    buf = bytearray(_EC_MMB_HEADER_SIZE + body_size)
    struct.pack_into(_EC_MMB_HEADER_FMT, buf, 0, _EC_MMB_MAGIC, num_pairs, encoding_len)

    offset = _EC_MMB_HEADER_SIZE
    for pair in batch_pairs:
        ratio_enc = pair[0]
        for c1, c2 in ratio_enc:
            buf[offset:offset + _EC_POINT_LEN] = _ec_point_to_fixed_bytes(c1)
            offset += _EC_POINT_LEN
            buf[offset:offset + _EC_POINT_LEN] = _ec_point_to_fixed_bytes(c2)
            offset += _EC_POINT_LEN

    return bytes(buf)


def decode_ec_mmb_batch(data):
    """Decode EC binary bytes back into MMB batch pairs."""
    if not data:
        return []

    magic, num_pairs, encoding_len = struct.unpack_from(_EC_MMB_HEADER_FMT, data, 0)
    if magic != _EC_MMB_MAGIC:
        raise ValueError(f'Invalid EC MMB magic: {magic!r}')

    mv = memoryview(data)
    offset = _EC_MMB_HEADER_SIZE
    batch_pairs = [None] * num_pairs
    for i in range(num_pairs):
        ratio_encoding = [None] * encoding_len
        for j in range(encoding_len):
            c1 = _ec_point_from_fixed_bytes(bytes(mv[offset:offset + _EC_POINT_LEN]))
            offset += _EC_POINT_LEN
            c2 = _ec_point_from_fixed_bytes(bytes(mv[offset:offset + _EC_POINT_LEN]))
            offset += _EC_POINT_LEN
            ratio_encoding[j] = [c1, c2]
        batch_pairs[i] = [ratio_encoding, []]

    return batch_pairs


def is_mmb_binary(msg_data):
    """Check if msg_data is a binary-encoded MMB payload (bytes) vs legacy list."""
    return isinstance(msg_data, (bytes, bytearray))


def encode_entry_batch(entries, p):
    """Encode a secure EntryStorage batch used by KV/KM/RF.

    Encodes the encrypted ID, ZeroEncoding and OneEncoding fields plus
    plaintext debug metadata (`noEncID`, `value`) when present.
    """
    if not entries:
        return b''

    num_entries = len(entries)
    zero_len = len(entries[0].ZeroEncoding or [])
    one_len = len(entries[0].OneEncoding or [])
    mpz_byte_len = (int(p).bit_length() + 7) // 8
    meta_bytes_per_entry = 16  # noEncID:int64, value:int64
    ct_pairs_per_entry = 1 + zero_len + one_len
    body_size = num_entries * (meta_bytes_per_entry + ct_pairs_per_entry * 2 * mpz_byte_len)

    buf = bytearray(_ENTRY_HEADER_SIZE + body_size)
    struct.pack_into(
        _ENTRY_HEADER_FMT, buf, 0,
        _ENTRY_MAGIC, num_entries, zero_len, one_len, mpz_byte_len
    )

    offset = _ENTRY_HEADER_SIZE
    stride = mpz_byte_len
    for entry in entries:
        entry_zero = entry.ZeroEncoding or []
        entry_one = entry.OneEncoding or []
        if len(entry_zero) != zero_len or len(entry_one) != one_len:
            raise ValueError(
                f'encode_entry_batch requires uniform encoding lengths: '
                f'expected zero={zero_len}, one={one_len}; got '
                f'zero={len(entry_zero)}, one={len(entry_one)}'
            )

        noenc = _I64_NONE if entry.noEncID is None else int(entry.noEncID)
        value = _I64_NONE if entry.value is None else int(entry.value)
        struct.pack_into('<qq', buf, offset, noenc, value)
        offset += meta_bytes_per_entry

        c1, c2 = entry.ID
        buf[offset:offset + stride] = int(c1).to_bytes(stride, 'big')
        offset += stride
        buf[offset:offset + stride] = int(c2).to_bytes(stride, 'big')
        offset += stride

        for enc in entry_zero:
            c1, c2 = enc
            buf[offset:offset + stride] = int(c1).to_bytes(stride, 'big')
            offset += stride
            buf[offset:offset + stride] = int(c2).to_bytes(stride, 'big')
            offset += stride

        for enc in entry_one:
            c1, c2 = enc
            buf[offset:offset + stride] = int(c1).to_bytes(stride, 'big')
            offset += stride
            buf[offset:offset + stride] = int(c2).to_bytes(stride, 'big')
            offset += stride

    return bytes(buf)


def decode_entry_batch(data):
    """Decode binary EntryStorage payloads back into EntryStorage objects."""
    if not data:
        return []

    magic = bytes(data[:4])
    if magic == _EC_ENTRY_MAGIC:
        return decode_ec_entry_batch(data)

    magic, num_entries, zero_len, one_len, mpz_byte_len = struct.unpack_from(_ENTRY_HEADER_FMT, data, 0)
    if magic != _ENTRY_MAGIC:
        raise ValueError(f'Invalid entry batch magic: {magic!r}')

    mv = memoryview(data)
    offset = _ENTRY_HEADER_SIZE
    stride = mpz_byte_len
    _mpz = gmpy2.mpz
    out = [None] * num_entries

    for i in range(num_entries):
        noenc, value = struct.unpack_from('<qq', mv, offset)
        offset += 16

        entry = EntryStorage()
        c1 = _mpz(int.from_bytes(mv[offset:offset + stride], 'big'))
        offset += stride
        c2 = _mpz(int.from_bytes(mv[offset:offset + stride], 'big'))
        offset += stride
        entry.ID = [c1, c2]

        zero_encoding = [None] * zero_len
        for j in range(zero_len):
            c1 = _mpz(int.from_bytes(mv[offset:offset + stride], 'big'))
            offset += stride
            c2 = _mpz(int.from_bytes(mv[offset:offset + stride], 'big'))
            offset += stride
            zero_encoding[j] = [c1, c2]
        entry.ZeroEncoding = zero_encoding

        one_encoding = [None] * one_len
        for j in range(one_len):
            c1 = _mpz(int.from_bytes(mv[offset:offset + stride], 'big'))
            offset += stride
            c2 = _mpz(int.from_bytes(mv[offset:offset + stride], 'big'))
            offset += stride
            one_encoding[j] = [c1, c2]
        entry.OneEncoding = one_encoding

        entry.noEncID = None if noenc == _I64_NONE else noenc
        entry.value = None if value == _I64_NONE else value
        out[i] = entry

    return out


def encode_ec_entry_batch(entries):
    """Encode EC EntryStorage batches used by KV/KM/RF."""
    if not entries:
        return b''

    num_entries = len(entries)
    zero_len = len(entries[0].ZeroEncoding or [])
    one_len = len(entries[0].OneEncoding or [])
    meta_bytes_per_entry = 16
    ct_pairs_per_entry = 1 + zero_len + one_len
    body_size = num_entries * (meta_bytes_per_entry + ct_pairs_per_entry * 2 * _EC_POINT_LEN)

    buf = bytearray(_EC_ENTRY_HEADER_SIZE + body_size)
    struct.pack_into(_EC_ENTRY_HEADER_FMT, buf, 0, _EC_ENTRY_MAGIC, num_entries, zero_len, one_len)

    offset = _EC_ENTRY_HEADER_SIZE
    for entry in entries:
        entry_zero = entry.ZeroEncoding or []
        entry_one = entry.OneEncoding or []
        if len(entry_zero) != zero_len or len(entry_one) != one_len:
            raise ValueError(
                f'encode_ec_entry_batch requires uniform encoding lengths: '
                f'expected zero={zero_len}, one={one_len}; got '
                f'zero={len(entry_zero)}, one={len(entry_one)}'
            )

        noenc = _I64_NONE if entry.noEncID is None else int(entry.noEncID)
        value = _I64_NONE if entry.value is None else int(entry.value)
        struct.pack_into('<qq', buf, offset, noenc, value)
        offset += meta_bytes_per_entry

        c1, c2 = entry.ID
        buf[offset:offset + _EC_POINT_LEN] = _ec_point_to_fixed_bytes(c1)
        offset += _EC_POINT_LEN
        buf[offset:offset + _EC_POINT_LEN] = _ec_point_to_fixed_bytes(c2)
        offset += _EC_POINT_LEN

        for enc in entry_zero:
            c1, c2 = enc
            buf[offset:offset + _EC_POINT_LEN] = _ec_point_to_fixed_bytes(c1)
            offset += _EC_POINT_LEN
            buf[offset:offset + _EC_POINT_LEN] = _ec_point_to_fixed_bytes(c2)
            offset += _EC_POINT_LEN

        for enc in entry_one:
            c1, c2 = enc
            buf[offset:offset + _EC_POINT_LEN] = _ec_point_to_fixed_bytes(c1)
            offset += _EC_POINT_LEN
            buf[offset:offset + _EC_POINT_LEN] = _ec_point_to_fixed_bytes(c2)
            offset += _EC_POINT_LEN

    return bytes(buf)


def decode_ec_entry_batch(data):
    """Decode EC EntryStorage binary payloads."""
    if not data:
        return []

    magic, num_entries, zero_len, one_len = struct.unpack_from(_EC_ENTRY_HEADER_FMT, data, 0)
    if magic != _EC_ENTRY_MAGIC:
        raise ValueError(f'Invalid EC entry batch magic: {magic!r}')

    mv = memoryview(data)
    offset = _EC_ENTRY_HEADER_SIZE
    out = [None] * num_entries

    for i in range(num_entries):
        noenc, value = struct.unpack_from('<qq', mv, offset)
        offset += 16

        entry = EntryStorage()
        c1 = _ec_point_from_fixed_bytes(bytes(mv[offset:offset + _EC_POINT_LEN]))
        offset += _EC_POINT_LEN
        c2 = _ec_point_from_fixed_bytes(bytes(mv[offset:offset + _EC_POINT_LEN]))
        offset += _EC_POINT_LEN
        entry.ID = [c1, c2]

        zero_encoding = [None] * zero_len
        for j in range(zero_len):
            c1 = _ec_point_from_fixed_bytes(bytes(mv[offset:offset + _EC_POINT_LEN]))
            offset += _EC_POINT_LEN
            c2 = _ec_point_from_fixed_bytes(bytes(mv[offset:offset + _EC_POINT_LEN]))
            offset += _EC_POINT_LEN
            zero_encoding[j] = [c1, c2]
        entry.ZeroEncoding = zero_encoding

        one_encoding = [None] * one_len
        for j in range(one_len):
            c1 = _ec_point_from_fixed_bytes(bytes(mv[offset:offset + _EC_POINT_LEN]))
            offset += _EC_POINT_LEN
            c2 = _ec_point_from_fixed_bytes(bytes(mv[offset:offset + _EC_POINT_LEN]))
            offset += _EC_POINT_LEN
            one_encoding[j] = [c1, c2]
        entry.OneEncoding = one_encoding

        entry.noEncID = None if noenc == _I64_NONE else noenc
        entry.value = None if value == _I64_NONE else value
        out[i] = entry

    return out


def is_entry_batch_binary(msg_data):
    """Check if payload is a binary-encoded EntryStorage batch."""
    return (
        isinstance(msg_data, (bytes, bytearray))
        and len(msg_data) >= 4
        and bytes(msg_data[:4]) in (_ENTRY_MAGIC, _EC_ENTRY_MAGIC)
    )
