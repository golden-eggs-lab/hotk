from security.elgamal import ElGamal
import gmpy2
import hashlib
import time
import os
import seed_control
import logging
from time import sleep

log = logging.getLogger('fedtopk')

# HORIZONTAL Algorithm only

# Global bit-length for Lin-Tzeng comparator encodings (covers the score portion).
# Must be identical across all parties and workers.
#
# Override via environment:  FEDTOPK_COMP_BITLEN=24
# Default: 64 (covers all non-negative values up to 2^64 - 1).
_env_bitlen = os.environ.get("FEDTOPK_COMP_BITLEN")
if _env_bitlen is not None:
    COMPARATOR_BIT_LEN = int(_env_bitlen)
    log.info(f'[CONFIG] COMPARATOR_BIT_LEN overridden to {COMPARATOR_BIT_LEN} via FEDTOPK_COMP_BITLEN')
else:
    COMPARATOR_BIT_LEN = 64

# Bit-length reserved for the record ID in the composite key (score || id).
# Must be identical across all parties and workers.
#
# Override via environment:  FEDTOPK_ID_BITLEN=20
# Default: 32 (covers IDs up to ~4 billion).
_env_id_bitlen = os.environ.get("FEDTOPK_ID_BITLEN")
if _env_id_bitlen is not None:
    ID_BIT_LEN = int(_env_id_bitlen)
    log.info(f'[CONFIG] ID_BIT_LEN overridden to {ID_BIT_LEN} via FEDTOPK_ID_BITLEN')
else:
    ID_BIT_LEN = 32

rand = seed_control.gmp_random_state("bit_compare")


def derive_bit_length(max_score_value):
    """Compute the minimum bit length needed to represent *max_score_value*.
    Returns max(bit_length_of(max_score_value) + 1, 2).
    The +1 provides a safety margin.
    """
    if max_score_value <= 0:
        return 2
    return max(int(max_score_value).bit_length() + 1, 2)


def _hash_prefix(prefix_str: str, bit_len: int) -> gmpy2.mpz:
    """Collision-free hash of a binary prefix string, truncated to *bit_len* bits.

    Uses SHA-256 internally, then takes the lower *bit_len* bits of the digest.
    Truncation preserves:
      - Uniformity: lower bits of a uniform 256-bit digest are still uniform.
      - Collision resistance: for n encoding elements, collision probability is
        at most n² / 2^bit_len.  With n ≤ 4096 and bit_len ≥ 64 this is < 10⁻¹².
      - Determinism: same prefix → same hash value.

    Keeping the output in [2, 2^bit_len - 1] ensures it is compatible with
    ElGamal scalar multiplication and the ratio-test downstream (value ≥ 2).

    IMPORTANT: truncating to *bit_len* (the composite encoding width) means EC
    scalar multiplication costs O(bit_len) point doublings—same order as the
    plain integer encoding it replaces—rather than O(256) for full SHA-256.
    This avoids the ~7× EC slowdown that full 256-bit scalars would incur.
    """
    digest = hashlib.sha256(prefix_str.encode('ascii')).digest()
    raw = int.from_bytes(digest, 'big')
    # Keep the lower bit_len bits; ensure result ≥ 2 (required for ratio test).
    mask = (1 << bit_len) - 1
    val = raw & mask
    if val < 2:
        val = 2
    return gmpy2.mpz(val)


class Encoding():
	def __init__(self):
		pass

	def _rand_filler(self, bit_len: int):
		"""Random filler for Lin-Tzeng encodings.

		Drawn uniformly from [2, 2^bit_len - 1] to match the truncated hash
		output domain.  Must be ≥ 2 to support the ratio-test downstream.
		Using the same bit_len as the hash keeps fillers indistinguishable from
		real encoding values and limits EC scalar size to bit_len bits.
		"""
		max_val = gmpy2.mpz(1 << bit_len)
		# mpz_random returns [0, max_val-3]; shift to [2, max_val-1].
		return gmpy2.mpz_random(rand, max_val - 2) + 2

	def addLeadingZeros(self, binary_str, expected_byte_len):
		str_len = len(binary_str)
		if str_len < expected_byte_len:
			leadingZeros = '0' * (expected_byte_len - str_len)
			outputBinaryString = leadingZeros + binary_str
		elif str_len > expected_byte_len:
			raise ValueError(
				f"Value requires {str_len} bits but composite bit length is "
				f"{expected_byte_len}. Increase FEDTOPK_COMP_BITLEN or FEDTOPK_ID_BITLEN."
			)
		else:
			outputBinaryString = binary_str
		return outputBinaryString

	def calcZeroEncoding(self, number, byte_length):
		"""Compute the ZeroEncoding set for *number* using *byte_length* bits.

		For bit position i (from LSB to MSB):
		  - If bit i is '0': emit H(high_prefix_bits + '1')
		    (the canonical "zero witness" binary string, hashed to a uniform integer)
		  - If bit i is '1': emit a random filler indistinguishable from a hash output
		"""
		binaryNumber     = bin(number)[2:]
		fullBinaryNumber = self.Encoding.addLeadingZeros(binaryNumber, byte_length)
		binaryLength     = len(fullBinaryNumber)
		setZeroEncoding  = []
		for byteInd in range(binaryLength):
			ind_tmp  = binaryLength - byteInd - 1
			byte_tmp = fullBinaryNumber[ind_tmp]
			if byte_tmp == '0':
				# Canonical zero-witness: high bits unchanged, current position forced to '1'
				prefix_str = fullBinaryNumber[:ind_tmp] + '1'
				setZeroEncoding.append(_hash_prefix(prefix_str, byte_length))
			else:
				setZeroEncoding.append(self.Encoding._rand_filler(byte_length))
		return setZeroEncoding

	def calcOneEncoding(self, number, byte_length):
		"""Compute the OneEncoding set for *number* using *byte_length* bits.

		For bit position i (from LSB to MSB):
		  - If bit i is '1': emit H(high_prefix_bits_including_i)
		    (the canonical "one witness" binary string, hashed to a uniform integer)
		  - If bit i is '0': emit a random filler indistinguishable from a hash output
		"""
		binaryNumber     = bin(number)[2:]
		fullBinaryNumber = self.Encoding.addLeadingZeros(binaryNumber, byte_length)
		binaryLength     = len(fullBinaryNumber)
		setOneEncoding   = []
		for byteInd in range(binaryLength):
			ind_tmp  = binaryLength - byteInd - 1
			byte_tmp = fullBinaryNumber[ind_tmp]
			if byte_tmp == '1':
				# Canonical one-witness: high bits up to and including current position
				prefix_str = fullBinaryNumber[:ind_tmp + 1]
				setOneEncoding.append(_hash_prefix(prefix_str, byte_length))
			else:
				setOneEncoding.append(self.Encoding._rand_filler(byte_length))
		return setOneEncoding
