import numpy as np
import gmpy2
import time
import sys
from threading import BrokenBarrierError, Lock
import multiprocessing as mp
import logging
import datetime
import os
import pickle
import random
import heapq
import socket
import traceback

# FedTopK imports
from manager import get_ServerManager
from security.elgamal import ElGamal
from security.paillier import Paillier
from security.ec_elgamal import ECElGamal, ECPoint, ECEKey
from mixnet_helper import Mixnet
from messages import paillier_send, elgamal_send, EntryStorage
from communication_helper import CommunicationEnvironment
from debug_flags import DEBUG_SORT_ORACLE
from mixnet_heap import MixnetSortedList
from mmb_codec import encode_mmb_batch, encode_entry_batch, encode_ec_entry_batch, encode_ec_mmb_batch, is_mmb_binary
import seed_control

# import concurrent.futures
# from joblib import Parallel, delayed

log = logging.getLogger('fedtopk')
seed_control.seed_python_random("worker")
rand = seed_control.gmp_random_state("worker")

class Worker(CommunicationEnvironment):
    def __init__(self, role_number, role, partition_scheme, security_level, CommEnv, ElGamalInfo=None, PaillierInfo=None, startTime=None):#, bit_len):
        super().__init__(
            CommEnv.addresses,
            CommEnv.numberParties,
            CommEnv.numberWorkers,
            CommEnv.roles,
            transport_kind=getattr(CommEnv, "transport_kind", "manager"),
        )  # keep vertical compatible by default
        self.socket             = None
        self.roleNumber         = role_number
        self.role               = role
        self.partitionScheme    = partition_scheme
        self.security_level     = security_level
        self.queryWeights       = None
        self.k                  = None
        self.thresholdCheck     = False
        self.sendData           = None
        self.topKreturn         = None
        self.CommunicationMB    = 0

        # Communication
        self.connection_count   = 0
        self.exp_connects       = None
        self.RcvStatus          = False
        self.RcvCheck           = 0
        self.checkTA            = True
        self.manager            = None
        self.queue              = None
        self.barrier2           = None
        self.checkID_barrier    = False
        self.checkTA_barrier    = False
        self.countIDs           = 0

        # Security keys
        self.ElGamalInfo        = ElGamalInfo
        self.ElGamalPubKeys     = []  # x & k
        self.PaillierInfo       = PaillierInfo
        self.PaillierPubKeys    = []  # u & s
        # Helper Paillier instance for static-like calls with provided pkey
        self.PaillierHelper     = Paillier(1)

        # Mixnet protocols
        self.batchSize          = None
        self.msg_store          = []
        self.Mixnet             = Mixnet()
        self.compare_vals       = None
        self.aggregateTopK      = []  # Store aggregated top-k results

        # Multiprocessing
        if self.roleNumber == self.numberParties:
            self.num_process    = 2 # If None, defaults to os.cpu_count(), change to (os.cpu_count() - 1)
        else:
            self.num_process    = 1

        # self.process_pool       = mp.Pool(processes=self.num_process, maxtasksperchild=2)

        # Consistent Random Sum
        self.randNumInit        = 0
        self.randNum_tmp        = 0
        self.randNumInitFlag    = False
        self.u_half             = 0
        self.sum_send_val       = 0
        self.sum_val_noEnc      = 0
        self.sum_val            = [1,1]
        self.PaillierSend       = None
        self.Gamma              = 0

        # Timing/Metrics
        self.startTime          = startTime
        self.offline_time_total = 0.0
        self.numRounds          = 0

        # TA
        if self.security_level == 'secure':
            self.ID_store           = None  # Will be initialized after receiving k
        else:
            self.ID_store           = []
            self.ID_set             = set()
        self.TA                 = None
        
        # Cache queue factories to avoid repeated getattr calls
        self._queue_factories   = {}

    def _record_offline_time(self, seconds):
        try:
            self.offline_time_total += max(0.0, float(seconds))
        except Exception:
            pass

    def q(self, index):
        """Return the queue proxy for given index (int or str).
        Uses caching to avoid repeated getattr calls for better performance.
        If the queues dictionary is not yet initialized, try a lazy connect to the manager
        to obtain it. This prevents crashing when code calls q() before explicit
        connect_to_manager() has completed.
        """
        if getattr(self, 'queues', None) is None:
            if self.transport_kind == "manager":
                log.debug(f"queues is None in Worker.q({index}); attempting lazy connect to manager")
                try:
                    self.connect_to_manager()
                except Exception as e:
                    tb = traceback.format_exc()
                    log.debug('Lazy connect_to_manager failed in Worker:')
                    log.debug(tb)
                    raise RuntimeError("Queue not initialized and lazy connect failed: " + str(e))
            else:
                raise RuntimeError(f"Queue access in gRPC mode not supported (tried to access q({index}))")

        # Use cached queue factory if available
        if index in self._queue_factories:
            return self._queue_factories[index]
            
        try:
            # Cache the queue factory to avoid repeated getattr calls
            queue_factory = getattr(self.manager, f'get_q{index}')
            self._queue_factories[index] = queue_factory
            return queue_factory
        except Exception as e:
            log.debug(f"Failed to return queue factory for index {index} in Worker.q: {e}")
            raise

    def calc_data_size(self, msg):
        """Calculate and accumulate message size for communication metrics.
        Optimized to avoid unnecessary string operations in hot path.
        """
        msg_pickle = pickle.dumps(msg, -1)
        msg_size = len(msg_pickle)
        self.CommunicationMB += msg_size

    def _probe_manager_socket(self, addr):
        """Try to do a simple TCP connect probe to addr if it's a (host, port) tuple.
        Returns (success: bool, msg: str).
        """
        try:
            if isinstance(addr, tuple) and len(addr) == 2:
                host, port = addr
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(2.0)
                try:
                    s.connect((host, int(port)))
                    s.close()
                    return True, f"TCP connect to {host}:{port} succeeded"
                except Exception as e:
                    return False, f"TCP connect to {host}:{port} failed: {e}"
            else:
                return False, f"Address is not a (host, port) tuple: {repr(addr)}"
        except Exception as e:
            return False, f"Probe error: {e}"

    def connect_to_manager(self):
        # Add English debug logs for address and type
        try:
            log.debug('manager address raw = ' + str(self.addresses[-1]) + ' type=' + str(type(self.addresses[-1])))
        except Exception:
            log.debug('manager address not available')

        self.manager = get_ServerManager(self.addresses[-1], self.numberParties, self.numberWorkers, self.role)
        count = 0
        while True:
            try:
                log.debug('Trying to connect to manager, proc: ' + str(self.roleNumber))
                try:
                    # Probe TCP if possible and log result
                    ok, msg = self._probe_manager_socket(self.addresses[-1])
                    # log.debug('Manager socket probe: ' + msg)
                except Exception as e:
                    log.debug('Manager socket probe exception: ' + str(e))

                self.manager.connect()
                # retrieve queues if available
                try:
                    self.queues = self.manager.get_queues()
                    # log.debug('Successfully retrieved queues proxy from manager')
                except Exception as e:
                    log.debug('Failed to retrieve get_queues from manager: ' + str(e))
                # log.debug('Connected to manager, proc: ' + str(self.roleNumber))
                break
            except Exception as e:
                # Log full traceback and a readable message in English
                tb = traceback.format_exc()
                log.debug('Manager connection error:')
                # log.debug(tb)
                # Also include a short human-friendly message
                # log.debug('Could not connect to manager at ' + str(self.addresses[-1]) + ' - retrying in 2s')
                time.sleep(2)
                count += 1
                if count > 30:
                    log.debug('Giving up after 30 retries connecting to manager')
                    raise
        # ...existing code...

    def DistributeKeys(self):
        t_dist_start = time.time()
        log.debug(f'[PERF] DistributeKeys starting at proc: {self.roleNumber}')
        # Distribute ElGamal public keys
        self.connection_count = 0
        # Receive public encryption keys from other workers
        if self.partitionScheme == 'horizontal':
            self.exp_connects = (self.roleNumber - self.numberParties)
            if self.roleNumber > self.numberParties:
                t_pre_recv = time.time()
                self.RcvData(expected_msg_codes=('EK',))          # ElGamal keys
                log.debug(f'[PERF] Pre-send RcvData took {time.time() - t_pre_recv:.5f}s at proc: {self.roleNumber}')

        # elif self.partitionScheme == 'vertical':
        #     self.exp_connects = (self.roleNumber - self.numberParties)
        #     if self.roleNumber > self.numberParties:
        #         self.RcvData() 

        # if self.partitionScheme == 'horizontal':
        #     num_senders = 1
        # elif self.partitionScheme == 'vertical':
        #     num_senders = 1

        num_senders = 1  # Define num_senders for horizontal partition scheme
        
        t_send_start = time.time()
        for role_num in range(self.numberParticipants):
            if role_num != self.roleNumber:
                if self.partitionScheme == 'horizontal':
                    self.SendData(self.roleNumber, role_num, 'EK', self.ElGamalInfo.get_ekey(), False, num_senders)
                elif self.partitionScheme == 'vertical':
                    key_tmp     = self.ElGamalInfo.get_ekey()
                    key_send    = [self.roleNumber, key_tmp.k]
                    # print(f"Sending EK to proc: {role_num} from proc: {self.roleNumber}")
                    # self.SendData(self.roleNumber, role_num, 'EK', key_send, False, num_senders)
                    # Queue replace - now using SendDirect
                    print(f'Sending EK via SendDirect at proc: {self.roleNumber}')
                    # For first key distribution, wait for channel readiness in gRPC mode
                    wait_for_ready = (self.transport_kind == "grpc")
                    self.SendDirect(self.roleNumber, role_num, 'EK', key_send, num_senders=1, wait_ready=wait_for_ready)
                    self.calc_data_size([self.roleNumber, 'EK', key_send])

                # Last worker messages
                # Distribute Paillier public keys
                if self.roleNumber == (self.numberParticipants - 1):
                    if self.partitionScheme == 'vertical':
                        PaillierSend = paillier_send()
                        PaillierSend.pkey = self.PaillierInfo.get_pkey()
                        # self.SendData(self.roleNumber, role_num, 'PK', PaillierSend, False, num_senders)
                        # Queue replace - now using SendDirect
                        wait_for_ready = (self.transport_kind == "grpc")
                        self.SendDirect(self.roleNumber, role_num, 'PK', PaillierSend, num_senders=1, wait_ready=wait_for_ready)
                        self.calc_data_size(PaillierSend)

                    if role_num < self.numberParties:
                        if isinstance(self.ElGamalInfo, ECElGamal):
                            gp_payload = ECElGamal()
                        else:
                            gp_payload = elgamal_send()
                            gp_payload.g, gp_payload.p = self.ElGamalInfo.g, self.ElGamalInfo.p
                        wait_for_ready = (self.transport_kind == "grpc")
                        self.SendDirect(self.roleNumber, role_num, 'GP', gp_payload, num_senders=1, wait_ready=wait_for_ready)
                        self.calc_data_size([self.roleNumber, 'GP', gp_payload])

        log.debug(f'[PERF] DistributeKeys send phase took {time.time() - t_send_start:.5f}s at proc: {self.roleNumber}')

        # In horizontal mode, all workers receive (numberWorkers - 1) EK messages
        # GP is only sent to parties, not to workers
        if self.partitionScheme == 'horizontal':
            msg_count = self.numberWorkers - 1  # EK from other workers (not from self)
        elif self.partitionScheme == 'vertical':
            if self.roleNumber == (self.numberParticipants - 1):
                msg_count = self.numberWorkers - 1  # EK from other workers
            else:
                msg_count = self.numberWorkers      # EK (x3), GP, PK
        else:
            msg_count = self.numberWorkers - 1

        # Receive keys from other workers - use RcvData
        t_recv_start = time.time()
        # RcvData() internally handles 'EK', 'PK', 'GP' messages and stores them in
        # self.ElGamalPubKeys, self.PaillierPubKeys, and self.ElGamalInfo respectively
        if self.partitionScheme == 'horizontal':
            expected_ek = self.numberWorkers - 1
            while len(self.ElGamalPubKeys) < expected_ek:
                self.RcvData(expected_connections=1, current_connections=0, expected_msg_codes=('EK',))
        else:
            # For vertical or other schemes, keep original logic if needed
            for rcv_count in range(msg_count):
                self.connection_count = rcv_count
                self.exp_connects = rcv_count + 1
                self.RcvData(expected_msg_codes=('EK', 'PK', 'GP'))
                # Message handling is done inside RcvData() based on msg_code
        
        log.debug(f'[PERF] DistributeKeys recv phase took {time.time() - t_recv_start:.5f}s at proc: {self.roleNumber}')
        log.debug(f'[PERF] DistributeKeys total took {time.time() - t_dist_start:.5f}s at proc: {self.roleNumber}')

    def MultiplicativeMixnet(self, inputMessage):
        return self.Mixnet.MultiplicativeMixnet(self, inputMessage)

    def RefreshMixnet(self, inputMessage):
        return self.Mixnet.RefreshMixnet(self, inputMessage)

    def DecryptionMixnet(self, inputMessage):
        return self.Mixnet.DecryptionMixnet(self, inputMessage)

    def AdditiveMixnetTA(self, inputMessage):
        return self.Mixnet.AdditiveMixnetTA(self, inputMessage)

    def AdditiveMixnet(self, inputMessage):
        return self.Mixnet.AdditiveMixnet(self, inputMessage)

    def ComparativeMixnetID(self, inputMessage):
        # if self.roleNumber != self.numberParties:
        return self.Mixnet.ComparativeMixnetID(self, inputMessage)
        # else:
        #     result = Parallel(n_jobs=2)(delayed(self.Mixnet.ComparativeMixnetID, (self, inputMessage, ), {}))
    def ComparativeMixnetScore(self, inputMessage):
        return self.Mixnet.ComparativeMixnetScore(self, inputMessage)
    
    def ComparativeMixnetScoreBatch(self, inputMessage):
        return self.Mixnet.ComparativeMixnetScoreBatch(self, inputMessage)

    def quickSelect(self, data):
        """
        Randomized quick-select top-k over ElGamal-encrypted Lin-Tzeng encodings.

        Each round picks a random pivot from the current candidate list, emits
        one MMB batch of (n-1) comparators testing "rest[i] > pivot" via the
        Lin-Tzeng ratio test, partitions on the returned flags, and locally
        shuffles the kept partition for the next round. The loop terminates
        when the "greater-than" partition has exactly `need` entries (the
        remaining top-k slots).

        Expected rounds: O(log n) since each pivot is sampled uniformly from
        the current candidate list. Worst case is O(n) but unlikely. This
        variant intentionally skips the in-round RefreshMixnet chain for speed;
        the moderator still observes partition sizes each round.

        Returns a list whose trailing k entries are the secure top-k, matching
        the downstream slicing at self.topKreturn[-(ind+1)].
        """
        n = len(data)
        if self.k is None:
            raise RuntimeError('[QS] k not set on moderator')
        k = self.k
        if n <= k:
            return list(data)

        if not (hasattr(self, 'ElGamalInfo') and getattr(self.ElGamalInfo, 'p', None) is not None):
            raise RuntimeError('[QS] Secure comparator requires ElGamalInfo.p at moderator')
        use_ec = isinstance(self.ElGamalInfo, ECElGamal)
        p = self.ElGamalInfo.p

        use_refresh_in_qs = os.environ.get("FEDTOPK_QS_USE_REFRESH", "0") == "1"

        # Warm the offline re-randomization mask pool only if quickSelect will
        # actually use the RF chain.
        if use_refresh_in_qs and os.environ.get("FEDTOPK_ENABLE_MASK_POOL", "0") == "1":
            try:
                t_warm = time.time()
                self._ensure_refresh_mask_pool()
                t_warm = time.time() - t_warm
                if t_warm > 0.01:
                    log.info(f'[QS] moderator mask-pool warm-up took {t_warm:.2f}s')
            except Exception as exc:
                log.warning(f'[QS] mask-pool warm-up failed (fallback to powmod): {exc}')

        # Precompute ZeroEncoding inverses for mod-p ratio test (no-op for EC).
        t_inv_start = time.time()
        self._precompute_zero_inverses(data, use_ec, p)
        t_inv_elapsed = time.time() - t_inv_start
        log.debug(f'[QS_DIAG] ZeroEncoding inverses precomputed in {t_inv_elapsed:.5f}s')

        # Oracle baseline (plaintext .value available in dev/debug only).
        debug_oracle = DEBUG_SORT_ORACLE
        has_plain_values = all(getattr(entry, "value", None) is not None for entry in data)
        oracle_topk_ids = None
        if debug_oracle and has_plain_values:
            oracle_topk_ids = set(id(e) for e in sorted(data, key=lambda x: x.value)[-k:])

        confirmed = []
        cands = list(data)
        need = k

        t_total_start = time.time()
        cumul_build = 0.0
        cumul_mmb = 0.0
        cumul_comm = 0.0
        cumul_refresh = 0.0
        rounds = 0
        total_compares = 0

        while need > 0:
            if len(cands) < need:
                raise RuntimeError(
                    f'[QS] invariant broken: len(cands)={len(cands)} < need={need}'
                )
            # Loop-exit fast path: cands is already the remaining top-k.
            if len(cands) == need:
                confirmed.extend(cands)
                cands = []
                break

            rounds += 1
            pivot_idx = seed_control.randrange(len(cands), "quickselect", self.roleNumber, "pivot")
            pivot = cands[pivot_idx]
            rest = cands[:pivot_idx] + cands[pivot_idx + 1:]

            t_build_start = time.time()
            mmb_pairs = self._build_pivot_batch(pivot, rest, use_ec, p)
            cumul_build += time.time() - t_build_start

            t_mmb_start = time.time()
            flags, t_comm = self._mmb_roundtrip(mmb_pairs, use_ec, p)
            cumul_mmb += (time.time() - t_mmb_start) - t_comm
            cumul_comm += t_comm
            total_compares += len(flags)

            if len(flags) != len(rest):
                raise RuntimeError(
                    f'[QS] round {rounds}: expected {len(rest)} flags, got {len(flags)}'
                )

            # flag=True ⇒ rest[i] > pivot (Lin-Tzeng "rest_i_one / pivot_zero == 1").
            G = [rest[i] for i, f in enumerate(flags) if f]

            if debug_oracle and has_plain_values:
                oracle_flags = [rest[i].value > pivot.value for i in range(len(rest))]
                step_mismatch = sum(1 for idx in range(len(flags)) if bool(flags[idx]) != oracle_flags[idx])
                log.debug(
                    f'[QS_DIAG] round={rounds} secure_true={sum(1 for f in flags if f)} '
                    f'oracle_true={sum(1 for f in oracle_flags if f)} mismatch={step_mismatch}'
                )

            if len(G) >= need:
                # Top-k lives entirely inside G; continue partitioning there.
                t_ref = time.time()
                if use_refresh_in_qs:
                    cands = self._refresh_partition(G)
                else:
                    cands = list(G)
                    seed_control.shuffle(cands, "quickselect", self.roleNumber, "cands")
                cumul_refresh += time.time() - t_ref
                log.debug(
                    f'[QS_DIAG] round={rounds} branch=G |G|={len(G)} '
                    f'confirmed={len(confirmed)} cands={len(cands)} need={need}'
                )
            else:
                # Pivot is the (|G|+1)-th largest and need > |G|, so pivot and
                # every element of G are guaranteed top-k. Absorb them and
                # continue searching for the remainder in le_below (strict <).
                # This also guarantees progress even when G is empty (which
                # happens whenever the pivot is the weak max, e.g. duplicates).
                confirmed.extend(G)
                confirmed.append(pivot)
                need -= len(G) + 1
                if need > 0:
                    le_below = [rest[i] for i, f in enumerate(flags) if not f]
                    t_ref = time.time()
                    if use_refresh_in_qs:
                        cands = self._refresh_partition(le_below)
                    else:
                        cands = list(le_below)
                        seed_control.shuffle(cands, "quickselect", self.roleNumber, "cands")
                    cumul_refresh += time.time() - t_ref
                else:
                    cands = []
                log.debug(
                    f'[QS_DIAG] round={rounds} branch=LE |G|={len(G)} '
                    f'confirmed={len(confirmed)} cands={len(cands)} need={need}'
                )

        topk = confirmed
        if len(topk) != k:
            raise RuntimeError(
                f'[QS] Terminated with {len(topk)}/{k} entries '
                f'(confirmed={len(confirmed)}, cands={len(cands)})'
            )

        t_total = time.time() - t_total_start
        # Stash for E2E breakdown reporting.
        self._sort_total_s = t_total
        log.debug(
            f'[QS] Done: rounds={rounds} compares={total_compares} '
            f'confirmed={len(confirmed)} cands={len(cands)}'
        )
        log.info(
            f'[SORT_PERF] sort_total={t_total:.3f}s  '
            f'build_ratio={cumul_build:.3f}s ({100*cumul_build/max(t_total,0.001):.1f}%)  '
            f'mmb_local={cumul_mmb:.3f}s ({100*cumul_mmb/max(t_total,0.001):.1f}%)  '
            f'comm_roundtrip={cumul_comm:.3f}s ({100*cumul_comm/max(t_total,0.001):.1f}%)  '
            f'refresh={cumul_refresh:.3f}s ({100*cumul_refresh/max(t_total,0.001):.1f}%)  '
            f'rounds={rounds}'
        )

        if debug_oracle and has_plain_values and oracle_topk_ids is not None:
            got_ids = set(id(e) for e in topk[-k:])
            mismatches = len(oracle_topk_ids - got_ids)
            log.info(f'[QS_DIAG] secure top-k vs oracle mismatches={mismatches}')

        return topk

    def _precompute_zero_inverses(self, data, use_ec, p):
        """Cache per-entry inverses of ZeroEncoding for fast mod-p ratio builds."""
        if use_ec:
            return
        entries_needing_inv = [e for e in data if getattr(e, "_ZeroEncodingInv", None) is None]
        if not entries_needing_inv:
            return
        from concurrent.futures import ThreadPoolExecutor
        def _compute_inv(entry):
            inv_list = []
            for (c1, c2) in entry.ZeroEncoding:
                inv_c1 = gmpy2.invert(c1, p)
                inv_c2 = gmpy2.invert(c2, p)
                inv_list.append((inv_c1, inv_c2))
            entry._ZeroEncodingInv = inv_list
        with ThreadPoolExecutor() as executor:
            list(executor.map(_compute_inv, entries_needing_inv))

    def _build_pivot_batch(self, pivot, rest, use_ec, p):
        """
        Build one MMB batch of Lin-Tzeng ratio encodings testing rest[i] > pivot.

        Slot-wise O(d) per pair (d = COMPARATOR_BIT_LEN), fully parallel across
        pairs. Internal slot shuffle hides the match position from the last
        worker (defense-in-depth; does not affect correctness).
        """
        _mul = gmpy2.mul
        _fmod = gmpy2.f_mod

        mmb_pairs = [None] * len(rest)

        if use_ec:
            pivot_zero = pivot.ZeroEncoding
            enc_len = len(pivot_zero)
            for pidx, r in enumerate(rest):
                r_one = r.OneEncoding
                diff_encoding = [None] * enc_len
                for t in range(enc_len):
                    R_one, S_one = r_one[t]
                    R_zero, S_zero = pivot_zero[t]
                    diff_encoding[t] = [R_one - R_zero, S_one - S_zero]
                seed_control.shuffle(diff_encoding, "pivot_batch_ec", self.roleNumber, pidx)
                mmb_pairs[pidx] = [diff_encoding, []]
        else:
            if getattr(pivot, '_ZeroEncodingInv', None) is None:
                inv_list = []
                for (c1, c2) in pivot.ZeroEncoding:
                    inv_list.append((gmpy2.invert(c1, p), gmpy2.invert(c2, p)))
                pivot._ZeroEncodingInv = inv_list
            pivot_inv = pivot._ZeroEncodingInv
            enc_len = len(pivot_inv)
            for pidx, r in enumerate(rest):
                r_one = r.OneEncoding
                ratio_encoding = [None] * enc_len
                for t in range(enc_len):
                    c1, c2 = r_one[t]
                    inv_c1, inv_c2 = pivot_inv[t]
                    ratio_encoding[t] = [_fmod(_mul(c1, inv_c1), p),
                                         _fmod(_mul(c2, inv_c2), p)]
                seed_control.shuffle(ratio_encoding, "pivot_batch_modp", self.roleNumber, pidx)
                mmb_pairs[pidx] = [ratio_encoding, []]
        return mmb_pairs

    def _mmb_roundtrip(self, mmb_pairs, use_ec, p):
        """
        Ship one comparator batch through the MMB worker chain, await flags.

        Honors FEDTOPK_MMB_SUB_BATCH for pipelining across workers and uses
        the binary mmb_codec on mod-p payloads. Returns (flags, comm_seconds).
        """
        if not mmb_pairs:
            return [], 0.0

        sub_batch_sz = int(os.environ.get('FEDTOPK_MMB_SUB_BATCH', '0'))
        if sub_batch_sz <= 0 or sub_batch_sz >= len(mmb_pairs):
            sub_batches = [mmb_pairs]
        else:
            sub_batches = [mmb_pairs[i:i + sub_batch_sz]
                           for i in range(0, len(mmb_pairs), sub_batch_sz)]
        n_sub = len(sub_batches)

        has_mixnet = hasattr(self, 'Mixnet') and hasattr(self, 'ElGamalInfo')
        for sb in sub_batches:
            if has_mixnet:
                sb_out = self.Mixnet.MultiplicativeMixnetBatch(self, sb)
            else:
                sb_out = sb
            if use_ec:
                self.SendData(self.roleNumber, self.roleNumber, 'MMB',
                              encode_ec_mmb_batch(sb_out), True, 1)
            else:
                self.SendData(self.roleNumber, self.roleNumber, 'MMB',
                              encode_mmb_batch(sb_out, p), True, 1)

        t_comm_start = time.time()
        self._mmb_pending_flags = []
        self.connection_count, self.exp_connects = 0, n_sub
        self.RcvData()
        t_comm = time.time() - t_comm_start

        flags = self._mmb_pending_flags
        self._mmb_pending_flags = None
        if not isinstance(flags, list) or any(not isinstance(f, bool) for f in flags):
            raise RuntimeError(
                f'[QS] Invalid MMB flags: type={type(flags).__name__}'
            )
        return flags, t_comm

    def _ensure_refresh_mask_pool(self, initial_size=None, num_threads=None, block=True):
        """
        Warm up this worker's offline re-randomization mask pool.

        Idempotent: returns the existing pool if already initialized.
        Gated by env FEDTOPK_ENABLE_MASK_POOL=1 and the Cython kernels
        (is_mask_pool_available()). Pool is worker-private; sharing masks
        across workers would break unlinkability.

        Args:
            initial_size: Number of masks to precompute. Defaults to
                FEDTOPK_MASK_POOL_SIZE env var or 30000.
            num_threads: OpenMP thread count (defaults to cpu_count()).
            block: If True, block until the initial pool is ready. Otherwise
                kick off precompute in the background.

        Returns:
            The MaskPool instance (or None if feature is disabled / unavailable).
        """
        if os.environ.get("FEDTOPK_ENABLE_MASK_POOL", "0") != "1":
            return None
        if getattr(self, 'refresh_mask_pool', None) is not None:
            pool = self.refresh_mask_pool
            if (
                block
                and getattr(pool, 'remaining', 0) <= 0
                and not getattr(pool, 'is_refilling', False)
                and hasattr(pool, 'precompute')
            ):
                t0 = time.time()
                pool.precompute(initial_size)
                self._record_offline_time(time.time() - t0)
            return pool
        if getattr(self, 'ElGamalInfo', None) is None or getattr(self.ElGamalInfo, 'p', None) is None:
            return None
        # Guard against simplified harnesses / partial worker init.
        if getattr(self.ElGamalInfo, 'k', None) is None or getattr(self.ElGamalInfo, 'g', None) is None:
            return None
        if not hasattr(self, 'ElGamalPubKeys') or not hasattr(self, 'numberWorkers'):
            return None

        if num_threads is None:
            import multiprocessing as _mp
            num_threads = _mp.cpu_count()

        if initial_size is None:
            initial_size = int(os.environ.get("FEDTOPK_MASK_POOL_SIZE", "30000"))

        if isinstance(self.ElGamalInfo, ECElGamal):
            try:
                from security.ec_elgamal import ECMaskPool
            except Exception as exc:
                log.warning(f'[MaskPool] EC import failed at proc {self.roleNumber}: {exc}')
                return None

            try:
                k_all = self.ElGamalInfo.k.copy()
                for w in range(self.numberWorkers - 1):
                    k_all = k_all + self.ElGamalPubKeys[w].k
            except (IndexError, AttributeError, TypeError):
                return None

            pool = ECMaskPool(
                k_all,
                self.ElGamalInfo.p,
                num_threads=num_threads,
                worker_id=self.roleNumber,
            )
            self.refresh_mask_pool = pool

            log.info(
                f'[MaskPool] EC warm-up at proc {self.roleNumber}: size={initial_size}, '
                f'threads={num_threads}, block={block}'
            )
            t0 = time.time()
            if block:
                pool.precompute(initial_size)
                self._record_offline_time(time.time() - t0)
                log.info(
                    f'[MaskPool] EC warm-up complete at proc {self.roleNumber}: '
                    f'{initial_size} masks in {time.time()-t0:.2f}s'
                )
            else:
                pool.refill_async(initial_size)
                log.info(f'[MaskPool] EC async warm-up kicked off at proc {self.roleNumber}')
            return pool

        try:
            from fastmixnet import is_mask_pool_available
            from fastmixnet.mask_pool import MaskPool
        except Exception as exc:
            log.warning(f'[MaskPool] import failed at proc {self.roleNumber}: {exc}')
            return None
        if not is_mask_pool_available():
            return None

        # Aggregated public key = prod(all workers' pub keys) mod p.
        try:
            k_all = self.ElGamalInfo.k
            for w in range(self.numberWorkers - 1):
                pk = self.ElGamalPubKeys[w]
                pk_k = pk.k if hasattr(pk, 'k') else pk[1]
                k_all = gmpy2.f_mod(k_all * pk_k, self.ElGamalInfo.p)
        except (IndexError, AttributeError, TypeError):
            return None

        pool = __import__('fastmixnet').mask_pool.MaskPool(
            p=self.ElGamalInfo.p, g=self.ElGamalInfo.g, k_all=k_all,
            num_threads=num_threads, worker_id=self.roleNumber,
        )
        self.refresh_mask_pool = pool

        log.info(
            f'[MaskPool] warm-up at proc {self.roleNumber}: size={initial_size}, '
            f'threads={num_threads}, block={block}'
        )
        t0 = time.time()
        if block:
            pool.precompute(initial_size)
            self._record_offline_time(time.time() - t0)
            log.info(
                f'[MaskPool] warm-up complete at proc {self.roleNumber}: '
                f'{initial_size} masks in {time.time()-t0:.2f}s'
            )
        else:
            pool.refill_async(initial_size)
            log.info(f'[MaskPool] async warm-up kicked off at proc {self.roleNumber}')
        return pool

    def _refresh_partition(self, entries):
        """
        Multi-hop RefreshMixnet on a partition during quick-select.

        Moderator performs a local RefreshMixnetBatch (permute + re-randomize),
        then forwards the batch through the worker chain via the 'RF' code.
        The last worker sends the fully shuffled + re-randomized batch back to
        the moderator, which picks it up in self._rf_pending.
        """
        if len(entries) <= 1:
            return list(entries)

        use_ec = isinstance(self.ElGamalInfo, ECElGamal)
        refreshed = self.Mixnet.RefreshMixnetBatch(self, entries)

        if self.roleNumber == (self.numberParticipants - 1):
            return refreshed

        self._rf_pending = None
        rf_out = refreshed
        if self.security_level == 'secure':
            if use_ec:
                rf_out = encode_ec_entry_batch(refreshed)
            else:
                rf_out = encode_entry_batch(refreshed, self.ElGamalInfo.p)
        self.SendDirect(self.roleNumber, self.roleNumber + 1, 'RF', rf_out, 1)
        self.connection_count, self.exp_connects = 0, 1
        self.RcvData()
        result = self._rf_pending
        self._rf_pending = None
        if result is None:
            raise RuntimeError('[QS] RefreshMixnet chain returned no data')
        return result

    #  Deprecated: Use comparativemixnetscore function instead
    def genDistRandNum(self):
        if not self.randNumInitFlag:
            if self.roleNumber == (self.numberParticipants - 1):
                self.PaillierSend        = paillier_send()
                self.PaillierSend.pkey   = self.PaillierInfo.get_pkey()
                self.u_half     = self.PaillierSend.pkey.u // 2 // self.numberWorkers
            else:
                self.u_half     = self.PaillierPubKeys[0].pkey.u // 2 // self.numberWorkers      # Upper half of the largest value it can be without breaking the mod in either encryption scheme
            
            # Generate initial random number
            self.randNumInit        = gmpy2.mpz_random(rand, self.u_half) + self.u_half          # Guarantee it is in the upper half of the possible range...
            self.Gamma              += self.randNumInit

            # Encrypt with Paillier
            if self.roleNumber == (self.numberParticipants - 1):
                r_p                 = Paillier.gen_r(self.PaillierHelper, self.PaillierSend.pkey)
                enc_ele_tmp_p       = Paillier.encrypt(self.PaillierHelper, self.randNumInit, pkey=self.PaillierSend.pkey, r=r_p)
            else:
                r_p                 = Paillier.gen_r(self.PaillierHelper, self.PaillierPubKeys[0].pkey)
                enc_ele_tmp_p       = Paillier.encrypt(self.PaillierHelper, self.randNumInit, pkey=self.PaillierPubKeys[0].pkey, r=r_p)

            # Encrypt with own EG key
            s_1             = gmpy2.mpz_random(rand, self.ElGamalInfo.p) + 1
            gr_s1, m_s1     = ElGamal.encrypt(self.ElGamalInfo, enc_ele_tmp_p, self.ElGamalInfo.k, s_1)

            # Encrypt with other workers keys (if applicable)
            for EGPubKey in self.ElGamalPubKeys:
                if EGPubKey[0] >= self.roleNumber:
                    _, m_s1     = ElGamal.encrypt(self.ElGamalInfo, m_s1, EGPubKey[1], s_1)            

            # Set flag to mark first pass through...
            self.randNumInitFlag    = True

            # Set sum value
            self.sum_val = [gr_s1, m_s1]

            # Send initial number to determine Gamma
            # Change to manager queue (sender puts message in receiver's queue)
            # num_senders = 1
            # self.connection_count = 0
            # self.exp_connects = (self.roleNumber - self.numberParties)
            # if self.roleNumber > self.numberParties:
            #     print('RG rcv at proc: ' + str(self.roleNumber) + ', expected connections: ' + str(self.exp_connects))
            #     self.RcvData()
            #     print('RG rcv broke at proc: ' + str(self.roleNumber))

            # for role_num in range(self.numberParties, self.numberParticipants):
            #     if role_num != self.roleNumber:
            #         print('Sending random number to proc: ' + str(role_num) + ', from ' + str(self.roleNumber))
            #         self.SendData(self.roleNumber, role_num, 'RG', self.randNumInit, False, num_senders)

            # # Receive keys etc
            # self.connection_count = 0
            # self.exp_connects = (self.numberParticipants - self.roleNumber - 1)
            # if self.roleNumber < (self.numberParticipants - 1):
            #     print(f'RG rcv2 at proc: {self.roleNumber}')
            #     self.RcvData()

            for role_num in range(self.numberParties, self.numberParticipants):
                if role_num != self.roleNumber:
                    # self.manager.Queue()
                    get_queue_fxn_tmp = self.q(role_num)#.put([self.roleNumber, 'RG', self.randNumInit])
                    # print(f'num_participants = {self.manager.num_participants}')
                    # print(f'put_rg: {get_queue_fxn_tmp}')
                    # print(f'put_rg: {get_queue_fxn_tmp()}')
                    # log.debug(f'sending to queue at memory address {get_queue_fxn_tmp()}')
                    # Now using SendDirect instead of queue
                    self.SendDirect(self.roleNumber, role_num, 'RG', self.randNumInit, num_senders=1)
                    self.calc_data_size([self.roleNumber, 'RG', self.randNumInit])

            # Receive RG from other workers
            # log.debug(f'Receiving RG values for Gamma calculation')
            num_rg_expected = sum(1 for r in range(self.numberParties, self.numberParticipants) if r != self.roleNumber)
            for rcv_count in range(num_rg_expected):
                # Receive one RG message - RcvData automatically adds to self.Gamma
                self.connection_count = rcv_count
                self.exp_connects = rcv_count + 1
                self.RcvData()
                # RcvData processes 'RG' and accumulates into self.Gamma automatically

                    
            if self.roleNumber == (self.numberParticipants - 1):
                log.debug('Gamma = ' + str(self.Gamma) + ' and u = ' + str(self.PaillierSend.pkey.u) + ' and diff = ' + str(self.PaillierSend.pkey.u - self.Gamma) + ' at proc: ' + str(self.roleNumber))
            else:
                log.debug('Gamma = ' + str(self.Gamma))

            # # Send initial number to determine Gamma
            # num_senders = self.numberWorkers

            # for w in range(self.numberParties, self.numberParticipants):
            #     # print('sending to w: ' + str(w) + ', from ' + str(self.roleNumber))
            #     if w != self.roleNumber:
            #         print('Sending random number to proc: ' + str(w) + ', from ' + str(self.roleNumber))
            #         self.SendData(self.roleNumber, w, 'RG', self.randNumInit, False, num_senders)
        else:
            # print('GenDistRandNum else...')
            # Guarantee the newly generated random number will always be less than the initial
            self.randNum_tmp = gmpy2.mpz_random(rand, self.randNumInit - 1) + 1

            # Subtract
            send_CRS_unEnc = self.randNumInit - self.randNum_tmp

            # Set sum_val
            # Encrypt with Paillier
            if self.roleNumber == (self.numberParticipants - 1):
                r_p                 = Paillier.gen_r(self.PaillierHelper, self.PaillierSend.pkey)
                enc_ele_tmp_p       = Paillier.encrypt(self.PaillierHelper, self.randNum_tmp, pkey=self.PaillierSend.pkey, r=r_p)
            else:
                r_p                 = Paillier.gen_r(self.PaillierHelper, self.PaillierPubKeys[0].pkey)
                enc_ele_tmp_p       = Paillier.encrypt(self.PaillierHelper, self.randNum_tmp, pkey=self.PaillierPubKeys[0].pkey, r=r_p)

            # Encrypt with own EG key
            s_1             = gmpy2.mpz_random(rand, self.ElGamalInfo.p) + 1
            gr_s1, m_s1     = ElGamal.encrypt(self.ElGamalInfo, enc_ele_tmp_p, self.ElGamalInfo.k, s_1)

            # Encrypt with other workers keys (if applicable)
            for EGPubKey in self.ElGamalPubKeys:
                if EGPubKey[0] > self.roleNumber:
                    _, m_s1     = ElGamal.encrypt(self.ElGamalInfo, m_s1, EGPubKey[1], s_1)

            # Deprecated: Set sum_val
            sum_val_tmp = [1, 1]
            sum_val_tmp[0], sum_val_tmp[1]      = self.sum_val[0] * gr_s1, self.sum_val[1] * m_s1
            self.sum_val[0], self.sum_val[1]    = gmpy2.f_mod(sum_val_tmp[0], self.ElGamalInfo.p), gmpy2.f_mod(sum_val_tmp[1], self.ElGamalInfo.p)

            # Unencrypted check
            self.sum_val_noEnc  += self.randNum_tmp

            # Set send sum val (difference)
            # Encrypt with Paillier
            if self.roleNumber == (self.numberParticipants - 1):
                # print('Proc: ' + str(self.roleNumber) + ' encrypting with P1 key')
                r_p2                 = Paillier.gen_r(self.PaillierHelper, self.PaillierSend.pkey)
                enc_ele_tmp_p2       = Paillier.encrypt(self.PaillierHelper, send_CRS_unEnc, pkey=self.PaillierSend.pkey, r=r_p2)
            else:
                # print('Proc: ' + str(self.roleNumber) + ' encrypting with P2 key')
                r_p2                 = Paillier.gen_r(self.PaillierHelper, self.PaillierPubKeys[0].pkey)
                enc_ele_tmp_p2       = Paillier.encrypt(self.PaillierHelper, send_CRS_unEnc, pkey=self.PaillierPubKeys[0].pkey, r=r_p2)

            # Encrypt with other workers keys
            s_2             = gmpy2.mpz_random(rand, self.ElGamalInfo.p) + 1
            m_s2            = enc_ele_tmp_p2
            for EGPubKey in self.ElGamalPubKeys:
                if self.roleNumber == (self.numberParticipants - 1):
                    # Last worker encrypts with all EG keys
                    gr_s2, m_s2         = ElGamal.encrypt(self.ElGamalInfo, m_s2, EGPubKey[1], s_2)
                else:
                    # Other workers encrypt with EG keys from workers later in mixnet chain than them
                    if EGPubKey[0] > self.roleNumber:
                        gr_s2, m_s2     = ElGamal.encrypt(self.ElGamalInfo, m_s2, EGPubKey[1], s_2)

            # Last worker encrypt with own EG key
            if self.roleNumber == (self.numberParticipants - 1):
                gr_s2, m_s2     = ElGamal.encrypt(self.ElGamalInfo, m_s2, self.ElGamalInfo.k, s_2)

            # Store send value...
            self.sum_send_val = [gr_s2, m_s2, send_CRS_unEnc]

            # Send updated random number to next worker in chain...
            # Change to manager queue (sender puts message in receiver's queue)
            num_senders = 1

            if self.roleNumber == (self.numberParticipants - 1):
                destination_role_number = self.roles.index('moderator')
                # print(f'Sending RS at proc {self.roleNumber} to proc {destination_role_number}')
                self.SendData(self.roleNumber, destination_role_number, 'RS', self.sum_send_val, False, num_senders)
            else:
                # print(f'Sending RS at proc {self.roleNumber} to proc {self.roleNumber + 1}')
                self.SendData(self.roleNumber, self.roleNumber + 1, 'RS', self.sum_send_val, False, num_senders)

    def ProcessLoop(self):#barrier, barrier2, barrier3, barrier4, event):
        # Key Gen
        if self.security_level == 'secure':
            t_keygen = time.time()
            self.ElGamalInfo.key_gen()
            log.debug(f'[PERF] ElGamal key_gen took {time.time() - t_keygen:.5f}s at proc: {self.roleNumber}')

        # Initialize socket connection
        # Only connect to manager if using manager transport (not gRPC)
        if self.transport_kind == "manager":
            self.connect_to_manager()
        t_setup_socket = time.time()
        self.SetupSocket()#barrier)
        log.debug(f'[PERF] SetupSocket took {time.time() - t_setup_socket:.5f}s at proc: {self.roleNumber}')

        # Distribute public keys
        if self.security_level == 'secure':
            t_distkeys = time.time()
            self.DistributeKeys()
            log.debug(f'[PERF] DistributeKeys (outer call) took {time.time() - t_distkeys:.5f}s at proc: {self.roleNumber}')

        # Wait for all parties/workers to get to this point (only in manager mode)
        if self.transport_kind == "manager":
            try:
                # log.debug('Waiting at key barrier proc: ' + str(self.roleNumber))
                self.manager.wait0().wait()#barrier2.wait()
            except BrokenBarrierError:
                pass

        # Connect/key exchange time
        elapsed_time = round(time.time() - self.startTime, 5)
        log.debug(f'Elapsed time KEY/SETUP: {elapsed_time}')
        # Record KEY/SETUP duration so it can be excluded from online elapsed time.
        self._key_setup_elapsed = elapsed_time

        # Ensure the MaskPool is fully warmed up before the online phase begins.
        #
        # Three scenarios handled here:
        #  (a) No pool yet: create it and block until filled (Workers 1 & 2 typical path
        #      when early-async in DistributeKeys was not triggered yet).
        #  (b) Pool object exists from an early async warmup triggered inside
        #      DistributeKeys (all workers when "EK convergence" fires early):
        #      join the background refill thread so we block until the async fill
        #      finishes, then ensure_available tops up any shortfall.
        #  (c) Pool fully ready (Worker-3 whose async warmup finished long ago):
        #      both calls return immediately.
        if self.security_level == 'secure':
            import multiprocessing as _mp
            _warm_threads = int(os.environ.get("FEDTOPK_MMB_THREADS", str(_mp.cpu_count())))
            _target_size = int(os.environ.get("FEDTOPK_MASK_POOL_SIZE", "30000"))
            pool = self._ensure_refresh_mask_pool(block=True, num_threads=_warm_threads)
            if pool is not None:
                # Join any in-progress async refill so we don't race with it.
                _refill_t = getattr(pool, '_refill_thread', None)
                if _refill_t is not None and _refill_t.is_alive():
                    t0 = time.time()
                    _refill_t.join()
                    self._record_offline_time(time.time() - t0)
                # Top up any remaining gap (no-op if already full).
                if pool.remaining < _target_size:
                    t0 = time.time()
                    pool.ensure_available(_target_size, refill_chunk=_target_size)
                    self._record_offline_time(time.time() - t0)
                log.info(
                    f'[MaskPool] ready at proc {self.roleNumber}: '
                    f'remaining={pool.remaining}'
                )

        # Receive query weights
        # Now using RcvData instead of queue access
        self.connection_count = 0
        self.exp_connects = 1
        self.RcvData(expected_msg_codes=('QW',))
        # RcvData automatically processes 'QW' message and sets self.queryWeights and self.k
        
        # Initialize ID_store now that we have k
        if self.security_level == 'secure' and self.ID_store is None:
                self.ID_store = MixnetSortedList(self, self.k)  
    
        # log.debug('Query weights rcv at proc: ' + str(self.roleNumber))

        if self.partitionScheme == 'horizontal':
            if self.security_level == 'secure':
                mmb_fast_enabled = os.environ.get("FEDTOPK_ENABLE_MMB_FAST", "0") == "1"
                refresh_fast_enabled = os.environ.get("FEDTOPK_ENABLE_REFRESH_FAST", "0") == "1"
                log.info(
                    '[CONFIG] Comparator: flag=True => lhs>rhs via '
                    'Lin–Tzeng ratio test (One(lhs)/Zero(rhs) == 1); sort swaps on True for ascending; '
                    f'mmb_fast={"on" if mmb_fast_enabled else "off"}, '
                    f'refresh_fast={"on" if refresh_fast_enabled else "off"}'
                )
            # [OPTIMIZED] Increase batch size for better parallelization efficiency
            # Original: k * numberParties (e.g., 16 * 3 = 48)
            # New: Allow larger batches to maximize RefreshMixnetBatch parallelization
            # For k=16, numParties=3: batchSize = 48 (all entries from all parties)
            # We can optionally increase this if we want to process multiple rounds together
            base_batch_size = self.k * self.numberParties
            # Allow environment variable to override batch size for testing/optimization
            batch_multiplier = int(os.environ.get("FEDTOPK_BATCH_MULTIPLIER", "1"))
            self.batchSize = base_batch_size * batch_multiplier
            log.debug(f'[PERF] batchSize set to {self.batchSize} (base={base_batch_size}, multiplier={batch_multiplier}) at proc: {self.roleNumber}')
            
            # [FIX] Check if msg_store already has a full batch (race condition: KV arrived before batchSize was set)
            if hasattr(self, 'msg_store') and len(self.msg_store) >= self.batchSize:
                log.debug(f'[DIAG] batchSize set, checking msg_store: {len(self.msg_store)} entries (batchSize={self.batchSize}) at proc: {self.roleNumber}')
                # Trigger processing by calling RcvData's KV handler logic
                # This is a workaround - the actual processing will happen in RcvData when it checks batchSize
                # We just ensure batchSize is set so the check will pass
            
            # Wait for all parties/workers to get to this point
            if self.transport_kind == "manager":
                try:
                    # log.debug('Waiting at entry barrier, proc: ' + str(self.roleNumber))
                    self.manager.wait0().wait()#barrier2.wait()
                    # log.debug('Entry barrier broken, proc: ' + str(self.roleNumber))
                except BrokenBarrierError:
                    pass
            # Moderator receive encrypted values (mixnet refresh round)
            if self.role == 'moderator':
                self.connection_count, self.exp_connects = 0, self.numberParties + 1
                expected_online_msgs = ('ST', 'KV', 'KM')
            # last worker in mixnet
            elif self.roleNumber == (self.numberParticipants - 1):
                self.connection_count, self.exp_connects = 0, 1
                expected_online_msgs = ('KV',)
            else:
                self.connection_count, self.exp_connects = 0, 1
                expected_online_msgs = ('KV',)
            self.RcvData(expected_msg_codes=expected_online_msgs)

            # Moderator has all data after refresh round
            if self.role == 'moderator':
                if self.security_level == 'secure':
                    self.topKreturn     = self.quickSelect(self.aggregateTopK[0])

                    # Select top-k, decryption round to return to parties...
                    query_return = []
                    for ind in range(0, self.k):
                        query_return.append(self.topKreturn[-(ind + 1)].ID)
                    mix_input       = self.DecryptionMixnet(query_return)
                    num_senders     = 1
                    self.SendData(self.roleNumber, 0, 'QR', mix_input, True, num_senders)
                elif self.security_level == 'nonsecure':
                    # In nonsecure mode, sort by value directly (no encryption needed)
                    # aggregateTopK[0] contains the list of entries
                    sorted_data = sorted(self.aggregateTopK[0], key=lambda x: x.value)
                    self.topKreturn = sorted_data
                    
                    # Select top-k IDs to return to parties
                    query_return = []
                    for ind in range(0, self.k):
                        # Get the largest k values (from the end of sorted list)
                        query_return.append(self.topKreturn[-(ind + 1)].noEncID)
                    
                    # No encryption/decryption needed in nonsecure mode
                    num_senders = 1
                    self.SendData(self.roleNumber, 0, 'QR', query_return, True, num_senders)
            else:
                self.RcvStatus = True
                while self.RcvStatus:
                    self.connection_count, self.exp_connects = 0, 1
                    self.RcvData()
        elif self.partitionScheme == 'vertical':
            # Wait for all parties/workers to get to this point
            if self.transport_kind == "manager":
                try:
                    # log.debug('Waiting at post QW barrier, proc: ' + str(self.roleNumber))
                    self.manager.wait0().wait()#barrier2.wait()
                    # log.debug('QW barrier broken at proc: ' + str(self.roleNumber))
                except BrokenBarrierError:
                    pass

            # Query weight exchange time
            elapsed_time = round(time.time() - self.startTime, 5)
            log.debug(f'Elapsed time QW: {elapsed_time}')

            # --- Online timer starts here ---
            # KEY/SETUP (key distribution + key share) and MaskPool warm-up
            # are offline phases. The online elapsed time is measured from this
            # point. We save the pre-online warmup accumulator for reporting,
            # then reset so only post-start warmups are subtracted from online.
            self._precompute_warmup_elapsed = getattr(self, 'offline_time_total', 0.0)
            self.online_start_time = time.time()
            self.offline_time_total = 0.0  # reset: only count warmups from here onward

            # Initialize consistent random sum
            # if self.security_level == 'secure':
                # Generate random number
                # self.genDistRandNum()

                # Wait for all parties/workers to get to this point
                # try:
                    # log.debug('Waiting at post-GenDistRandNum proc: ' + str(self.roleNumber))
                    # self.manager.wait0().wait()#barrier2.wait()
                # except BrokenBarrierError:
                    # pass

                # Connect/key exchange time
                # elapsed_time = round(time.time() - self.startTime, 5)
                # log.debug(f'Elapsed time GenDistRandNum: {elapsed_time}')

            log.debug('Workers entered algo at proc: ' + str(self.roleNumber))

            # Moderator process loop
            if self.role == 'moderator':
                # self.manager = manager
                # self.barrier2 = barrier2
                # self.barrier3 = barrier3
                self.batchSize = self.numberParties
                while True:
                    self.RcvStatus = True
                    # Rcv TA from parties
                    # for p in range(self.numberParties + 1):
                    #     self.connection_count, self.exp_connects = 0, 1
                    #     self.RcvData()
                        # get_queue_fxn_tmp = getattr(self.manager, 'get_q' + str(self.roleNumber))
                        # msg_rcv = get_queue_fxn_tmp().get()
                        # msg_from = msg_rcv[0]
                        # msg_id = msg_rcv[1]
                        # msg_data = msg_rcv[2]

                        # print(f'msg_id = {msg_id}')

                        # if msg_id == 'TA':
                        #     for msg_tmp in msg_data:
                        #         self.msg_store.append(msg_tmp)

                        #     if len(self.msg_store) >= self.batchSize:
                        #         if self.security_level == 'secure':
                        #             mix_msg_data = self.AdditiveMixnetTA(self.msg_store)
                        #         elif self.security_level == 'nonsecure':
                        #             # Sum input values
                        #             sum_val = 0
                        #             for msg in self.msg_store:
                        #                 sum_val += msg.value
                        #             mix_msg_data = sum_val
                        #         num_senders = 1
                        #         # self.SendData(self.roleNumber, self.roleNumber + 1, 'TA', mix_msg_data, True, num_senders)
                        #         get_queue_fxn_tmp = getattr(self.manager, 'get_q' + str(self.roleNumber + 1))
                        #         get_queue_fxn_tmp().put([self.roleNumber, 'TA', mix_msg_data])
                        #         self.msg_store = []
                        #         self.sum_val = [1, 1]
                        #         # print('sum_val = ' + str(self.sum_val) + ' at proc: ' + str(self.roleNumber))
                        #         self.sum_val_noEnc = 0
                        #         # self.genDistRandNum()
                        # elif msg_id == 'TM':
                        #     # print('Msg: TM, proc: ' + str(self.roleNumber))
                        #     test_sum = 0
                        #     if self.security_level == 'secure':
                        #         for msg_tmp in msg_data:
                        #             # print('TM')
                        #             # print(msg_tmp.ID)
                        #             if msg_tmp.ID == 'TA':
                        #                 self.TA = msg_tmp.encValue
                        #                 log.debug('TA = ' + str(self.TA))
                        #             else:
                        #                 # self.ID_store.append(msg_tmp)
                        #                 # print(self.ID_store)
                        #                 test_sum += msg_tmp.value
                        #                 # print('msg value: ' + str(msg_tmp.value))
                        #     elif self.security_level == 'nonsecure':
                        #         log.debug(msg_data)
                        #         self.TA = msg_data

                            # if self.security_level == 'secure':
                            #     # Send and receive RS
                            #     self.genDistRandNum()
                            #     self.connection_count, self.exp_connects = 0, 1
                            #     self.RcvData()

                            # # Wait after TA
                            # try:
                            #     log.debug('waiting at proc after TA: ' + str(self.roleNumber))
                            #     # print(self.barrier2.parties)
                            #     # print(self.barrier2.n_waiting)
                            #     self.manager.wait1().wait()#self.barrier3.wait()
                            #     self.checkID_barrier    = False
                            #     self.checkTA_barrier    = False
                            #     self.countIDs           = 0
                            #     # self.barrier2.reset()
                            # except BrokenBarrierError:
                            #     log.debug('barrier3 err')
                            #     pass
                    print(f"self.RcvStatus = {self.RcvStatus} and self.checkTA = {self.checkTA}")
                    while self.RcvStatus and self.checkTA:
                        self.connection_count, self.exp_connects = 0, 1
                        self.RcvData()

                    # Step 4, check scores against threshold
                    # kCount = 0)

   
                    if self.thresholdCheck and self.security_level == 'secure':
                        query_return = self.ID_store.get_top_k()
                    elif self.thresholdCheck and self.security_level == 'nonsecure':
                        query_return = self.ID_store[:self.k]
                    else:
                        query_return = []
 
                    # for entry_tmp in comp_vals: #self.aggregateTopK[unique_inds]:
                        # print('compare to k vals')
                        # log.debug(f'ID = {entry_tmp.noEncID}, val - Gamma = {entry_tmp.encValue - self.Gamma}, TA - Gamma = {self.TA - self.Gamma}')
                        # if entry_tmp.encValue > self.TA: # - self.Gamma:
                        #     kCount += 1

                    # Distribute query return or repeat algorithm
                    num_senders = 1
                    if len(query_return) == 0:
                        for p in range(self.numberParties):
                            # self.SendData(self.roleNumber, p, 'TR', [], False, num_senders)
                            # Queue replace - now using SendDirect
                            self.SendDirect(self.roleNumber, p, 'TR', [], num_senders=1)
                            self.calc_data_size([self.roleNumber, 'TR', []])
                        self.checkTA = True
                        self.numRounds += 1
                    else:
                        # self.aggregateTopK.sort(reverse=True)
                        query_return_IDs    = []

                        for entry in query_return: #self.aggregateTopK:
                            if self.security_level == 'secure':
                                query_return_IDs.append(entry.ID)
                            elif self.security_level == 'nonsecure':
                                query_return_IDs.append(entry.noEncID)
                        num_senders = 1
                        
                        if self.security_level == 'secure':
                            mix_query_return = self.DecryptionMixnet(query_return_IDs)
                        elif self.security_level == 'nonsecure':
                            mix_query_return = query_return_IDs
                        self.SendData(self.roleNumber, 0, 'QR', mix_query_return, True, num_senders) # Will send to all parties...
                        break
                    log.debug('Moderator begining next round...')
            else:
                # # Queue TA rcv
                # get_queue_fxn_tmp = getattr(self.manager, 'get_q' + str(self.roleNumber))
                # msg_rcv = get_queue_fxn_tmp().get()
                # msg_from = msg_rcv[0]
                # msg_id = msg_rcv[1]
                # msg_data = msg_rcv[2]

                # print(f'msg_id = {msg_id}')

                # if msg_id == 'TA':
                #     if self.roleNumber < (self.numberParticipants - 1) and self.roleNumber > self.numberParties:
                #         if self.security_level == 'secure':
                #             mix_msg_data = self.AdditiveMixnetTA(msg_data)
                #         elif self.security_level == 'nonsecure':
                #             mix_msg_data = msg_data
                #         num_senders = 1
                #         print(f"Sending TA opt 2q at proc: {self.roleNumber}")
                #         # self.SendData(self.roleNumber, self.roleNumber + 1, 'TA', mix_msg_data, True, num_senders)
                #         get_queue_fxn_tmp = getattr(self.manager, 'get_q' + str(self.roleNumber + 1))
                #         get_queue_fxn_tmp().put([self.roleNumber, 'TA', mix_msg_data])
                #         self.sum_val = [1, 1]
                #         # print('sum_val = ' + str(self.sum_val) + ' at proc: ' + str(self.roleNumber))
                #         self.sum_val_noEnc = 0
                #         # self.genDistRandNum()
                #     # If last worker, send to moderator...
                #     elif self.roleNumber == (self.numberParticipants - 1):
                #         if self.security_level == 'secure':
                #             mix_msg_data = self.AdditiveMixnetTA(msg_data)
                #         elif self.security_level == 'nonsecure':
                #             mix_msg_data = msg_data
                #         num_senders             = 1
                #         destination_role_number = self.roles.index('moderator')
                #         print(f"Sending TM opt 3 at proc: {self.roleNumber}")
                #         # self.SendData(self.roleNumber, destination_role_number, 'TM', mix_msg_data, True, num_senders)
                #         get_queue_fxn_tmp = getattr(self.manager, 'get_q' + str(destination_role_number))
                #         get_queue_fxn_tmp().put([self.roleNumber, 'TM', mix_msg_data])
                #         self.sum_val = [1, 1]
                #         # print('sum_val = ' + str(self.sum_val) + ' at proc: ' + str(self.roleNumber))
                #         self.sum_val_noEnc = 0
                #     # else:
                #         # self.aggregateTopK.append(msg_data)
                print(f"Rcv status before while loop at proc: {self.roleNumber}")
                self.RcvStatus = True
                while self.RcvStatus:
                    self.connection_count, self.exp_connects = 0, 1
                    self.RcvData()
                # log.debug('Rcv broke at proc: ' + str(self.roleNumber))

        # Print end time
        if self.role == 'moderator':
            t_end        = time.time()
            key_setup_s  = getattr(self, '_key_setup_elapsed', 0.0)
            # warmup that happened BEFORE online_start_time (reported as offline)
            precompute_s = getattr(self, '_precompute_warmup_elapsed', 0.0)
            # any residual warmup that fell INSIDE the online window
            residual_warmup_s = getattr(self, 'offline_time_total', 0.0)
            wall_total_s = t_end - self.startTime
            if hasattr(self, 'online_start_time'):
                online_elapsed = (t_end - self.online_start_time) - residual_warmup_s
            else:
                online_elapsed = wall_total_s - key_setup_s - precompute_s - residual_warmup_s
            total_warmup_s = precompute_s + residual_warmup_s

            # ── Academic protocol timing ────────────────────────────────────
            # Per-query "protocol online" cost starts at the FIRST full KV batch
            # (when all parties' data enters the secure shuffle pipeline) and ends
            # when the final result is ready.  KeyDistribution is offline (1-time
            # setup amortizable over many queries); MaskPool precomputation is also
            # offline.  This is the number that should appear in paper evaluations.
            if hasattr(self, 'protocol_start_time'):
                protocol_online_s = t_end - self.protocol_start_time
            else:
                protocol_online_s = online_elapsed  # fallback if marker not set

            log.info(
                f'[E2E] wall={wall_total_s:.3f}s  '
                f'key_setup={key_setup_s:.3f}s (offline)  '
                f'maskpool_warmup={total_warmup_s:.3f}s (offline)  '
                f'online={online_elapsed:.3f}s  '
                f'protocol_online={protocol_online_s:.3f}s'
            )
            log.info(
                f'[PROTOCOL] Breakdown: '
                f'kv_shuffle_chain≈{(protocol_online_s - getattr(self, "_sort_total_s", 0.0)):.3f}s  '
                f'sort={getattr(self, "_sort_total_s", 0.0):.3f}s  '
                f'total_protocol={protocol_online_s:.3f}s'
            )
            log.debug("--- %s seconds (online) ---" % round(online_elapsed, 5))
            log.debug('Number of TA rounds required: ' + str(self.numRounds))
        else:
            log.debug('Worker: ' + str(self.roleNumber) + ', finished process loop!')

        log.debug('Proc ' + str(self.roleNumber) + ' sent ' + str(self.CommunicationMB) + ' total bytes of data')
        
        # Clean up TA thread pool resources
        if hasattr(self, 'cleanup_ta_thread_pool'):
            self.cleanup_ta_thread_pool()

        if self.roleNumber == (self.numberParticipants - 1) and self.transport_kind == "manager":
            self.manager.set().set()
        
        # Clean up resources
        self.cleanup()
        log.debug('Proc ' + str(self.roleNumber) + ' has terminated')


def setupWorker(unitTest=False):
    # Start time
    start_time = time.time()
    start_time = time.time()

    # try:
    # Handle inputs (add partitioning scheme and security level...)
    dataset          = sys.argv[1]
    norm_type        = sys.argv[2]
    query_weights_in = sys.argv[3]
    k_in             = sys.argv[4]
    num_parties      = int(sys.argv[5])
    num_workers      = int(sys.argv[6])
    partition_scheme = sys.argv[7]
    security_level   = sys.argv[8]
    role_number      = int(sys.argv[9])
    address_list     = sys.argv[10]
    log.debug('Worker set using inputs...')
    # except:
    #     print('Using default inputs...')
    #     dataset          = 'wine_quality'
    #     query_weights_in = '1, 1, 1, 1, 1, 1, 1, 1, 1'
    #     k_in             = '4'
    #     num_parties      = 3
    #     num_workers      = 3
    #     partition_scheme = 'vertical'
    #     security_level   = 'secure'
    #     role_number      = num_parties

    # Check for and remove added comma
    # if ',' in k_in:
    #     k_in = k_in[:-1]

    # # Parse query weights
    # query_weights = []

    # for i in query_weights_in.split(', '):
    #     query_weights.append(float(i))

    # Initialize party inputs
    num_participants    = num_parties + num_workers
    role_numbers        = list(range(num_participants))

    # Parse address list using unified addressing helper
    from addressing import parse_address_list, debug_address_mapping
    
    address_roots = address_list.split(',')
    allAddresses, roles = parse_address_list(address_roots, num_parties, num_workers)
    
    # Debug output
    import logging
    log.debug(debug_address_mapping(address_roots, allAddresses, roles, num_parties, num_workers))

    # Initialize query
    # QueryWeights    = np.array(query_weights)
    k               = int(k_in)

    # Define security environment — overridable via environment for benchmarking
    e_key_len   = int(os.environ.get("FEDTOPK_EG_KEY_LEN", "224"))    # NIST recommended: 224  (160 for compare to SECYAN)
    e_bit_len   = int(os.environ.get("FEDTOPK_EG_BIT_LEN", "2048"))   # NIST recommended: 2048 (1024 for compare to SECYAN)
    log.info(f'[CONFIG] ElGamal key_len={e_key_len}, bit_len={e_bit_len}')

    if security_level == 'secure':
        t_elgamal_start = time.time()
        if partition_scheme == 'horizontal':
            eg_worker_info = ECElGamal()
            log.info('[CONFIG] Using EC-ElGamal P-256 for horizontal mode')
        else:
            eg_worker_info = ElGamal(e_key_len, e_bit_len)
        log.debug(f'ElGamal construction took {time.time() - t_elgamal_start:.5f}s')

        if partition_scheme == 'vertical':
            # Add check on Paillier group length
            p_bit_len   = int(np.sqrt(2048))
            pa01        = Paillier(p_bit_len)
            count       = 0
            eg_p        = eg_worker_info.p

            while True:
                pa01.key_gen()
                pa_lim = pa01.usquare ** (num_parties + (3 * num_workers))
                if ((num_parties + (2 * num_workers)) * pa01.usquare) < eg_p:
                    ratio01 = (num_parties + 1) * pa01.usquare / eg_p
                    ratio02 = (pa01.usquare ** (num_parties + 1)) / eg_p
                    break
                elif count == 10:
                    break
                log.debug('key gen count: ' + str(count))
                count += 1

    # Initialize communication envrionment
    # lock = Lock()                   # This will likely not scale well to distributed system...
    # Transport selection:
    # - default: vertical uses manager queues; horizontal uses gRPC (multi-host friendly)
    # - override: set FEDTOPK_TRANSPORT=manager|grpc
    transport_kind = os.environ.get("FEDTOPK_TRANSPORT")
    if not transport_kind:
        transport_kind = "grpc" if partition_scheme == "horizontal" else "manager"
    CE = CommunicationEnvironment(allAddresses, num_parties, num_workers, roles, transport_kind=transport_kind)  # , lock

    # Specify data location and partitions
    if dataset == 'raisin':
        file_path = './raisin_preprocess_norm_l1.csv'
    elif dataset == 'housing':
        file_path = './housing_preprocess_norm_l1.csv'
    elif dataset == 'dry_bean':
        file_path = './drybean_preprocess_norm_l1.csv'
    elif dataset == 'wine_quality':
        file_path = './winequality_preprocess_norm_l1.csv'
    elif dataset == 'shuttle':
        file_path = './shuttle_preprocess_norm_l1.csv'

    # Check output top-k IDs
    # cols            = list(pd.read_csv(file_path, nrows = 1))
    # data_series_tmp = pd.read_csv(file_path)
    # data_series_tmp.index += 1
    # scores_tmp      = data_series_tmp * QueryWeights
    # db_len          = len(scores_tmp)

    # expected_scores = scores_tmp.sum(axis=1).sort_values(ascending=False)[:k]
    # expected_ids    = list(expected_scores.index)
    # print(expected_scores)
    # print(expected_ids)

    # Initialize parties (Inputs: Role number, role, partition scheme, communication environment)
    # if role_number < num_parties:
    # if role_number == 1:
    #     partyRole = Party(role_numbers[role_number], roles[role_number], partition_scheme, security_level, CE, QueryWeights, k, startTime = start_time)
    # else:
    #     partyRole = Party(role_numbers[role_number], roles[role_number], partition_scheme, security_level, CE, startTime = start_time)
    # if security_level == 'secure':
    #     partyRole.set_pir_params(db_len, e_bit_len)
    # else:
    # No need for eg_count indexing - each worker has its own ElGamal instance
    if role_number == (num_participants - 1):
        if partition_scheme == 'horizontal':
            if security_level == 'secure':
                worker_role = Worker(role_numbers[role_number], roles[role_number], partition_scheme, security_level, CE, eg_worker_info, startTime = start_time)
            else:
                worker_role = Worker(role_numbers[role_number], roles[role_number], partition_scheme, security_level, CE, None, startTime = start_time)
        elif partition_scheme == 'vertical':
            # Include Paillier key at moderator in vertical setup
            if security_level == 'secure':
                worker_role = Worker(role_numbers[role_number], roles[role_number], partition_scheme, security_level, CE, eg_worker_info, pa01, startTime = start_time)
            elif security_level == 'nonsecure':
                worker_role = Worker(role_numbers[role_number], roles[role_number], partition_scheme, security_level, CE, startTime = start_time)
    else:
        if security_level == 'secure':
            worker_role = Worker(role_numbers[role_number], roles[role_number], partition_scheme, security_level, CE, eg_worker_info, startTime = start_time)
        elif security_level == 'nonsecure':
            worker_role = Worker(role_numbers[role_number], roles[role_number], partition_scheme, security_level, CE, None, startTime = start_time)

    # Create multiprocessing
    if not unitTest:
        # barrier     = mp.Barrier(num_participants + 1) # All participants + main thread....
        # barrier2    = mp.Barrier(num_participants)     # All participants
        # barrier3    = mp.Barrier(num_participants - (num_workers - 1)) # All parties and one mixnet worker (moderator)
        # barrier4    = mp.Barrier(num_parties)
        # event       = mp.Event()

        # Execute protocol
        worker_role.ProcessLoop()#barrier, barrier2, barrier3, barrier4, event)
    else:
        return worker_role

if __name__ == '__main__':
    # log = logging.getLogger(f'role_{sys.argv[8]}')
    log = logging.getLogger('fedtopk')
    log.setLevel('DEBUG')
    t = datetime.datetime.now()
    os.makedirs('runtime/logging', exist_ok=True) # Config file, log path
    time_format = "%Y%m%d%T%H%M%S"

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt=time_format)
    fh = logging.FileHandler(filename=f'runtime/logging/role_{sys.argv[8]}_{t.strftime("TY%d%m%T%H%M%S")}.log')
    fh.setFormatter(formatter)
    log.addHandler(fh)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    log.addHandler(console)

    log.info('[RUNTIME] worker source=%s send_threads_env=%s seed=%s', os.path.abspath(__file__), os.environ.get('FEDTOPK_SEND_THREADS'), os.environ.get('FEDTOPK_SEED'))

    setupWorker()
