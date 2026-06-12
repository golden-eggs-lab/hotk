import numpy as np
import gmpy2
import secrets
from messages import EntryStorage
from security.elgamal import ElGamal
from security.paillier import Paillier
import random
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
import time
import os
import seed_control

log = logging.getLogger('fedtopk')

seed_control.seed_python_random("mixnet")
rand = seed_control.gmp_random_state("mixnet")

def _is_ec(workerClass):
    from security.ec_elgamal import ECElGamal
    return isinstance(workerClass.ElGamalInfo, ECElGamal)

class Mixnet():
    def __init__(self):
        pass

    # Horizontal step 1
    def RefreshMixnet(self, workerClass, msg_data):
        t_start = time.time()
        log.debug(f'[DIAG] RefreshMixnet entry: {len(msg_data)} entries at proc: {workerClass.roleNumber}')

        if _is_ec(workerClass):
            return self._RefreshMixnet_EC(workerClass, msg_data, t_start)

        output_message_tmp      = []
        t_id_total = 0
        t_zero_total = 0
        t_one_total = 0
        
        for entry_idx, entry_tmp in enumerate(msg_data):
            t_entry_start = time.time()
            
            if len(msg_data) > 10 and entry_idx % 10 == 0:
                log.debug(f'[DIAG] Processing entry {entry_idx}/{len(msg_data)} at proc: {workerClass.roleNumber}')            
            t_id_start = time.time()
            s_1             = gmpy2.mpz_random(rand, workerClass.ElGamalInfo.p) + 1
            ID_tmp          = entry_tmp.ID

            m_s1 = 1
            for w in range(workerClass.numberWorkers - 1):
                _, m_s1     = ElGamal.encrypt(workerClass.ElGamalInfo, m_s1, workerClass.ElGamalPubKeys[w].k, s_1)
            gr_s1, m_s1     = ElGamal.encrypt(workerClass.ElGamalInfo, m_s1, workerClass.ElGamalInfo.k, s_1)
            grm3, m_4       = ID_tmp[0] * gr_s1, ID_tmp[1] * m_s1
            grm3, m_4       = gmpy2.f_mod(grm3, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4, workerClass.ElGamalInfo.p)
            rand_msg        = [grm3, m_4]
            entry_tmp.ID = rand_msg
            t_id_total += time.time() - t_id_start

            t_zero_start = time.time()
            zero_encoding_out = []
            for encode_val in entry_tmp.ZeroEncoding:
                s_1             = gmpy2.mpz_random(rand, workerClass.ElGamalInfo.p) + 1
                enc_ele_tmp     = encode_val
                m_s1 = 1
                for w in range(workerClass.numberWorkers - 1):
                    _, m_s1     = ElGamal.encrypt(workerClass.ElGamalInfo, m_s1, workerClass.ElGamalPubKeys[w].k, s_1)
                gr_s1, m_s1     = ElGamal.encrypt(workerClass.ElGamalInfo, m_s1, workerClass.ElGamalInfo.k, s_1)
                grm3, m_4       = enc_ele_tmp[0] * gr_s1, enc_ele_tmp[1] * m_s1
                grm3, m_4       = gmpy2.f_mod(grm3, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4, workerClass.ElGamalInfo.p)
                rand_msg        = [grm3, m_4]
                zero_encoding_out.append(rand_msg)
            entry_tmp.ZeroEncoding = zero_encoding_out
            t_zero_total += time.time() - t_zero_start

            t_one_start = time.time()
            one_encoding_out = []
            for encode_val in entry_tmp.OneEncoding:
                s_1             = gmpy2.mpz_random(rand, workerClass.ElGamalInfo.p) + 1
                enc_ele_tmp     = encode_val
                m_s1 = 1
                for w in range(workerClass.numberWorkers - 1):
                    _, m_s1     = ElGamal.encrypt(workerClass.ElGamalInfo, m_s1, workerClass.ElGamalPubKeys[w].k, s_1)
                gr_s1, m_s1     = ElGamal.encrypt(workerClass.ElGamalInfo, m_s1, workerClass.ElGamalInfo.k, s_1)
                grm3, m_4       = enc_ele_tmp[0] * gr_s1, enc_ele_tmp[1] * m_s1
                grm3, m_4       = gmpy2.f_mod(grm3, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4, workerClass.ElGamalInfo.p)
                rand_msg        = [grm3, m_4]
                one_encoding_out.append(rand_msg)
            entry_tmp.OneEncoding = one_encoding_out
            t_one_total += time.time() - t_one_start
            
            output_message_tmp.append(entry_tmp)
            
            t_entry_elapsed = time.time() - t_entry_start
            if t_entry_elapsed > 0.5:
                log.debug(f'[DIAG] Entry {entry_idx} took {t_entry_elapsed:.5f}s at proc: {workerClass.roleNumber}')

        t_shuffle_start = time.time()
        perm_inds = list(range(len(msg_data)))
        seed_control.shuffle(perm_inds, "refresh_perm", workerClass.roleNumber)
        output_message = [output_message_tmp[i] for i in perm_inds]
        t_shuffle_elapsed = time.time() - t_shuffle_start
        
        t_total = time.time() - t_start
        log.debug(f'[DIAG] RefreshMixnet summary at proc: {workerClass.roleNumber}: total={t_total:.5f}s, ID={t_id_total:.5f}s, ZeroEnc={t_zero_total:.5f}s, OneEnc={t_one_total:.5f}s, shuffle={t_shuffle_elapsed:.5f}s')
        
        return(output_message)

    def _RefreshMixnet_EC(self, workerClass, msg_data, t_start, max_workers=None):
        """EC-ElGamal re-randomization: (R + s*G, S + s*Y_total)."""
        from security.ec_elgamal import refresh_entry_nolock, refresh_entry_with_masks_nolock
        k_all = workerClass.ElGamalInfo.k.copy()
        for w in range(workerClass.numberWorkers - 1):
            k_all = k_all + workerClass.ElGamalPubKeys[w].k
        order = workerClass.ElGamalInfo.p

        env_threads = os.environ.get("FEDTOPK_REFRESH_THREADS") or os.environ.get("FEDTOPK_MMB_THREADS")
        if max_workers is None and env_threads is not None:
            try:
                env_n = int(env_threads)
                if env_n > 0:
                    max_workers = env_n
            except Exception:
                pass
        if max_workers is None:
            max_workers = min(len(msg_data), multiprocessing.cpu_count())
        max_workers = max(1, min(max_workers, len(msg_data)))

        use_mask_pool = os.environ.get("FEDTOPK_ENABLE_MASK_POOL", "0") == "1"
        mask_pool = getattr(workerClass, 'refresh_mask_pool', None)
        if use_mask_pool and mask_pool is None and hasattr(workerClass, '_ensure_refresh_mask_pool'):
            try:
                mask_pool = workerClass._ensure_refresh_mask_pool(
                    initial_size=max(
                        int(os.environ.get("FEDTOPK_MASK_POOL_SIZE", "0") or 0),
                        sum(1 + len(e.ZeroEncoding) + len(e.OneEncoding) for e in msg_data) * 4,
                    ),
                    num_threads=max_workers,
                    block=True,
                )
            except Exception as exc:
                log.warning(
                    f'[MaskPool] EC lazy init failed at proc {workerClass.roleNumber}: {exc}'
                )
                mask_pool = None

        if use_mask_pool and mask_pool is not None:
            total_pairs = sum(
                1 + len(e.ZeroEncoding) + len(e.OneEncoding)
                for e in msg_data
            )
            if mask_pool.remaining < total_pairs and getattr(mask_pool, 'is_refilling', False):
                log.info(
                    f'[MaskPool] EC pool not ready at proc {workerClass.roleNumber} '
                    f'(remaining={mask_pool.remaining}, need={total_pairs}); '
                    f'falling back to online refresh instead of blocking'
                )
                mask_pool = None

        if use_mask_pool and mask_pool is not None:
            if mask_pool.remaining < total_pairs:
                topup = int(os.environ.get("FEDTOPK_MASK_POOL_TOPUP", "0")) or total_pairs
                mask_pool.ensure_available(total_pairs, refill_chunk=topup)
            t_mask_start = time.time()
            c1_masks, c2_masks = mask_pool.reserve(total_pairs)

            offsets = []
            offset = 0
            for entry_tmp in msg_data:
                offsets.append(offset)
                offset += 1 + len(entry_tmp.ZeroEncoding) + len(entry_tmp.OneEncoding)

            use_ec_fast = False
            try:
                from fastmixnet import refresh_entries_ec_with_masks, is_ec_fast_available
                if is_ec_fast_available() and refresh_entries_ec_with_masks is not None:
                    refresh_entries_ec_with_masks(msg_data, c1_masks, c2_masks, max_workers)
                    output_message_tmp = msg_data
                    use_ec_fast = True
            except Exception as exc:
                log.warning(
                    f'[DIAG] EC batch-add fast path failed at proc: '
                    f'{workerClass.roleNumber}: {exc}; falling back to Python EC mask apply'
                )

            if not use_ec_fast and (max_workers == 1 or len(msg_data) <= 1):
                output_message_tmp = [
                    refresh_entry_with_masks_nolock(entry_tmp, c1_masks, c2_masks, entry_offset)
                    for entry_tmp, entry_offset in zip(msg_data, offsets)
                ]
            elif not use_ec_fast:
                log.debug(
                    f'[DIAG] RefreshMixnet_EC (MaskPool) using {max_workers} worker threads '
                    f'for {len(msg_data)} entries at proc: {workerClass.roleNumber}'
                )
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    output_message_tmp = list(
                        pool.map(
                            lambda args: refresh_entry_with_masks_nolock(
                                args[0], c1_masks, c2_masks, args[1]
                            ),
                            zip(msg_data, offsets),
                        )
                    )

            refill_threshold = int(
                os.environ.get("FEDTOPK_MASK_POOL_REFILL_THRESHOLD", "0")
            )
            refill_chunk = int(
                os.environ.get("FEDTOPK_MASK_POOL_REFILL_CHUNK", "0")
            )
            if refill_threshold > 0 and mask_pool.remaining < refill_threshold:
                chunk = refill_chunk if refill_chunk > 0 else refill_threshold
                mask_pool.refill_async(chunk)

            perm_inds = list(range(len(msg_data)))
            seed_control.shuffle(perm_inds, "refresh_perm", workerClass.roleNumber)
            output_message = [output_message_tmp[i] for i in perm_inds]
            t_total = time.time() - t_start
            log.debug(
                f'[DIAG] RefreshMixnet_EC (MaskPool) summary at proc: '
                f'{workerClass.roleNumber}: total={t_total:.5f}s, '
                f'entries={len(msg_data)}, threads={max_workers}, '
                f'pool_remaining={mask_pool.remaining}, mask_apply={time.time()-t_mask_start:.5f}s, '
                f'ec_fast={"on" if use_ec_fast else "off"}'
            )
            return output_message

        k_all_ptr = k_all._ptr
        if max_workers == 1 or len(msg_data) <= 1:
            output_message_tmp = [
                refresh_entry_nolock(entry_tmp, k_all_ptr, order, rng_tag=entry_idx)
                for entry_idx, entry_tmp in enumerate(msg_data)
            ]
        else:
            log.debug(
                f'[DIAG] RefreshMixnet_EC using {max_workers} worker threads '
                f'for {len(msg_data)} entries at proc: {workerClass.roleNumber}'
            )
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                output_message_tmp = list(
                    pool.map(
                        lambda args: refresh_entry_nolock(args[1], k_all_ptr, order, rng_tag=args[0]),
                        enumerate(msg_data),
                    )
                )

        perm_inds = list(range(len(msg_data)))
        seed_control.shuffle(perm_inds, "refresh_perm", workerClass.roleNumber)
        output_message = [output_message_tmp[i] for i in perm_inds]

        t_total = time.time() - t_start
        log.debug(
            f'[DIAG] RefreshMixnet_EC summary at proc: {workerClass.roleNumber}: '
            f'total={t_total:.5f}s, entries={len(msg_data)}, threads={max_workers}'
        )
        return output_message

    def _process_entry_refresh(self, entry, workerClass, thread_local_rand, k_all=None, rng_tag=None):
        """
        Process a single entry's ID and encoding re-randomization.
        For mod-p ElGamal: uses thread-local gmpy2 random state.
        For EC-ElGamal: uses secrets module for randomness.
        """
        entry_tmp = entry

        if _is_ec(workerClass):
            G = workerClass.ElGamalInfo.g
            order = workerClass.ElGamalInfo.p
            tag = "entry" if rng_tag is None else rng_tag
            s = seed_control.stateless_randbelow(order - 1, "ec_refresh", getattr(workerClass, "roleNumber", ""), tag, "id") + 1
            sG = s * G
            sY = s * k_all
            entry_tmp.ID = [entry_tmp.ID[0] + sG, entry_tmp.ID[1] + sY]

            zero_out = []
            for zi, ct in enumerate(entry_tmp.ZeroEncoding):
                s = seed_control.stateless_randbelow(order - 1, "ec_refresh", getattr(workerClass, "roleNumber", ""), tag, "zero", zi) + 1
                zero_out.append([ct[0] + (s * G), ct[1] + (s * k_all)])
            entry_tmp.ZeroEncoding = zero_out

            one_out = []
            for oi, ct in enumerate(entry_tmp.OneEncoding):
                s = seed_control.stateless_randbelow(order - 1, "ec_refresh", getattr(workerClass, "roleNumber", ""), tag, "one", oi) + 1
                one_out.append([ct[0] + (s * G), ct[1] + (s * k_all)])
            entry_tmp.OneEncoding = one_out
            return entry_tmp

        # ---- mod-p path ----
        if seed_control.configured_seed() is not None and rng_tag is not None:
            thread_local_rand = seed_control.stateless_gmp_random_state("refresh_entry", workerClass.roleNumber, rng_tag)
        s_1 = gmpy2.mpz_random(thread_local_rand, workerClass.ElGamalInfo.p) + 1
        ID_tmp = entry_tmp.ID
        gr_s1 = gmpy2.powmod(workerClass.ElGamalInfo.g, s_1, workerClass.ElGamalInfo.p)
        
        if k_all is not None:
            m_s1 = gmpy2.powmod(k_all, s_1, workerClass.ElGamalInfo.p)
        else:
            m_s1 = 1
            for w in range(workerClass.numberWorkers - 1):
                grx = gmpy2.powmod(workerClass.ElGamalPubKeys[w].k, s_1, workerClass.ElGamalInfo.p)
                m_s1 = gmpy2.f_mod(m_s1 * grx, workerClass.ElGamalInfo.p)
            grx_final = gmpy2.powmod(workerClass.ElGamalInfo.k, s_1, workerClass.ElGamalInfo.p)
            m_s1 = gmpy2.f_mod(m_s1 * grx_final, workerClass.ElGamalInfo.p)
        
        grm3, m_4 = ID_tmp[0] * gr_s1, ID_tmp[1] * m_s1
        grm3, m_4 = gmpy2.f_mod(grm3, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4, workerClass.ElGamalInfo.p)
        entry_tmp.ID = [grm3, m_4]

        zero_encoding_out = []
        for encode_val in entry_tmp.ZeroEncoding:
            s_1 = gmpy2.mpz_random(thread_local_rand, workerClass.ElGamalInfo.p) + 1
            enc_ele_tmp = encode_val
            gr_s1 = gmpy2.powmod(workerClass.ElGamalInfo.g, s_1, workerClass.ElGamalInfo.p)
            if k_all is not None:
                m_s1 = gmpy2.powmod(k_all, s_1, workerClass.ElGamalInfo.p)
            else:
                m_s1 = 1
                for w in range(workerClass.numberWorkers - 1):
                    grx = gmpy2.powmod(workerClass.ElGamalPubKeys[w].k, s_1, workerClass.ElGamalInfo.p)
                    m_s1 = gmpy2.f_mod(m_s1 * grx, workerClass.ElGamalInfo.p)
                grx_final = gmpy2.powmod(workerClass.ElGamalInfo.k, s_1, workerClass.ElGamalInfo.p)
                m_s1 = gmpy2.f_mod(m_s1 * grx_final, workerClass.ElGamalInfo.p)
            grm3, m_4 = enc_ele_tmp[0] * gr_s1, enc_ele_tmp[1] * m_s1
            grm3, m_4 = gmpy2.f_mod(grm3, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4, workerClass.ElGamalInfo.p)
            zero_encoding_out.append([grm3, m_4])
        entry_tmp.ZeroEncoding = zero_encoding_out

        one_encoding_out = []
        for encode_val in entry_tmp.OneEncoding:
            s_1 = gmpy2.mpz_random(thread_local_rand, workerClass.ElGamalInfo.p) + 1
            enc_ele_tmp = encode_val
            gr_s1 = gmpy2.powmod(workerClass.ElGamalInfo.g, s_1, workerClass.ElGamalInfo.p)
            if k_all is not None:
                m_s1 = gmpy2.powmod(k_all, s_1, workerClass.ElGamalInfo.p)
            else:
                m_s1 = 1
                for w in range(workerClass.numberWorkers - 1):
                    grx = gmpy2.powmod(workerClass.ElGamalPubKeys[w].k, s_1, workerClass.ElGamalInfo.p)
                    m_s1 = gmpy2.f_mod(m_s1 * grx, workerClass.ElGamalInfo.p)
                grx_final = gmpy2.powmod(workerClass.ElGamalInfo.k, s_1, workerClass.ElGamalInfo.p)
                m_s1 = gmpy2.f_mod(m_s1 * grx_final, workerClass.ElGamalInfo.p)
            grm3, m_4 = enc_ele_tmp[0] * gr_s1, enc_ele_tmp[1] * m_s1
            grm3, m_4 = gmpy2.f_mod(grm3, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4, workerClass.ElGamalInfo.p)
            one_encoding_out.append([grm3, m_4])
        entry_tmp.OneEncoding = one_encoding_out

        return entry_tmp

    def _process_chunk_refresh(self, workerClass, msg_data, max_workers=None, k_all=None):
        """
        Process a chunk of entries in parallel (helper for RefreshMixnetBatch).
        
        Args:
            workerClass: Worker instance
            msg_data: List of entries to process
            max_workers: Max worker threads
            k_all: Pre-computed aggregated public key
        
        Returns:
            List of processed entries (not shuffled)
        """
        if not msg_data:
            return []
        
        t_chunk_start = time.time()
        
        # Determine optimal number of threads
        if max_workers is None:
            cpu_count = multiprocessing.cpu_count()
            if len(msg_data) <= cpu_count:
                max_workers = len(msg_data)
            else:
                max_workers = cpu_count
        
        # Thread-local random state
        thread_local_data = threading.local()
        
        def get_thread_local_rand():
            if not hasattr(thread_local_data, 'rand'):
                import time
                thread_id = threading.get_ident()
                seed = seed_control.next_seed("chunk_refresh", getattr(workerClass, "roleNumber", ""), thread_id, bits=63)
                thread_local_data.rand = gmpy2.random_state(seed)
            return thread_local_data.rand
        
        def _process_entry(entry_idx_entry):
            entry_idx, entry = entry_idx_entry
            thread_local_rand = get_thread_local_rand()
            return self._process_entry_refresh(entry, workerClass, thread_local_rand, k_all, rng_tag=entry_idx)
        
        # Process chunk in parallel
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_process_entry, (idx, entry)) for idx, entry in enumerate(msg_data)]
            output_message_tmp = [future.result() for future in futures]
        
        t_chunk_elapsed = time.time() - t_chunk_start
        log.debug(f'[DIAG] Chunk ({len(msg_data)} entries) processing took {t_chunk_elapsed:.5f}s at proc: {workerClass.roleNumber}')
        
        return output_message_tmp

    def RefreshMixnetBatch(self, workerClass, msg_data, max_workers=None):
        """
        Parallel version of RefreshMixnet using ThreadPoolExecutor or Cython+OpenMP.
        Processes multiple entries concurrently to maximize CPU utilization.
        
        Args:
            workerClass: Worker instance with ElGamalInfo
            msg_data: List of EntryStorage objects to process
            max_workers: Maximum number of worker threads (default: 2 * CPU count - 1)
        
        Returns:
            List of processed EntryStorage objects (shuffled, same as RefreshMixnet)
        """
        if not msg_data:
            return []
        
        t_start = time.time()
        log.debug(f'[DIAG] RefreshMixnetBatch entry: {len(msg_data)} entries at proc: {workerClass.roleNumber}')

        # EC-ElGamal path uses OpenSSL-backed point ops. Keep this path single-threaded
        # to avoid libcrypto context races that can terminate the process (exit 139).
        if _is_ec(workerClass):
            return self._RefreshMixnet_EC(workerClass, msg_data, t_start, max_workers=max_workers)
        
        # Pre-compute aggregated public key
        t_k_all_start = time.time()
        if _is_ec(workerClass):
            k_all = workerClass.ElGamalInfo.k.copy()
            for w in range(workerClass.numberWorkers - 1):
                k_all = k_all + workerClass.ElGamalPubKeys[w].k
        else:
            k_all = workerClass.ElGamalInfo.k
            for w in range(workerClass.numberWorkers - 1):
                k_all = gmpy2.f_mod(k_all * workerClass.ElGamalPubKeys[w].k, workerClass.ElGamalInfo.p)
        t_k_all_elapsed = time.time() - t_k_all_start
        log.debug(f'[DIAG] K_all computation took {t_k_all_elapsed:.6f}s at proc: {workerClass.roleNumber}')
        
        # [CYTHON OPTIMIZATION] Try fast Cython+OpenMP path first (mod-p only; skip for EC).
        # Default is OFF for stability in horizontal gRPC deployments.
        use_refresh_fast = os.environ.get("FEDTOPK_ENABLE_REFRESH_FAST", "0") == "1"
        use_mask_pool = os.environ.get("FEDTOPK_ENABLE_MASK_POOL", "0") == "1"
        try:
            from fastmixnet import (
                refresh_entries_inplace,
                is_fast_available,
                refresh_entries_inplace_with_masks,
                is_mask_pool_available,
            )
            if use_refresh_fast and is_fast_available() and not _is_ec(workerClass):
                # Determine number of threads
                if max_workers is None:
                    num_threads = multiprocessing.cpu_count()
                else:
                    num_threads = max_workers

                # --- Mask-pool fast path: g^s, k_all^s already precomputed offline ---
                mask_pool = getattr(workerClass, 'refresh_mask_pool', None)
                if (use_mask_pool and is_mask_pool_available()
                        and mask_pool is None):
                    # Lazy initialize: first call pays precompute cost up-front.
                    try:
                        from fastmixnet.mask_pool import MaskPool
                        initial_size = int(
                            os.environ.get("FEDTOPK_MASK_POOL_SIZE", "0")
                        )
                        if initial_size <= 0:
                            # Default to enough masks for ~4 refresh hops of this batch size.
                            per_call = sum(
                                1 + len(e.ZeroEncoding) + len(e.OneEncoding)
                                for e in msg_data
                            )
                            initial_size = max(per_call * 4, 30000)
                        log.info(
                            f'[MaskPool] lazy init at proc: {workerClass.roleNumber} '
                            f'with {initial_size} masks (this is offline cost)'
                        )
                        mp = MaskPool(
                            p=workerClass.ElGamalInfo.p,
                            g=workerClass.ElGamalInfo.g,
                            k_all=k_all,
                            num_threads=num_threads,
                            worker_id=workerClass.roleNumber,
                        )
                        t_offline = time.time()
                        mp.precompute(initial_size)
                        if hasattr(workerClass, '_record_offline_time'):
                            workerClass._record_offline_time(time.time() - t_offline)
                        workerClass.refresh_mask_pool = mp
                        mask_pool = mp
                    except Exception as e:
                        log.warning(
                            f'[MaskPool] lazy init failed at proc: '
                            f'{workerClass.roleNumber}: {e}; '
                            f'falling back to powmod Cython path'
                        )
                        mask_pool = None

                if (use_mask_pool and is_mask_pool_available()
                        and mask_pool is not None):
                    total_pairs = sum(
                        1 + len(e.ZeroEncoding) + len(e.OneEncoding)
                        for e in msg_data
                    )
                    # If the async refill hasn't caught up, top up synchronously.
                    if mask_pool.remaining < total_pairs:
                        topup = int(os.environ.get("FEDTOPK_MASK_POOL_TOPUP", "0")) or total_pairs
                        log.debug(
                            f'[DIAG] MaskPool low at proc: {workerClass.roleNumber} '
                            f'(remaining={mask_pool.remaining}, need={total_pairs}) '
                            f'→ synchronous top-up of {topup} masks'
                        )
                        mask_pool.ensure_available(total_pairs, refill_chunk=topup)

                    try:
                        t_pool_start = time.time()
                        c1_masks, c2_masks = mask_pool.reserve(total_pairs)
                        t_reserve = time.time() - t_pool_start

                        t_apply_start = time.time()
                        refresh_entries_inplace_with_masks(
                            msg_data,
                            p=workerClass.ElGamalInfo.p,
                            c1_masks=c1_masks,
                            c2_masks=c2_masks,
                            num_threads=num_threads,
                        )
                        t_apply = time.time() - t_apply_start

                        # Shuffle results
                        t_shuffle_start = time.time()
                        perm_inds = list(range(len(msg_data)))
                        seed_control.shuffle(perm_inds, "refresh_perm", workerClass.roleNumber)
                        output_message = [msg_data[i] for i in perm_inds]
                        t_shuffle_elapsed = time.time() - t_shuffle_start

                        # Opportunistic async refill when pool drops below threshold.
                        refill_threshold = int(
                            os.environ.get("FEDTOPK_MASK_POOL_REFILL_THRESHOLD", "0")
                        )
                        refill_chunk = int(
                            os.environ.get("FEDTOPK_MASK_POOL_REFILL_CHUNK", "0")
                        )
                        if refill_threshold > 0 and mask_pool.remaining < refill_threshold:
                            chunk = refill_chunk if refill_chunk > 0 else refill_threshold
                            mask_pool.refill_async(chunk)

                        t_total = time.time() - t_start
                        log.debug(
                            f'[DIAG] RefreshMixnetBatch (MaskPool) summary at proc: '
                            f'{workerClass.roleNumber}: total={t_total:.5f}s, '
                            f'reserve={t_reserve:.5f}s, apply={t_apply:.5f}s, '
                            f'shuffle={t_shuffle_elapsed:.5f}s, '
                            f'pool_remaining={mask_pool.remaining}'
                        )
                        return output_message
                    except Exception as e:
                        log.warning(
                            f'[DIAG] MaskPool path failed at proc: '
                            f'{workerClass.roleNumber}: {e}; falling back to powmod Cython path'
                        )
                        # fall through to classic Cython refresh

                log.debug(f'[DIAG] Using Cython+OpenMP fast path at proc: {workerClass.roleNumber}')
                t_fast_start = time.time()

                # Use fast extension
                seed = seed_control.next_seed("refresh_fast", workerClass.roleNumber, bits=31)
                refresh_entries_inplace(
                    msg_data,
                    p=workerClass.ElGamalInfo.p,
                    g=workerClass.ElGamalInfo.g,
                    k_all=k_all,
                    seed=seed,
                    num_threads=num_threads
                )
                
                t_fast_elapsed = time.time() - t_fast_start
                log.debug(f'[DIAG] Cython+OpenMP processing took {t_fast_elapsed:.5f}s at proc: {workerClass.roleNumber}')
                
                # Shuffle results
                t_shuffle_start = time.time()
                perm_inds = list(range(len(msg_data)))
                seed_control.shuffle(perm_inds, "refresh_perm", workerClass.roleNumber)
                output_message = [msg_data[i] for i in perm_inds]
                t_shuffle_elapsed = time.time() - t_shuffle_start
                
                t_total = time.time() - t_start
                log.debug(f'[DIAG] RefreshMixnetBatch (Cython) summary at proc: {workerClass.roleNumber}: total={t_total:.5f}s, process={t_fast_elapsed:.5f}s, shuffle={t_shuffle_elapsed:.5f}s')
                return output_message
        except Exception as e:
            log.warning(f'[DIAG] Cython fast path failed at proc: {workerClass.roleNumber}, falling back to Python: {e}')
            # Fall through to Python implementation
        
        # [OPTIMIZED] For large batches, use chunked processing to reduce thread contention
        optimal_chunk_size = 16  # Optimal chunk size based on testing
        if len(msg_data) > optimal_chunk_size * 2:  # If batch > 32, use chunked processing
            log.debug(f'[DIAG] Large batch ({len(msg_data)} entries), using chunked processing (chunk_size={optimal_chunk_size}) at proc: {workerClass.roleNumber}')
            all_results = []
            
            # Process in chunks to reduce GIL contention
            for chunk_start in range(0, len(msg_data), optimal_chunk_size):
                chunk_end = min(chunk_start + optimal_chunk_size, len(msg_data))
                chunk = msg_data[chunk_start:chunk_end]
                chunk_results = self._process_chunk_refresh(workerClass, chunk, max_workers, k_all)
                all_results.extend(chunk_results)
            
            # Shuffle all results together
            t_shuffle_start = time.time()
            perm_inds = list(range(len(all_results)))
            seed_control.shuffle(perm_inds, "refresh_perm", workerClass.roleNumber)
            output_message = [all_results[i] for i in perm_inds]
            t_shuffle_elapsed = time.time() - t_shuffle_start
            
            t_total = time.time() - t_start
            log.debug(f'[DIAG] RefreshMixnetBatch (chunked) summary at proc: {workerClass.roleNumber}: total={t_total:.5f}s, shuffle={t_shuffle_elapsed:.5f}s')
            return output_message
        
        # Small batch: process directly
        # Determine optimal number of threads
        if max_workers is None:
            cpu_count = multiprocessing.cpu_count()
            if len(msg_data) <= cpu_count:
                max_workers = len(msg_data)
            else:
                max_workers = cpu_count
        
        log.debug(f'[DIAG] RefreshMixnetBatch using {max_workers} worker threads for {len(msg_data)} entries at proc: {workerClass.roleNumber}')
        
        # Thread-local random state to avoid race conditions
        thread_local_data = threading.local()
        
        def get_thread_local_rand():
            """Get or create thread-local random state"""
            if not hasattr(thread_local_data, 'rand'):
                # [OPTIMIZED] Create a unique random state for this thread
                # Use a faster initialization method
                import time
                thread_id = threading.get_ident()
                seed = seed_control.next_seed("chunk_refresh", getattr(workerClass, "roleNumber", ""), thread_id, bits=63)
                thread_local_data.rand = gmpy2.random_state(seed)
            return thread_local_data.rand
        
        def _process_entry(entry_idx_entry):
            """Process a single entry through RefreshMixnet logic"""
            entry_idx, entry = entry_idx_entry
            t_entry_start = time.time()
            thread_local_rand = get_thread_local_rand()
            result = self._process_entry_refresh(entry, workerClass, thread_local_rand, k_all, rng_tag=entry_idx)
            t_entry_elapsed = time.time() - t_entry_start
            if t_entry_elapsed > 0.1:  # Log entries taking >0.1s
                log.debug(f'[DIAG] Entry {entry_idx} took {t_entry_elapsed:.5f}s at proc: {workerClass.roleNumber}')
            return result
        
        # [OPTIMIZED] Process all entries in parallel, preserving order
        # Note: entries are modified in-place, so we can use the original list
        t_process_start = time.time()
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks with index for logging
            futures = [executor.submit(_process_entry, (idx, entry)) for idx, entry in enumerate(msg_data)]
            # Collect results in order (entries are modified in-place, so results are the same references)
            output_message_tmp = [future.result() for future in futures]
        
        t_process_elapsed = time.time() - t_process_start
        log.debug(f'[DIAG] RefreshMixnetBatch parallel processing took {t_process_elapsed:.5f}s at proc: {workerClass.roleNumber}')
        
        # Permute output messages (same shuffle logic as RefreshMixnet)
        t_shuffle_start = time.time()
        perm_inds = list(range(len(msg_data)))
        seed_control.shuffle(perm_inds, "refresh_perm", workerClass.roleNumber)  # Shuffle in-place
        output_message = [output_message_tmp[i] for i in perm_inds]
        t_shuffle_elapsed = time.time() - t_shuffle_start
        
        t_total = time.time() - t_start
        log.debug(f'[DIAG] RefreshMixnetBatch summary at proc: {workerClass.roleNumber}: total={t_total:.5f}s, process={t_process_elapsed:.5f}s, shuffle={t_shuffle_elapsed:.5f}s')
        
        return output_message

    # Horizontal step 2
    def MultiplicativeMixnet(self, workerClass, msg_data):
        if _is_ec(workerClass):
            return self._MultiplicativeMixnet_EC(workerClass, msg_data)

        output_message  = []
        reEncryptFlag   = True
        sk_2            = gmpy2.mpz_random(rand, workerClass.ElGamalInfo.p) + 1
        for encoding in msg_data:
            encoding_out = []
            for msg_in in encoding:
                msg_tmp = ElGamal.decrypt(workerClass.ElGamalInfo, msg_in[0], msg_in[1])
                if reEncryptFlag:
                    gr_rec, m_rec   = gmpy2.powmod(msg_in[0], sk_2, workerClass.ElGamalInfo.p), gmpy2.powmod(msg_tmp, sk_2, workerClass.ElGamalInfo.p)
                    reenc_message   = [gr_rec, m_rec]
                else:
                    reenc_message   = [msg_in[0], msg_tmp]
                encoding_out.append(reenc_message)
            output_message.append(encoding_out)
        return(output_message)

    def _MultiplicativeMixnet_EC(self, workerClass, msg_data):
        """EC-ElGamal multiplicative mixnet: partial decrypt + scalar blind."""
        sk = workerClass.ElGamalInfo.x
        sk_blind = seed_control.stateless_randbelow(workerClass.ElGamalInfo.p - 1, "ec_mmb", workerClass.roleNumber, len(msg_data)) + 1
        output_message = []
        for encoding in msg_data:
            encoding_out = []
            for msg_in in encoding:
                R, S = msg_in[0], msg_in[1]
                M_partial = S - (sk * R)
                new_R = sk_blind * R
                new_S = sk_blind * M_partial
                encoding_out.append([new_R, new_S])
            output_message.append(encoding_out)
        return output_message

    # Horizontal step 2 - Batch version for MMB with multi-threading
    def MultiplicativeMixnetBatch(self, workerClass, batch_pairs, max_workers=None):
        """
        Process a batch of pairs through MultiplicativeMixnet using parallel threads.

        EC path: uses mmb_step_batch_nolock with thread-local BN_CTX — each
        thread gets its own OpenSSL scratch space so ctypes calls release the
        GIL and achieve real C-level parallelism.  BN conversions for the
        private key are cached per chunk (not per element).

        Args:
            workerClass: Worker instance with ElGamalInfo
            batch_pairs: List of pairs, each pair is [encoding, []]
            max_workers: Thread count (default from FEDTOPK_MMB_THREADS env)

        Returns:
            List of processed pairs in the same order as input.
        """
        if not batch_pairs:
            return []

        env_threads = os.environ.get("FEDTOPK_MMB_THREADS")
        if max_workers is None and env_threads is not None:
            try:
                env_n = int(env_threads)
                if env_n > 0:
                    max_workers = env_n
            except Exception:
                pass

        # ── EC-ElGamal parallel path ───────────────────────────────────────
        # Preferred: Cython + OpenMP kernel (nogil → real C-level parallelism,
        # ~1.8× faster than threaded ctypes, 7× peak scaling at 16 threads).
        # Toggle via FEDTOPK_ENABLE_EC_MMB_FAST=1 (default on if extension built).
        # Fallback: threaded ctypes with per-thread BN_CTX.
        if _is_ec(workerClass):
            from security.ec_elgamal import mmb_step_batch_nolock
            sk_int  = workerClass.ElGamalInfo.x
            g_order = workerClass.ElGamalInfo.p
            n_threads = max_workers or multiprocessing.cpu_count()
            n_threads = max(1, min(n_threads, len(batch_pairs)))

            use_ec_mmb_fast = os.environ.get("FEDTOPK_ENABLE_EC_MMB_FAST", "1") == "1"
            if use_ec_mmb_fast:
                try:
                    from fastmixnet import (
                        ec_mmb_batch_fast, is_ec_mmb_fast_available,
                    )
                    if is_ec_mmb_fast_available() and ec_mmb_batch_fast is not None:
                        sk_bytes = int(sk_int).to_bytes(32, 'big')
                        sk_blind_bytes_list = [
                            (seed_control.stateless_randbelow(int(g_order) - 1, "ec_mmb_fast", workerClass.roleNumber, _) + 1).to_bytes(32, 'big')
                            for _ in range(len(batch_pairs))
                        ]
                        return ec_mmb_batch_fast(
                            batch_pairs, sk_bytes, sk_blind_bytes_list, n_threads,
                        )
                except Exception as e:
                    log.warning(f'[DIAG] Cython EC MMB fast path failed, falling back: {e}')

            # ── Fallback: threaded ctypes (thread-local BN_CTX) ──
            if n_threads <= 1 or len(batch_pairs) <= 1:
                return mmb_step_batch_nolock(batch_pairs, sk_int, g_order)

            chunk_sz = max(1, (len(batch_pairs) + n_threads - 1) // n_threads)
            chunks = [batch_pairs[i:i + chunk_sz]
                      for i in range(0, len(batch_pairs), chunk_sz)]

            def _process_chunk(chunk):
                return mmb_step_batch_nolock(chunk, sk_int, g_order)

            with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
                chunk_results = list(pool.map(_process_chunk, chunks))

            flat = []
            for cr in chunk_results:
                flat.extend(cr)
            return flat

        # ── mod-p paths (unchanged) ──
        # Try Cython fast path (nogil + OpenMP) first.
        use_mmb_fast = os.environ.get("FEDTOPK_ENABLE_MMB_FAST", "0") == "1"
        try:
            from fastmixnet import mmb_batch_fast, is_mmb_fast_available
            if use_mmb_fast and is_mmb_fast_available() and mmb_batch_fast is not None:
                num_threads = max_workers or multiprocessing.cpu_count()
                return mmb_batch_fast(
                    batch_pairs,
                    p=workerClass.ElGamalInfo.p,
                    inverse=workerClass.ElGamalInfo.inverse,
                    seed=seed_control.next_seed("mmb_fast", workerClass.roleNumber, bits=31),
                    num_threads=num_threads,
                )
        except Exception as e:
            log.warning(f'[DIAG] Cython MMB fast path failed: {e}')

        if max_workers is None:
            max_workers = 2 * multiprocessing.cpu_count() - 1

        def _process_pair(pair):
            return self.MultiplicativeMixnet(workerClass, pair)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_process_pair, pair) for pair in batch_pairs]
            output_batch = [future.result() for future in futures]

        return output_batch

    # Horizontal step 3
    def DecryptionMixnet(self, workerClass, msg_data):
        if _is_ec(workerClass):
            return self._DecryptionMixnet_EC(workerClass, msg_data)

        val_out_tmp = []
        for msg_in in msg_data:
            msg_tmp = workerClass.ElGamalInfo.decrypt(msg_in[0], msg_in[1])
            deenc_msg = [msg_in[0], msg_tmp]
            val_out_tmp.append(deenc_msg)
        return val_out_tmp

    def _DecryptionMixnet_EC(self, workerClass, msg_data):
        """EC-ElGamal decryption mixnet: M = S - sk*R."""
        sk = workerClass.ElGamalInfo.x
        val_out = []
        for msg_in in msg_data:
            R, S = msg_in[0], msg_in[1]
            M = S - (sk * R)
            val_out.append([R, M])
        return val_out

    # Vertical step 1 - Can remove any ID sending/processing
    def AdditiveMixnetTA(self, workerClass, msg_data):
        output_message_tmp  = [] # Will be a list of IDs and summed threshold
        summedScore         = [1, 1]
        testSum = 0
    #     new_entry = EntryStorage()
    #     # print('message in: ' + str(msg_data))
    #     # print('sum_val in mixnet = ' + str(workerClass.sum_val) + ' at proc: ' + str(workerClass.roleNumber))
        # If first worker
        # if workerClass.roleNumber == workerClass.numberParties:
        for entry_tmp in msg_data:
            # Calculate sum
            summedScore[0], summedScore[1] = summedScore[0] * entry_tmp.encValue[0], summedScore[1] * entry_tmp.encValue[1]
            summedScore[0], summedScore[1] = gmpy2.f_mod(summedScore[0], workerClass.ElGamalInfo.p), gmpy2.f_mod(summedScore[1], workerClass.ElGamalInfo.p)
            testSum += entry_tmp.value
        # Set TA object
        new_entry = EntryStorage()
        new_entry.ID = 'TA'
        new_entry.value = testSum

        new_entry.encValue = summedScore
        output_message_tmp.append(new_entry)
        return(output_message_tmp)

    #         # Add sum value
    #         # summedScore[0], summedScore[1] = summedScore[0] * workerClass.sum_val[0], summedScore[1] * workerClass.sum_val[1]
    #         # summedScore[0], summedScore[1] = gmpy2.f_mod(summedScore[0], workerClass.ElGamalInfo.p), gmpy2.f_mod(summedScore[1], workerClass.ElGamalInfo.p)

    #         # Decrypt ElGamal
    #         # summedScoreDec = ElGamal.decrypt(workerClass.ElGamalInfo, summedScore[0], summedScore[1])

    #         # Re-randomize
    #         # Gen random number
    #         s_2             = gmpy2.mpz_random(rand, workerClass.ElGamalInfo.p) + 1
    #         # Use public keys and private key to encrypt value of 1
    #         rer_val = 1
    #         # Encrypt with ElGamal public key of all workers further in mixnet
    #         for EGPubKey in workerClass.ElGamalPubKeys:
    #             # print('EGPubKey Encrypt at proc: ' + str(workerClass.roleNumber))
    #             gr_s1, rer_val     = ElGamal.encrypt(workerClass.ElGamalInfo, rer_val, EGPubKey[1], s_2)
    #         gr_s1, rer_val  = ElGamal.encrypt(workerClass.ElGamalInfo, rer_val, workerClass.ElGamalInfo.k, s_2)
    #         grm3, m_4       = entry_tmp.encValue[0] * gr_s1, entry_tmp.encValue[1] * rer_val
    #         grm3, m_4       = gmpy2.f_mod(grm3, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4, workerClass.ElGamalInfo.p)
    #         sum_msg         = [grm3, m_4]

    #         # Store and append
    #         new_entry.encValue = sum_msg
    #         output_message_tmp.append(new_entry)

    #     # Permute output messages
    #     perm_inds = list(range(len(output_message_tmp)))
    #     seed_control.shuffle(perm_inds, "refresh_perm", workerClass.roleNumber)                   # Shuffle in-place
    #     output_message = [output_message_tmp[i] for i in perm_inds]

    #     return(output_message)

    # Vertical step 3
    def AdditiveMixnet(self, workerClass, msg_data):
        output_message_tmp  = []
        # print('message in: ' + str(msg_data))

        for entry_tmp in msg_data:
            new_entry = EntryStorage()

            # Store ID & value
            new_entry.value     = entry_tmp.value
            new_entry.noEncID   = entry_tmp.noEncID
            

            # If last worker decrypt with Paillier
            if workerClass.roleNumber == (workerClass.numberParticipants - 1):
                # sum_msg, _ = Paillier.decrypt(workerClass.PaillierInfo, msg_dec)
                # For last worker, keep the original encValue
                new_entry.encValue = entry_tmp.encValue
                new_entry.encValueInvert = entry_tmp.encValueInvert

            # If first or middle worker, re-randomize value
            else:
                # Re-randomize
                # Gen random number
                s_2             = gmpy2.mpz_random(rand, workerClass.ElGamalInfo.p) + 1
                # Use public keys and private key to encrypt value of 1
                rer_val = 1
                # Encrypt with ElGamal public key of all workers further in mixnet
                for EGPubKey in workerClass.ElGamalPubKeys:
                    # print('EGPubKey Encrypt at proc: ' + str(workerClass.roleNumber))
                    gr_s1, rer_val     = ElGamal.encrypt(workerClass.ElGamalInfo, rer_val, EGPubKey[1], s_2)
                gr_s1, rer_val  = ElGamal.encrypt(workerClass.ElGamalInfo, rer_val, workerClass.ElGamalInfo.k, s_2)
                grm3, m_4       = entry_tmp.encValue[0] * gr_s1, entry_tmp.encValue[1] * rer_val
                grm3_inv, m_4_inv       = entry_tmp.encValueInvert[0] * gr_s1, entry_tmp.encValueInvert[1] * rer_val
                grm3, m_4       = gmpy2.f_mod(grm3, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4, workerClass.ElGamalInfo.p)
                grm3_inv, m_4_inv       = gmpy2.f_mod(grm3_inv, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4_inv, workerClass.ElGamalInfo.p)
                sum_msg = [grm3, m_4]
                sum_msg_inv = [grm3_inv, m_4_inv]
                # sum_msg = [entry_tmp.encValue[0], msg_dec]

                # Set new encrypted value (after decryption, re-randomization)
                new_entry.encValue = sum_msg
                new_entry.encValueInvert = sum_msg_inv

            # Re-randomize ID
            # Gen random number
            s_2             = gmpy2.mpz_random(rand, workerClass.ElGamalInfo.p) + 1
            # Use public keys and private key to encrypt value of 1
            rer_val         = 1
            # Encrypt with ElGamal public key of other workers
            for EGPubKey in workerClass.ElGamalPubKeys:
                # print('EGPubKey Encrypt at proc: ' + str(workerClass.roleNumber))
                gr_s1, rer_val     = ElGamal.encrypt(workerClass.ElGamalInfo, rer_val, EGPubKey[1], s_2)
            gr_s1, rer_val  = ElGamal.encrypt(workerClass.ElGamalInfo, rer_val, workerClass.ElGamalInfo.k, s_2)
            grm3, m_4       = entry_tmp.ID[0] * gr_s1, entry_tmp.ID[1] * rer_val
            grm3, m_4       = gmpy2.f_mod(grm3, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4, workerClass.ElGamalInfo.p)
            encID           = [grm3, m_4]

            # Set ID
            # Decrypt value with ElGamal
            # msg_dec = ElGamal.decrypt(workerClass.ElGamalInfo, entry_tmp.ID[0], entry_tmp.ID[1])
            new_entry.ID    = encID #[entry_tmp.ID[0], entry_tmp.ID[1]] #encID #entry_tmp.ID

            # Store and append
            output_message_tmp.append(new_entry)

        # Permute output messages
        perm_inds = list(range(len(output_message_tmp)))
        seed_control.shuffle(perm_inds, "refresh_perm", workerClass.roleNumber)                   # Shuffle in-place
        output_message = [output_message_tmp[i] for i in perm_inds]

        return(output_message)

    # Vertical step 2
    def ComparativeMixnetID(self, workerClass, msg_data):
        output_message = []
        # Initialize re-encryption value for the round...
        p = workerClass.ElGamalInfo.p
        sk_2           = 2 #gmpy2.mpz_random(rand, p) + 1

        # Iterate through inputs
        ##### Compare to other input messages as well as existing list? #####
        assert len(msg_data) == 1, "msg_data should have only one element"
        msg_tmp = msg_data[0]

        # print(msg_tmp)
        # First worker
        if workerClass.roleNumber == workerClass.numberParties:
            # Calculate inverse of input msg
            enc_ID = msg_tmp.ID
            # print(enc_ID)
            gr_inv, m_inv   = gmpy2.invert(enc_ID[0], workerClass.ElGamalInfo.p), gmpy2.invert(enc_ID[1], workerClass.ElGamalInfo.p)

            # Iterate through stored ID list
            # assert len(workerClass.ID_store.heap) != 0, "heap is not empty"

            if hasattr(workerClass.ID_store, 'sorted_list') and len(workerClass.ID_store.sorted_list):

                # Parallelize processing of stored IDs using futures
                def _cmp_id_first_worker_task(ele_tmp):
                    new_entry = EntryStorage()
                    enc_stored_ID = ele_tmp.ID
                    gr_str, m_str = enc_stored_ID[0], enc_stored_ID[1]

                    # Mult/mod
                    grT_tmp, mT_tmp = gmpy2.mul(gr_inv, gr_str), gmpy2.mul(m_inv, m_str)
                    grT, mT         = gmpy2.f_mod(grT_tmp, workerClass.ElGamalInfo.p), gmpy2.f_mod(mT_tmp, workerClass.ElGamalInfo.p)

                    # Decrypt ElGamal
                    msgID_dec = ElGamal.decrypt(workerClass.ElGamalInfo, grT, mT)
                    new_entry.noEncID = msg_tmp.noEncID
                    new_entry.party = msg_tmp.party

                    # Re-encrypt
                    gr_rec, m_rec   = gmpy2.powmod(grT, sk_2, workerClass.ElGamalInfo.p), gmpy2.powmod(msgID_dec, sk_2, workerClass.ElGamalInfo.p)

                    # Re-randomize with a thread-local random state
                    local_seed = seed_control.next_seed("cmp_id_refresh", workerClass.roleNumber, bits=63)
                    local_rand = gmpy2.random_state(local_seed)
                    s_2 = gmpy2.mpz_random(local_rand, workerClass.ElGamalInfo.p) + 1
                    rer_val         = 1
                    for EGPubKey in workerClass.ElGamalPubKeys:
                        if EGPubKey[0] > workerClass.roleNumber:
                            gr_s1, rer_val = ElGamal.encrypt(workerClass.ElGamalInfo, rer_val, EGPubKey[1], s_2)
                    grm3, m_4       = gr_rec * gr_s1, m_rec * rer_val
                    grm3, m_4       = gmpy2.f_mod(grm3, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4, workerClass.ElGamalInfo.p)
                    new_entry.equalityCheck    = [grm3, m_4]
                    new_entry.ID               = enc_ID
                    new_entry.encValue         = msg_tmp.encValue
                    new_entry.encValueInvert   = msg_tmp.encValueInvert
                    new_entry.value            = msg_tmp.value
                    return new_entry

                with ThreadPoolExecutor() as executor:
                    compareID = list(executor.map(_cmp_id_first_worker_task, workerClass.ID_store.sorted_list))
                output_message.append(compareID)
            else:
                new_entry = EntryStorage()
                new_entry.newID = True
                new_entry.party = msg_tmp.party
                new_entry.noEncID = msg_tmp.noEncID
                new_entry.ID = enc_ID
                new_entry.encValue = msg_tmp.encValue
                new_entry.encValueInvert = msg_tmp.encValueInvert
                output_message.append(new_entry)

        # Middle worker(s) decrypt, re-encrypt, re-randomize
        elif workerClass.roleNumber > workerClass.numberParties and workerClass.roleNumber < (workerClass.numberParticipants - 1):
            if isinstance(msg_tmp, list):
                # Parallelize processing of message entries using futures
                def _cmp_id_middle_worker_task(ele_tmp):
                    new_entry = EntryStorage()
                    msgID_dec = ElGamal.decrypt(workerClass.ElGamalInfo, ele_tmp.equalityCheck[0], ele_tmp.equalityCheck[1])
                    new_entry.party = ele_tmp.party
                    new_entry.noEncID = ele_tmp.noEncID

                    # Re-encrypt
                    gr_rec, m_rec   = gmpy2.powmod(ele_tmp.equalityCheck[0], sk_2, workerClass.ElGamalInfo.p), gmpy2.powmod(msgID_dec, sk_2, workerClass.ElGamalInfo.p)

                    # Re-randomize with a thread-local random state
                    local_seed = seed_control.next_seed("cmp_id_refresh", workerClass.roleNumber, bits=63)
                    local_rand = gmpy2.random_state(local_seed)
                    s_2 = gmpy2.mpz_random(local_rand, workerClass.ElGamalInfo.p) + 1
                    rer_val         = 1
                    for EGPubKey in workerClass.ElGamalPubKeys:
                        if EGPubKey[0] > workerClass.roleNumber:
                            gr_s1, rer_val     = ElGamal.encrypt(workerClass.ElGamalInfo, rer_val, EGPubKey[1], s_2)
                    grm3, m_4       = gr_rec * gr_s1, m_rec * rer_val
                    grm3, m_4       = gmpy2.f_mod(grm3, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4, workerClass.ElGamalInfo.p)
                    new_entry.equalityCheck    = [grm3, m_4]
                    new_entry.ID               = ele_tmp.ID
                    new_entry.encValue         = ele_tmp.encValue
                    new_entry.encValueInvert   = ele_tmp.encValueInvert
                    new_entry.value            = ele_tmp.value
                    return new_entry

                with ThreadPoolExecutor() as executor:
                    compareID = list(executor.map(_cmp_id_middle_worker_task, msg_tmp))

                output_message.append(compareID)
            else:
                new_entry = EntryStorage()
                new_entry.newID = True
                new_entry.party = msg_tmp.party
                new_entry.noEncID = msg_tmp.noEncID
                new_entry.ID = msg_tmp.ID
                new_entry.encValue = msg_tmp.encValue
                new_entry.encValueInvert = msg_tmp.encValueInvert
                output_message.append(new_entry)

        # Last worker
        elif workerClass.roleNumber == (workerClass.numberParticipants - 1):
            if isinstance(msg_tmp, list):
                # Parallelize evaluation then reduce to first matching entry in original order
                from functools import reduce
                def _last_worker_task(args):
                    idx, ele_tmp = args
                    new_entry = EntryStorage()
                    msgID_dec = ElGamal.decrypt(workerClass.ElGamalInfo, ele_tmp.equalityCheck[0], ele_tmp.equalityCheck[1])
                    new_entry.party = ele_tmp.party
                    new_entry.noEncID = ele_tmp.noEncID
                    new_entry.ID = ele_tmp.ID
                    new_entry.encValue = ele_tmp.encValue
                    new_entry.encValueInvert   = ele_tmp.encValueInvert
                    new_entry.value            = ele_tmp.value
                    m_rec   = gmpy2.powmod(msgID_dec, sk_2, workerClass.ElGamalInfo.p)
                    is_match = (m_rec == 1)
                    new_entry.newID = not is_match
                    return (idx, new_entry, is_match)

                with ThreadPoolExecutor() as executor:
                    results = list(executor.map(_last_worker_task, enumerate(msg_tmp)))

                # Ensure results are in input order
                results.sort(key=lambda x: x[0])

                # Reduce to the first matching entry; if none, pick the last entry produced (preserves original semantics)
                def _pick_compare(acc, cur):
                    found, chosen = acc
                    _, entry, is_match = cur
                    if found:
                        return (found, chosen)
                    if is_match:
                        return (True, entry)
                    return (False, entry)  # keep updating to the most recent non-match

                _, compareID = reduce(_pick_compare, results, (False, None))

                # Append output message
                output_message.append(compareID)
            else:
                new_entry = EntryStorage()
                new_entry.newID = True
                new_entry.party = msg_tmp.party
                new_entry.noEncID = msg_tmp.noEncID
                new_entry.ID = msg_tmp.ID
                new_entry.encValue = msg_tmp.encValue
                new_entry.encValueInvert = msg_tmp.encValueInvert
                output_message.append(new_entry)

        return output_message

    def ComparativeMixnet(self, workerClass, msg_data):
        output_message = []
        # Initialize re-encryption value for the round...
        sk_2           = 2 #gmpy2.mpz_random(rand, workerClass.ElGamalInfo.p) + 1

        # Iterate through inputs
        ##### Compare to other input messages as well as existing list? #####
        for msg_tmp in msg_data:
            # print(msg_tmp)
            # First worker
            if workerClass.roleNumber == workerClass.numberParties:
                # Calculate inverse of input msg
                enc_ID = msg_tmp.ID
                # print(enc_ID)
                gr_inv, m_inv   = gmpy2.invert(enc_ID[0], workerClass.ElGamalInfo.p), gmpy2.invert(enc_ID[1], workerClass.ElGamalInfo.p)

                # Iterate through stored ID list
                if hasattr(workerClass.ID_store, 'sorted_list') and len(workerClass.ID_store.sorted_list):
                    compareID = []
                    for ele_tmp in workerClass.ID_store.sorted_list:
                        new_entry = EntryStorage()
                        enc_stored_ID = ele_tmp.ID
                        gr_str, m_str = enc_stored_ID[0], enc_stored_ID[1]

                        # Mult/mod
                        grT_tmp, mT_tmp = gmpy2.mul(gr_inv, gr_str), gmpy2.mul(m_inv, m_str)
                        grT, mT         = gmpy2.f_mod(grT_tmp, workerClass.ElGamalInfo.p), gmpy2.f_mod(mT_tmp, workerClass.ElGamalInfo.p)

                        # Decrypt ElGamal
                        msgID_dec = ElGamal.decrypt(workerClass.ElGamalInfo, grT, mT)
                        new_entry.noEncID = msg_tmp.noEncID
                        new_entry.party = msg_tmp.party

                        # Re-encrypt
                        gr_rec, m_rec   = gmpy2.powmod(grT, sk_2, workerClass.ElGamalInfo.p), gmpy2.powmod(msgID_dec, sk_2, workerClass.ElGamalInfo.p)

                        # Re-randomize
                        # Gen random number
                        s_2             = gmpy2.mpz_random(rand, workerClass.ElGamalInfo.p) + 1
                        # Use public keys and private key to encrypt value of 1
                        rer_val         = 1
                        # Encrypt with ElGamal public key of all workers further in mixnet
                        for EGPubKey in workerClass.ElGamalPubKeys:
                            if EGPubKey[0] > workerClass.roleNumber:
                                gr_s1, rer_val     = ElGamal.encrypt(workerClass.ElGamalInfo, rer_val, EGPubKey[1], s_2)
                        grm3, m_4       = gr_rec * gr_s1, m_rec * rer_val
                        grm3, m_4       = gmpy2.f_mod(grm3, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4, workerClass.ElGamalInfo.p)
                        new_entry.ID    = [grm3, m_4]
                        compareID.append(new_entry)

                    output_message.append(compareID)
                else:
                    new_entry = EntryStorage()
                    new_entry.newID = True
                    new_entry.party = msg_tmp.party
                    new_entry.noEncID = msg_tmp.noEncID
                    output_message.append(new_entry)

            # Middle worker(s) decrypt, re-encrypt, re-randomize
            elif workerClass.roleNumber > workerClass.numberParties and workerClass.roleNumber < (workerClass.numberParticipants - 1):
                if isinstance(msg_tmp, list):
                    compareID = []
                    for ele_tmp in msg_tmp:
                        new_entry = EntryStorage()
                        # Decrypt ElGamal
                        msgID_dec = ElGamal.decrypt(workerClass.ElGamalInfo, ele_tmp.ID[0], ele_tmp.ID[1])
                        new_entry.party = ele_tmp.party
                        new_entry.noEncID = ele_tmp.noEncID

                        # Re-encrypt
                        gr_rec, m_rec   = gmpy2.powmod(ele_tmp.ID[0], sk_2, workerClass.ElGamalInfo.p), gmpy2.powmod(msgID_dec, sk_2, workerClass.ElGamalInfo.p)

                        # Re-randomize
                        # Gen random number
                        s_2             = gmpy2.mpz_random(rand, workerClass.ElGamalInfo.p) + 1
                        # Use public keys and private key to encrypt value of 1
                        rer_val         = 1
                        # Encrypt with ElGamal public key of all workers further in mixnet
                        for EGPubKey in workerClass.ElGamalPubKeys:
                            if EGPubKey[0] > workerClass.roleNumber:
                                gr_s1, rer_val     = ElGamal.encrypt(workerClass.ElGamalInfo, rer_val, EGPubKey[1], s_2)
                        grm3, m_4       = gr_rec * gr_s1, m_rec * rer_val
                        grm3, m_4       = gmpy2.f_mod(grm3, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4, workerClass.ElGamalInfo.p)
                        new_entry.ID    = [grm3, m_4]
                        compareID.append(new_entry)

                    # Append output message
                    output_message.append(compareID)
                else:
                    new_entry = EntryStorage()
                    new_entry.newID = True
                    new_entry.party = msg_tmp.party
                    new_entry.noEncID = msg_tmp.noEncID
                    output_message.append(new_entry)

            # Last worker
            elif workerClass.roleNumber == (workerClass.numberParticipants - 1):
                if isinstance(msg_tmp, list):
                    for ele_tmp in msg_tmp:
                        new_entry = EntryStorage()

                        # Decrypt ElGamal
                        msgID_dec = ElGamal.decrypt(workerClass.ElGamalInfo, ele_tmp.ID[0], ele_tmp.ID[1])
                        new_entry.party = ele_tmp.party
                        new_entry.noEncID = ele_tmp.noEncID

                        # Re-encrypt
                        m_rec   = gmpy2.powmod(msgID_dec, sk_2, workerClass.ElGamalInfo.p)

                        # Check ID is new...
                        if m_rec == 1:
                            new_entry.newID = False
                            compareID = new_entry
                            break
                        else:
                            new_entry.newID = True
                            compareID = new_entry

                    # Check for 1's to signify value is already held?

                    # Append output message
                    output_message.append(compareID)
                else:
                    new_entry = EntryStorage()
                    new_entry.newID = True
                    new_entry.party = msg_tmp.party
                    new_entry.noEncID = msg_tmp.noEncID
                    output_message.append(new_entry)

        return output_message

    # Vertical Step 4
    # def ComparativeMixnetTwoEntry(self, workerClass, entry_1, entry_2):
    #     if workerClass.roleNumber == workerClass.numberParties:
    #  msg_data is a list of two entries
    def ComparativeMixnetScore(self, workerClass, msg_data):
        # Normalize input types: ensure msg_data is a list for downstream processing
        if not isinstance(msg_data, list):
            msg_data = [msg_data]
        output_message_tmp = []
        numberWorkers = workerClass.numberParticipants - workerClass.numberParties
        sk_2           = 2 #gmpy2.mpz_random(rand, workerClass.PaillierInfo.u ^ (1 / numberWorkers)) + 1
        diffScore      = [1, 1]  # Initialize diffScore
        new_entry = EntryStorage()
            
        # First worker
        if workerClass.roleNumber == workerClass.numberParties:
            assert len(msg_data) == 2
            entry_1 = msg_data[0]
            entry_2 = msg_data[1]
            # Calculate difference of input msg
            diffScore[0], diffScore[1] = entry_1.encValueInvert[0] * entry_2.encValue[0], entry_1.encValueInvert[1] * entry_2.encValue[1]
            # diffScore[0], diffScore[1] = entry_1.encValue[0], entry_1.encValue[1]
            diffScore[0], diffScore[1] = gmpy2.f_mod(diffScore[0], workerClass.ElGamalInfo.p), gmpy2.f_mod(diffScore[1], workerClass.ElGamalInfo.p)
            # Decrypt ElGamal
            diffScore_dec = ElGamal.decrypt(workerClass.ElGamalInfo, diffScore[0], diffScore[1])

            if diffScore_dec.bit_length() * sk_2 < workerClass.ElGamalInfo.p.bit_length():
                diffScore[0], diffScore_dec = gmpy2.powmod(diffScore[0], sk_2, workerClass.ElGamalInfo.p), gmpy2.powmod(diffScore_dec, sk_2, workerClass.ElGamalInfo.p)

            new_entry.encValue = [diffScore[0], diffScore_dec]
        else:
            assert len(msg_data) == 1
            entry_tmp = msg_data[0]

            if entry_tmp.encValue[1].bit_length() * sk_2 < workerClass.ElGamalInfo.p.bit_length():
                entry_tmp.encValue[0], entry_tmp.encValue[1] = gmpy2.powmod(entry_tmp.encValue[0], sk_2, workerClass.ElGamalInfo.p), gmpy2.powmod(entry_tmp.encValue[1], sk_2, workerClass.ElGamalInfo.p)
            # Decrypt ElGamal
            diffScore_dec = ElGamal.decrypt(workerClass.ElGamalInfo, entry_tmp.encValue[0], entry_tmp.encValue[1])
            
            diffScore = [entry_tmp.encValue[0], diffScore_dec]
            # new_entry.encValue = diffScore_dec
            # new_entry.value = entry_tmp.value
            #  If last worker decrypt with Paillier
            if workerClass.roleNumber == (workerClass.numberParticipants - 1):
                diffScore, _ = Paillier.decrypt(workerClass.PaillierInfo, diffScore_dec)
            # else:
            #     # Re-randomize
            #     # Gen random number
            #     s_2             = gmpy2.mpz_random(rand, workerClass.ElGamalInfo.p) + 1
            #     # Use public keys and private key to encrypt value of 1
            #     rer_val         = 1
            #     # Encrypt with ElGamal public key of all workers further in mixnet
            #     for EGPubKey in workerClass.ElGamalPubKeys:
            #         if EGPubKey[0] > workerClass.roleNumber:
            #             gr_s1, rer_val     = ElGamal.encrypt(workerClass.ElGamalInfo, rer_val, EGPubKey[1], s_2)
            #     grm3, m_4       = entry_tmp.encValue[0] * gr_s1, diffScore_dec * rer_val
            #     grm3, m_4       = gmpy2.f_mod(grm3, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4, workerClass.ElGamalInfo.p)
            #     diffScore         = [grm3, m_4]

            # Set new encrypted value (after decryption, re-randomization)
            new_entry.encValue = diffScore
            # print(f"DEBUG: diff value = {diffScore}")
            
        # Store and append
        output_message_tmp.append(new_entry)

        # Permute output messages
        # perm_inds = list(range(len(output_message_tmp)))
        # seed_control.shuffle(perm_inds, "refresh_perm", workerClass.roleNumber)                   # Shuffle in-place
        # output_message = [output_message_tmp[i] for i in perm_inds]

        return(output_message_tmp)


   # Vertical Step 4.1 (version 2)
    def _process_first_worker_entry(self, entry_2, entry_1, workerClass):
        try:
            numberWorkers = workerClass.numberParticipants - workerClass.numberParties
            sk_2           = 2 #gmpy2.mpz_random(rand, workerClass.ElGamalInfo.p ^ (1 / numberWorkers)) + 1
            new_entry = EntryStorage()
            # Calculate difference of input msg
            diffScore = entry_1.encValue[0] * entry_2.encValueInvert[0], entry_1.encValue[1] * entry_2.encValueInvert[1]
            diffScore = gmpy2.f_mod(diffScore[0], workerClass.ElGamalInfo.p), gmpy2.f_mod(diffScore[1], workerClass.ElGamalInfo.p)
            # print(f"DEBUG: First worker initial diffScore = {diffScore}")
            # diffScore[0], diffScore[1] = gmpy2.invert(entry_1.encValue[0], workerClass.ElGamalInfo.p), gmpy2.invert(entry_1.encValue[1], workerClass.ElGamalInfo.p)
            diffScore_dec = ElGamal.decrypt(workerClass.ElGamalInfo, diffScore[0], diffScore[1])
            
            if diffScore_dec.bit_length() * sk_2 < workerClass.ElGamalInfo.p.bit_length():
                diffScore[0], diffScore_dec = gmpy2.powmod(diffScore[0], sk_2, workerClass.ElGamalInfo.p), gmpy2.powmod(diffScore_dec, sk_2, workerClass.ElGamalInfo.p)

            # Randomize
            # rr_gr, rr_m = gmpy2.powmod(diffScore[0], sk_2, workerClass.ElGamalInfo.p), gmpy2.powmod(diffScore_dec, sk_2, workerClass.ElGamalInfo.p)
            new_entry.equalityCheck = [diffScore[0], diffScore_dec]

            new_entry.encValue = entry_1.encValue
            new_entry.encValueInvert = entry_1.encValueInvert
            new_entry.ID = entry_1.ID
            new_entry.noEncID = entry_1.noEncID
            return new_entry
        except Exception as e:
            log.error(f"Error processing first worker entry: {e}")
            raise

    def _process_other_worker_entry(self, entry_tmp, workerClass):
        try:
            new_entry = EntryStorage()
            numberWorkers = workerClass.numberParticipants - workerClass.numberParties
            sk_2           = 2 #gmpy2.mpz_random(rand, workerClass.ElGamalInfo.p ^ (1 / numberWorkers)) + 1
            # Decrypt ElGamal
            # entry_tmp.equalityCheck[0], entry_tmp.equalityCheck[1] = gmpy2.powmod(entry_tmp.equalityCheck[0], sk_2, workerClass.ElGamalInfo.p), gmpy2.powmod(entry_tmp.equalityCheck[1], sk_2, workerClass.ElGamalInfo.p)
            if entry_tmp.equalityCheck[1].bit_length() * sk_2 < workerClass.ElGamalInfo.p.bit_length():
                entry_tmp.equalityCheck[0], entry_tmp.equalityCheck[1] = gmpy2.powmod(entry_tmp.equalityCheck[0], sk_2, workerClass.ElGamalInfo.p), gmpy2.powmod(entry_tmp.equalityCheck[1], sk_2, workerClass.ElGamalInfo.p)
            # Randomize
            # rr_gr, rr_m = gmpy2.powmod(entry_tmp.equalityCheck[0], sk_2, workerClass.ElGamalInfo.p), gmpy2.powmod(entry_tmp.equalityCheck[1], sk_2, workerClass.ElGamalInfo.p)
            diffScore = ElGamal.decrypt(workerClass.ElGamalInfo, entry_tmp.equalityCheck[0], entry_tmp.equalityCheck[1])

            new_entry.equalityCheck = [entry_tmp.equalityCheck[0], diffScore]
            # print(f"DEBUG: before Paillier decrypt diffScore = {diffScore}")
            #  If last worker decrypt with Paillier
            if workerClass.roleNumber == (workerClass.numberParticipants - 1):
                # diffScore_dec = gmpy2.f_mod(diffScore_dec, workerClass.PaillierInfo.pkey.usquare)
                diffScore, _ = Paillier.decrypt(workerClass.PaillierInfo, diffScore)

                new_entry.equalityCheck = diffScore
            # else:
                # Re-randomize
                # Gen random number
                # s_2             = gmpy2.mpz_random(rand, workerClass.ElGamalInfo.p) + 1
                # Use public keys and private key to encrypt value of 1
                # rer_val         = 1
                # Encrypt with ElGamal public key of all workers further in mixnet
                # for EGPubKey in workerClass.ElGamalPubKeys:
                #     if EGPubKey[0] > workerClass.roleNumber:
                #         gr_s1, rer_val     = ElGamal.encrypt(workerClass.ElGamalInfo, rer_val, EGPubKey[1], s_2)
                # grm3, m_4       = entry_tmp.equalityCheck[0] * gr_s1, diffScore_dec * rer_val
                # grm3, m_4       = gmpy2.f_mod(grm3, workerClass.ElGamalInfo.p), gmpy2.f_mod(m_4, workerClass.ElGamalInfo.p)
                # diffScore         = [grm3, m_4]

            # Set new encrypted value (after decryption, re-randomization)
            new_entry.encValue = entry_tmp.encValue
            new_entry.encValueInvert = entry_tmp.encValueInvert
            new_entry.ID = entry_tmp.ID
            new_entry.noEncID = entry_tmp.noEncID
            
            return new_entry
        except Exception as e:
            log.error(f"Error processing other worker entry: {e}")
            raise

    def ComparativeMixnetScoreBatch(self, workerClass, msg_data, max_workers=None):
        import time
        start_time = time.time()
        
        # Normalize input types: ensure msg_data is a list for downstream processing
        if not isinstance(msg_data, list):
            msg_data = [msg_data]
        

        
        # Determine optimal number of threads
        if max_workers is None:
            max_workers = 2 * multiprocessing.cpu_count() - 1
    
        
        try:
            # First worker
            if workerClass.roleNumber == workerClass.numberParties:
                assert len(msg_data) == 1
                entry_1 = msg_data[0]
                
                # Prepare data for threading
                heap_entries = list(workerClass.ID_store.sorted_list)
                # log.info(f"Processing {len(heap_entries)} heap entries in parallel")
                
                # Use ThreadPoolExecutor for parallel processing
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    # Submit all tasks
                    futures = [executor.submit(self._process_first_worker_entry, entry_2, entry_1, workerClass) 
                              for entry_2 in heap_entries]
                    
                    # Collect results
                    output_message_tmp = [future.result() for future in futures]
            else:
                # Prepare data for threading
                msg_entries = list(msg_data)
                # log.info(f"Processing {len(msg_entries)} message entries in parallel")
                
                # Use ThreadPoolExecutor for parallel processing
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    # Submit all tasks
                    futures = [executor.submit(self._process_other_worker_entry, entry_tmp, workerClass) 
                              for entry_tmp in msg_entries]
                    
                    # Collect results
                    output_message_tmp = [future.result() for future in futures]

            # Permute output messages
            # perm_inds = list(range(len(output_message_tmp)))
            # seed_control.shuffle(perm_inds, "refresh_perm", workerClass.roleNumber)                   # Shuffle in-place
            # output_message = [output_message_tmp[i] for i in perm_inds]

            end_time = time.time()
            # log.info(f"ComparativeMixnetScoreBatch completed in {end_time - start_time:.2f} seconds")
            
            return(output_message_tmp)
            
        except Exception as e:
            log.error(f"Error in ComparativeMixnetScoreBatch: {e}")
            raise
