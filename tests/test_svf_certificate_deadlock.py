import asyncio
import hashlib
import os
import sqlite3
import sys
import tempfile
import types
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _import_node_module():
    if "node" in sys.modules:
        return sys.modules["node"]
    prev_cwd = os.getcwd()
    td = tempfile.mkdtemp(prefix="munex_svf_test_")
    os.chdir(td)
    try:
        if REPO_ROOT not in sys.path:
            sys.path.insert(0, REPO_ROOT)
        if "eth_utils" not in sys.modules:
            m = types.ModuleType("eth_utils")
            m.keccak = lambda d=b"": hashlib.sha3_256(
                d if isinstance(d, bytes) else str(d).encode()
            ).digest()
            sys.modules["eth_utils"] = m
        for name in (
            "py_ecc",
            "py_ecc.optimized_bls12_381",
            "py_ecc.bls",
            "py_ecc.bls.hash_to_curve",
            "py_ecc.secp256k1",
        ):
            if name not in sys.modules:
                mod = types.ModuleType(name)
                mod.__path__ = []
                mod.__getattr__ = lambda attr: object()
                sys.modules[name] = mod
        import node  # type: ignore

        return node
    finally:
        os.chdir(prev_cwd)


class _FakeAsyncTx:
    def __init__(self, db):
        self._db = db

    async def __aenter__(self):
        self._db.tx_depth += 1
        self._db.tx_count += 1
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self._db.tx_depth -= 1
        if exc_type is None:
            self._db.conn.commit()
        else:
            self._db.conn.rollback()
        return False


class _FakeAsyncSQLiteDB:
    db_type = "sqlite"

    def __init__(self, db_path=":memory:", auto_vacuum=None):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        if auto_vacuum is not None:
            self.conn.execute(f"PRAGMA auto_vacuum={auto_vacuum}")
        if db_path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(
            """
            CREATE TABLE blocks (
                id INTEGER PRIMARY KEY,
                hash TEXT
            );
            CREATE TABLE transactions (
                tx_hash TEXT PRIMARY KEY,
                block_id INTEGER DEFAULT -1
            );
            CREATE TABLE svf_certificates (
                evidence_epoch INTEGER PRIMARY KEY
            );
            CREATE TABLE svf_evidence (
                epoch_id INTEGER NOT NULL,
                height INTEGER NOT NULL,
                block_hash TEXT,
                winner_pubkey TEXT,
                attested_size INTEGER,
                attestation_weight TEXT,
                growth_present INTEGER,
                record_hash TEXT,
                PRIMARY KEY (epoch_id, height)
            );
            """
        )
        self.tx_depth = 0
        self.tx_count = 0
        self.executed_sql = []

    async def transaction(self):
        return _FakeAsyncTx(self)

    async def execute_dml(self, sql, *params):
        self.executed_sql.append(sql)
        cur = self.conn.execute(sql, params)
        if self.tx_depth == 0:
            self.conn.commit()
        return str(cur.rowcount)

    async def fetch(self, sql, *params):
        self.executed_sql.append(sql)
        cur = self.conn.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]

    def close(self):
        self.conn.close()


class _FakeBlockRepo:
    def __init__(self, blocks_by_id):
        self._blocks = dict(blocks_by_id)
        self.lookups = []

    async def get_by_id(self, block_id):
        self.lookups.append(block_id)
        return self._blocks.get(block_id)


class TestSVFCertificateDeadlock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.node = _import_node_module()

    def setUp(self):
        self._orig_is_test = self.node.SVF_KEY_IS_TEST
        self._orig_dkg = self.node.SVF_KEY_DKG
        self._orig_gpk = self.node.SVF_GROUP_PUBLIC_KEY
        self._orig_gen = self.node._svf_committee_generate_certificate
        self._orig_prune = self.node.PRUNE_BLOCKS

        self.node.SVF_KEY_IS_TEST = True
        self.node.SVF_KEY_DKG = {"mock": True}
        self.node.SVF_GROUP_PUBLIC_KEY = b"\x11" * 48
        self.gen_calls = 0

        def _mock_gen(dkg, root, cid, ce, ep, ws, we, ah):
            self.gen_calls += 1
            return {
                "evidence_epoch": ep,
                "committee_epoch": ce,
                "anchor_block_hash": ah,
                "evidence_root": root.hex(),
                "group_pubkey": self.node.SVF_GROUP_PUBLIC_KEY.hex(),
                "threshold_signature": f"{self.gen_calls:02x}" * 96,
            }

        self.node._svf_committee_generate_certificate = _mock_gen

    def tearDown(self):
        self.node.SVF_KEY_IS_TEST = self._orig_is_test
        self.node.SVF_KEY_DKG = self._orig_dkg
        self.node.SVF_GROUP_PUBLIC_KEY = self._orig_gpk
        self.node._svf_committee_generate_certificate = self._orig_gen
        self.node.PRUNE_BLOCKS = self._orig_prune

    def _make_epoch_recs(self, epoch):
        start = epoch * self.node.SVF_EPOCH_BLOCKS
        return [{"block_id": h} for h in range(start, start + self.node.SVF_EPOCH_BLOCKS)]

    def _make_consensus(self, store, roots, certs, cached_blocks, db_blocks):
        fake_node = types.SimpleNamespace(
            svf_evidence_store=store,
            svf_epoch_roots=roots,
            svf_certificates=certs,
            blocks=cached_blocks,
        )
        repo = _FakeBlockRepo(db_blocks)
        fc = types.SimpleNamespace(
            node=fake_node,
            block_repo=repo,
            _pending_svf_certificates=[],
        )
        return fc, repo

    def test_maturity_decoupled_from_prune_blocks(self):
        epoch = 104
        end = epoch * 100 + 99
        anchor_hash = "ab" * 32
        fc, _ = self._make_consensus(
            store={epoch: self._make_epoch_recs(epoch)},
            roots={epoch: (b"\x22" * 32, 100)},
            certs={},
            cached_blocks=[{"id": end, "hash": anchor_hash}],
            db_blocks={},
        )

        # Too early: end + SVF_PRUNE_MATURITY_LAG (not strictly greater)
        asyncio.run(self.node.PoSWConsensus._svf_prepare_pending_certificate(fc, end + 100))
        self.assertEqual(fc._pending_svf_certificates, [])

        # Mature at end + 101 (no need to wait for end + PRUNE_BLOCKS = end + 10001)
        asyncio.run(self.node.PoSWConsensus._svf_prepare_pending_certificate(fc, end + 101))
        self.assertEqual(len(fc._pending_svf_certificates), 1)
        self.assertEqual(fc._pending_svf_certificates[0]["evidence_epoch"], epoch)
        self.assertEqual(fc._pending_svf_certificates[0]["anchor_block_hash"], anchor_hash)

    def test_anchor_lookup_falls_back_to_db_after_cache_eviction(self):
        epoch = 104
        end = epoch * 100 + 99
        anchor_hash = "cd" * 32
        block_id = end + 101
        fc, repo = self._make_consensus(
            store={epoch: self._make_epoch_recs(epoch)},
            roots={epoch: (b"\x33" * 32, 100)},
            certs={},
            cached_blocks=[{"id": block_id - 1, "hash": "ef" * 32}],
            db_blocks={end: {"id": end, "hash": anchor_hash}},
        )

        asyncio.run(self.node.PoSWConsensus._svf_prepare_pending_certificate(fc, block_id))
        self.assertEqual(repo.lookups, [end])
        self.assertEqual(len(fc._pending_svf_certificates), 1)
        self.assertEqual(fc._pending_svf_certificates[0]["anchor_block_hash"], anchor_hash)

    def test_expired_ancient_epoch_not_backfilled(self):
        epoch = 104
        end = epoch * 100 + 99
        block_id = end + self.node.SVF_CERT_FLOOR_MAX_AGE + 1
        fc, _ = self._make_consensus(
            store={epoch: self._make_epoch_recs(epoch)},
            roots={epoch: (b"\x44" * 32, 100)},
            certs={},
            cached_blocks=[],
            db_blocks={end: {"id": end, "hash": "12" * 32}},
        )

        asyncio.run(self.node.PoSWConsensus._svf_prepare_pending_certificate(fc, block_id))
        self.assertEqual(fc._pending_svf_certificates, [])

    def test_evidence_restore_window_retains_mature_epochs_even_with_small_prune_blocks(self):
        tip_h = 16300
        for prune_blocks in (10000, 100, 50):
            ev_window = max(
                int(prune_blocks),
                int(self.node.SVF_CERT_FLOOR_MAX_AGE) + int(self.node.SVF_EPOCH_BLOCKS),
            )
            earliest_epoch = max(0, (tip_h - ev_window) // self.node.SVF_EPOCH_BLOCKS)
            self.assertLessEqual(earliest_epoch, 161)

    def test_prune_floor_advances_after_certification_and_expires_with_margin(self):
        db = _FakeAsyncSQLiteDB()
        try:
            for ep in (104, 159, 161, 162):
                for offset in range(100):
                    h = ep * 100 + offset
                    db.conn.execute(
                        "INSERT INTO svf_evidence VALUES (?, ?, '', '', 5, '1', 0, '')",
                        (ep, h),
                    )
            db.conn.commit()

            # At height 16300:
            # - epoch 104 (end=10499): past 10499 + 300 + 100 (10899) -> expired
            # - epoch 159 (end=15999): 15999 + 300 = 16299 < 16300, BUT within +SVF_EPOCH_BLOCKS margin (16399) -> STILL protected!
            fake_node = types.SimpleNamespace(db=db, height=16300)
            floor_margin = asyncio.run(self.node.MicroCoreNode._prune_floor(fake_node))
            self.assertEqual(floor_margin, 15900)

            # At height 16400: epoch 159 (end=15999) > 15999 + 300 + 100 (16399) -> expires; floor advances to 16100
            fake_node.height = 16400
            floor_after_margin = asyncio.run(self.node.MicroCoreNode._prune_floor(fake_node))
            self.assertEqual(floor_after_margin, 16100)

            # Certify epoch 161 -> floor advances to 16200
            db.conn.execute("INSERT INTO svf_certificates VALUES (161)")
            db.conn.commit()
            floor_after_161 = asyncio.run(self.node.MicroCoreNode._prune_floor(fake_node))
            self.assertEqual(floor_after_161, 16200)

            # Certify epoch 162 -> floor advances to current epoch 16400
            db.conn.execute("INSERT INTO svf_certificates VALUES (162)")
            db.conn.commit()
            floor_after_162 = asyncio.run(self.node.MicroCoreNode._prune_floor(fake_node))
            self.assertEqual(floor_after_162, 16400)
        finally:
            db.close()

    def test_r50_cert_cache_invalidates_on_root_anchor_change_or_reorg_clear(self):
        epoch = 104
        end = epoch * 100 + 99
        block_id = end + 101
        root_a = b"\x22" * 32
        root_b = b"\x99" * 32
        anchor_a = "aa" * 32
        anchor_b = "bb" * 32

        fc, _ = self._make_consensus(
            store={epoch: self._make_epoch_recs(epoch)},
            roots={epoch: (root_a, 100)},
            certs={},
            cached_blocks=[{"id": end, "hash": anchor_a}],
            db_blocks={},
        )

        # First call generates cert #1
        asyncio.run(self.node.PoSWConsensus._svf_prepare_pending_certificate(fc, block_id))
        self.assertEqual(self.gen_calls, 1)
        sig1 = fc._pending_svf_certificates[0]["threshold_signature"]

        # Same (epoch, root, anchor) reuses cache without regenerating
        asyncio.run(self.node.PoSWConsensus._svf_prepare_pending_certificate(fc, block_id + 1))
        self.assertEqual(self.gen_calls, 1)
        self.assertEqual(fc._pending_svf_certificates[0]["threshold_signature"], sig1)

        # Anchor hash changes after reorg -> must NOT serve stale cached cert
        fc.node.blocks = [{"id": end, "hash": anchor_b}]
        asyncio.run(self.node.PoSWConsensus._svf_prepare_pending_certificate(fc, block_id + 2))
        self.assertEqual(self.gen_calls, 2)
        self.assertEqual(fc._pending_svf_certificates[0]["anchor_block_hash"], anchor_b)
        self.assertNotEqual(fc._pending_svf_certificates[0]["threshold_signature"], sig1)

        # Evidence root changes -> must NOT serve stale cached cert
        fc.node.svf_epoch_roots[epoch] = (root_b, 100)
        asyncio.run(self.node.PoSWConsensus._svf_prepare_pending_certificate(fc, block_id + 3))
        self.assertEqual(self.gen_calls, 3)
        self.assertEqual(fc._pending_svf_certificates[0]["evidence_root"], root_b.hex())

        # Explicit reorg cache clear forces regeneration even for unchanged inputs
        fc._r50_cert_cache.clear()
        asyncio.run(self.node.PoSWConsensus._svf_prepare_pending_certificate(fc, block_id + 4))
        self.assertEqual(self.gen_calls, 4)

    def test_cleanup_prune_preserves_genesis_and_pending_txs_and_uses_global_prune_blocks(self):
        for auto_vacuum in ("NONE", "INCREMENTAL"):
            with self.subTest(auto_vacuum=auto_vacuum):
                with tempfile.TemporaryDirectory() as td:
                    db_path = os.path.join(td, "test.db")
                    db = _FakeAsyncSQLiteDB(db_path=db_path, auto_vacuum=auto_vacuum)
                    try:
                        # Seed genesis (id=0), old blocks (1..599), recent blocks (600..1099)
                        for bid in (0, 1, 100, 599, 600, 1099):
                            db.conn.execute("INSERT INTO blocks VALUES (?, ?)", (bid, f"h{bid}"))
                        # Seed pending mempool tx (block_id=-1), genesis tx (0), old tx (100), recent tx (600)
                        db.conn.execute("INSERT INTO transactions VALUES ('pending_tx', -1)")
                        db.conn.execute("INSERT INTO transactions VALUES ('genesis_tx', 0)")
                        db.conn.execute("INSERT INTO transactions VALUES ('old_tx', 100)")
                        db.conn.execute("INSERT INTO transactions VALUES ('recent_tx', 600)")
                        # Seed current-epoch evidence so _prune_floor doesn't fail closed
                        for offset in range(100):
                            db.conn.execute(
                                "INSERT INTO svf_evidence VALUES (?, ?, '', '', 5, '1', 0, '')",
                                (10, 1000 + offset),
                            )
                        db.conn.commit()

                        # Global PRUNE_BLOCKS=500 must win over stale config value 99999
                        self.node.PRUNE_BLOCKS = 500
                        fake_node = types.SimpleNamespace(
                            db=db,
                            height=1100,
                            config={"consensus": {"prune_blocks": 99999}},
                            _last_pruned_height=0,
                        )
                        fake_node._prune_floor = types.MethodType(
                            self.node.MicroCoreNode._prune_floor, fake_node
                        )

                        pruned = asyncio.run(self.node.MicroCoreNode._prune_once(fake_node))
                        self.assertEqual(pruned, 600)
                        self.assertEqual(fake_node._last_pruned_height, 600)
                        self.assertEqual(db.tx_count, 1)

                        remaining_blocks = [
                            r[0] for r in db.conn.execute("SELECT id FROM blocks ORDER BY id").fetchall()
                        ]
                        self.assertEqual(remaining_blocks, [0, 600, 1099])

                        remaining_txs = {
                            r[0]: r[1]
                            for r in db.conn.execute("SELECT tx_hash, block_id FROM transactions").fetchall()
                        }
                        self.assertEqual(remaining_txs, {"pending_tx": -1, "recent_tx": 600})

                        # Verified incremental_vacuum & wal_checkpoint ran gracefully on both modes
                        self.assertTrue(any("incremental_vacuum" in s for s in db.executed_sql))
                        self.assertTrue(any("wal_checkpoint(TRUNCATE)" in s for s in db.executed_sql))

                        # Second call at same height is a no-op (does not re-run deletes or pragmas)
                        prev_sql_count = len(db.executed_sql)
                        pruned_again = asyncio.run(self.node.MicroCoreNode._prune_once(fake_node))
                        self.assertEqual(pruned_again, 0)
                        self.assertEqual(db.tx_count, 1)
                        # Only _prune_floor SELECTs ran; no DELETE/PRAGMA re-executed
                        new_sql = db.executed_sql[prev_sql_count:]
                        self.assertFalse(any("DELETE" in s or "PRAGMA" in s for s in new_sql))
                    finally:
                        db.close()


if __name__ == "__main__":
    unittest.main()
