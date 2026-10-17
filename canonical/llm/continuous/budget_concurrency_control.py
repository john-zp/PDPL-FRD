"""Lower the existing next-job concurrency recommendation; never change the cap.

Independent observer: no engine imports, HTTP calls, process control, migrations,
or writes to task/attempt/reservation records. Run --self-test before deployment.
"""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time

NANO = 1_000_000_000
EXPECTED_CONTRACT_SHA256 = 'ef2db3c85b81486ffca6ac02cd6c282abc622fb6749859a23bcde8f54d1aac25'


def target_concurrency(settled):
    return 1 if settled >= 9*NANO else 2 if settled >= 8*NANO else 4 if settled >= 6_500_000_000 else 8


def append_evidence(path, event):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event, sort_keys=True) + '\n')
        stream.flush()


def stop_file(root):
    for path in (root/'orchestration_state/STOP.json',
                 root/'orchestration_state/direct_validation.STOP.json',
                 root/'formal_cache/FEW_SHOT_test_completion.json',
                 root.parent/'final_results_index.json'):
        if path.exists():
            return str(path)
    return None


def tick(contract_path, expected_sha=EXPECTED_CONTRACT_SHA256):
    """One short transaction; only recommended_concurrency may be inserted/updated."""
    contract_path = Path(contract_path).resolve()
    root = contract_path.parent
    terminal = stop_file(root)
    if terminal:
        return {'status': 'STOP_FILE_PRESENT', 'path': terminal, 'terminal': True}
    raw = contract_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha:
        raise RuntimeError('CONTRACT_SHA_CHANGED')
    contract = json.loads(raw)
    store = Path(contract['store_root']).resolve()
    if store != (root/'formal_cache').resolve() or contract['budget']['ceiling_usd'] != 10:
        raise RuntimeError('NEW_STORE_OR_FIXED_BUDGET_REQUIRED')
    database = store/'trial_results.sqlite'
    if database.resolve() == Path(contract['original_cache_path']).resolve():
        raise RuntimeError('ORIGINAL_CACHE_FORBIDDEN')
    evidence = root/'budget_concurrency_adjustments.jsonl'
    # mode=rw refuses to create a missing database. No Store construction/lock theft.
    with closing(sqlite3.connect(database.as_uri()+'?mode=rw', uri=True, timeout=5)) as db:
        with db:
            db.execute('BEGIN IMMEDIATE')
            metadata = dict(db.execute('SELECT name,value FROM metadata'))
            binding = json.loads(metadata['binding'])
            if binding['contract_sha256'] != digest or binding['budget'] != contract['budget']:
                raise RuntimeError('NEW_CACHE_BINDING_CHANGED')
            if 'budget_stop' in metadata or 'STOP' in metadata:
                return {'status': 'PERSISTENT_STOP_PRESENT', 'terminal': True}
            settled, held, unknown = db.execute('''SELECT
                COALESCE(SUM(settled_nano_usd),0),
                COALESCE(SUM(CASE WHEN settled_nano_usd IS NULL THEN reserved_nano_usd ELSE 0 END),0),
                SUM(CASE WHEN state NOT IN ('SETTLED','RESERVED') THEN 1 ELSE 0 END)
                FROM budget_reservations''').fetchone()
            if unknown:
                return {'status': 'UNRESOLVED_RESERVATION_PRESENT', 'terminal': True}
            if settled < 0 or held < 0 or settled+held > 10*NANO:
                return {'status': 'BUDGET_REQUIRES_REVIEW', 'terminal': True}
            prior = int(metadata.get('recommended_concurrency', '8'))
            active = int(metadata.get('active_concurrency', '8'))
            if prior not in (1,2,4,8) or active not in (1,2,4,8):
                raise RuntimeError('INVALID_EXISTING_CONCURRENCY')
            proposed = min(prior, active, target_concurrency(settled))
            result = {'status': 'UNCHANGED', 'terminal': False,
                      'settled_public_peak_nano_usd': settled, 'held_nano_usd': held,
                      'prior_recommendation': prior, 'active_concurrency': active,
                      'recommended_concurrency': proposed, 'apply_at': 'NEXT_JOB_BOUNDARY'}
            terminal = stop_file(root)
            if terminal:
                return {'status': 'STOP_FILE_PRESENT', 'path': terminal, 'terminal': True}
            if proposed >= prior:
                return result
            result.update(status='RECOMMENDATION_LOWERED', unix=time.time())
            # Log intent first, so an interrupted commit is still inspectable.
            append_evidence(evidence, {**result, 'event': 'INTENT', 'contract_sha256': digest})
            db.execute("INSERT INTO metadata(name,value) VALUES('recommended_concurrency',?) "
                       "ON CONFLICT(name) DO UPDATE SET value=excluded.value", (str(proposed),))
        append_evidence(evidence, {**result, 'event': 'COMMITTED', 'contract_sha256': digest})
        return result


def self_test():
    """Tests use only fresh temporary stores, never a production database."""
    import tempfile
    import unittest

    class ControllerTests(unittest.TestCase):
        def setUp(self):
            self.temp = tempfile.TemporaryDirectory()
            self.addCleanup(self.temp.cleanup)
            self.root = Path(self.temp.name)/'continuous'
            (self.root/'formal_cache').mkdir(parents=True)
            (self.root/'orchestration_state').mkdir()
            self.contract = self.root/'continuous_contract.json'
            value = {'store_root': str(self.root/'formal_cache'), 'budget': {'ceiling_usd': 10},
                     'original_cache_path': str(self.root.parent/'old.sqlite')}
            self.contract.write_text(json.dumps(value), encoding='utf-8')
            self.sha = hashlib.sha256(self.contract.read_bytes()).hexdigest()
            self.database = self.root/'formal_cache/trial_results.sqlite'
            with closing(sqlite3.connect(self.database)) as db:
                db.executescript('''CREATE TABLE metadata(name TEXT PRIMARY KEY,value TEXT NOT NULL);
                    CREATE TABLE budget_reservations(attempt_id TEXT PRIMARY KEY,
                        reserved_nano_usd INTEGER,settled_nano_usd INTEGER,state TEXT);
                    CREATE TABLE tasks(x TEXT); INSERT INTO tasks VALUES('protected task');
                    CREATE TABLE attempts(x TEXT); INSERT INTO attempts VALUES('protected attempt');''')
                db.executemany('INSERT INTO metadata VALUES(?,?)', [
                    ('binding', json.dumps({'contract_sha256': self.sha, 'budget': value['budget']})),
                    ('active_concurrency', '8'), ('unrelated', 'preserve')])
                db.execute("INSERT INTO budget_reservations VALUES('settled',9000000000,6500000000,'SETTLED')")
                db.commit()

        def execute(self, sql, values=()):
            with closing(sqlite3.connect(self.database)) as db:
                db.execute(sql, values)
                db.commit()

        def snapshot(self, exclude_recommendation=False):
            with closing(sqlite3.connect(self.database)) as db:
                values = {name: db.execute('SELECT * FROM '+name).fetchall()
                          for name in ('metadata', 'tasks', 'attempts', 'budget_reservations')}
            if exclude_recommendation:
                values['metadata'] = [row for row in values['metadata'] if row[0] != 'recommended_concurrency']
            return values

        def step(self):
            return tick(self.contract, self.sha)

        def test_thresholds_and_only_allowed_metadata_change(self):
            for amount, expected in ((6499999999,8),(6500000000,4),(7999999999,4),
                                     (8000000000,2),(8999999999,2),(9000000000,1)):
                self.execute('UPDATE budget_reservations SET settled_nano_usd=?', (amount,))
                before = self.snapshot(True)
                result = self.step()
                self.assertEqual(expected, result['recommended_concurrency'])
                self.assertEqual(before, self.snapshot(True))

        def test_never_raise_existing_stricter_recommendation(self):
            self.execute("INSERT INTO metadata VALUES('recommended_concurrency','1')")
            before = self.snapshot()
            self.assertEqual('UNCHANGED', self.step()['status'])
            self.assertEqual(before, self.snapshot())

        def test_persistent_stop_untouched(self):
            self.execute("INSERT INTO metadata VALUES('budget_stop','PUBLIC_PRICE_BUDGET_CAP_BEFORE_POST')")
            before = self.snapshot()
            self.assertTrue(self.step()['terminal'])
            self.assertEqual(before, self.snapshot())

        def test_unknown_reservation_untouched(self):
            self.execute("INSERT INTO budget_reservations VALUES('unknown',314649600,NULL,'UNKNOWN_HELD')")
            before = self.snapshot()
            self.assertEqual('UNRESOLVED_RESERVATION_PRESENT', self.step()['status'])
            self.assertEqual(before, self.snapshot())

        def test_inflight_reservation_untouched(self):
            self.execute("INSERT INTO budget_reservations VALUES('live',314649600,NULL,'RESERVED')")
            before = self.snapshot(True)
            self.assertEqual(4, self.step()['recommended_concurrency'])
            self.assertEqual(before, self.snapshot(True))

        def test_terminal_files_untouched(self):
            paths = [self.root/'orchestration_state/STOP.json',
                     self.root/'orchestration_state/direct_validation.STOP.json',
                     self.root/'formal_cache/FEW_SHOT_test_completion.json',
                     self.root.parent/'final_results_index.json']
            before = self.snapshot()
            for path in paths:
                path.write_text('{}')
                self.assertTrue(self.step()['terminal'])
                self.assertEqual(before, self.snapshot())
                path.unlink()

        def test_binding_mismatch_refused(self):
            self.execute("UPDATE metadata SET value='{}' WHERE name='binding'")
            before = self.snapshot()
            with self.assertRaises((KeyError, RuntimeError)):
                self.step()
            self.assertEqual(before, self.snapshot())

        def test_missing_database_not_created(self):
            self.database.unlink()
            with self.assertRaises(sqlite3.OperationalError):
                self.step()
            self.assertFalse(self.database.exists())

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ControllerTests)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract', type=Path)
    parser.add_argument('--interval', type=int, default=30)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        return 0 if self_test() else 1
    if args.contract is None or not 5 <= args.interval <= 60:
        parser.error('--contract and an interval between 5 and 60 seconds are required')
    previous = None
    while True:
        result = tick(args.contract)
        if result != previous:
            print(json.dumps(result, sort_keys=True), flush=True)
            previous = result
        if result['terminal'] or args.once:
            return 0
        time.sleep(args.interval)


if __name__ == '__main__':
    raise SystemExit(main())
