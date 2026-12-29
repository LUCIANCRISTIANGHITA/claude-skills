import contextlib
import csv
import io
import json
import os
import random
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "plugins", "leakcheck", "skills", "leakcheck",
                                "scripts"))
import leakcheck  # noqa: E402


def make_rows(n, seed, start=0):
    rng = random.Random(seed)
    return [{"id": start + i, "a": rng.random(), "b": rng.gauss(0, 1),
             "c": rng.randrange(50), "y": rng.randrange(2)} for i in range(n)]


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name

    def write(self, name, rows, encoding="utf-8", header=None):
        path = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        header = header or list(rows[0])
        with open(path, "w", newline="", encoding=encoding) as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows([row[k] for k in header] if isinstance(row, dict) else row
                             for row in rows)
        return path

    def raw(self, name, text):
        path = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(text.encode("utf-8"))
        return path

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = leakcheck.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def check(self, train, test, *extra, target="y"):
        code, out, err = self.run_cli(
            "csv", "--train", self.write("train.csv", train),
            "--test", self.write("test.csv", test), "--target", target, "--json", *extra)
        self.assertEqual(err, "")
        data = json.loads(out)
        self.assertEqual(data["exit_code"], code)
        return code, data

    def found(self, data, check, level=None):
        return [f for f in data["findings"]
                if f["check"] == check and level in (None, f["level"])]


class CsvTests(Base):
    def test_random_data_is_clean(self):
        for seed in range(5):
            code, data = self.check(make_rows(400, seed), make_rows(100, seed + 99, 1000),
                                    "--id", "id", "--group", "id")
            self.assertEqual(code, 0)
            self.assertEqual([f for f in data["findings"] if f["level"] != "info"], [])

    def test_identical_rows_agree_and_conflict(self):
        train = make_rows(100, 1)
        test = make_rows(20, 2, 1000)
        test[0] = dict(train[5], id=5000)
        test[1] = dict(train[6], id=5001, y=1 - train[6]["y"])
        code, data = self.check(train, test, "--id", "id")
        finding, = self.found(data, "duplicate-rows", "problem")
        self.assertEqual(code, 1)
        self.assertEqual(finding["count"], 2)
        self.assertEqual(finding["rows"], [1, 2])
        self.assertIn("agree for 1 and conflict for 1", finding["message"])

    def test_number_formats_bom_quotes_and_missing(self):
        train = self.raw("train.csv", '\ufeffx,z,w,y\n1,"a,b",NA,0\n2,c,5,1\n')
        test = self.raw("test.csv", 'x,z,w,y\n1.0,"a,b",,0\n3,c,5,1\n')
        code, out, _ = self.run_cli("csv", "--train", train, "--test", test,
                                    "--target", "y", "--json")
        self.assertEqual(code, 1)
        self.assertEqual(self.found(json.loads(out), "duplicate-rows")[0]["rows"], [1])
        self.assertEqual(leakcheck.canon("1e0"), "1")
        self.assertEqual(leakcheck.canon("007"), "007")
        self.assertEqual(leakcheck.canon("9007199254740993"), "9007199254740993")

    def test_low_cardinality_repeats_are_only_a_warning(self):
        rows = [{"x": i % 3, "y": (i // 3) % 2} for i in range(60)]
        code, data = self.check(rows, rows[:10])
        self.assertEqual(code, 0)
        self.assertTrue(self.found(data, "duplicate-rows", "warning"))

    def test_oversampled_rows_stay_a_problem(self):
        rows = make_rows(100, 1) * 3
        code, data = self.check(rows, rows[:10], "--id", "id")
        self.assertEqual(code, 1)
        self.assertTrue(self.found(data, "duplicate-rows", "problem"))

    def test_test_without_target_and_valid_split(self):
        train, valid, test = make_rows(60, 1), make_rows(20, 2), make_rows(20, 3)
        test[0] = dict(valid[0])
        for row in test:
            del row["y"]
        code, data = self.check(train, test, "--id", "id",
                                "--valid", self.write("valid.csv", valid))
        self.assertEqual(code, 1)
        self.assertIn("valid", self.found(data, "duplicate-rows")[0]["message"])
        self.assertTrue(self.found(data, "columns", "info"))

    def test_shared_id_and_group(self):
        train, test = make_rows(50, 1), make_rows(10, 2, 1000)
        for rows, offset in ((train, 0), (test, 100)):
            for i, row in enumerate(rows):
                row["person"] = f"p{offset + i // 2}"
        self.assertEqual(self.check(train, test, "--id", "id", "--group", "person")[0], 0)
        test[0]["id"], test[1]["person"] = train[0]["id"], train[0]["person"]
        code, data = self.check(train, test, "--id", "id", "--group", "person")
        self.assertEqual(code, 1)
        self.assertEqual(self.found(data, "shared-id")[0]["rows"], [1])
        self.assertEqual(self.found(data, "shared-group")[0]["rows"], [2])

    def timed(self, train_times, test_times):
        train, test = make_rows(len(train_times), 1), make_rows(len(test_times), 2, 1000)
        for row, value in zip(train + test, train_times + test_times):
            row["t"] = value
        return self.check(train, test, "--time", "t", "--id", "id")

    def test_time_order(self):
        train = [f"2024-01-{d:02d}" for d in range(1, 21)]
        code, data = self.timed(train, ["2024-02-01", "2024-02-02"])
        self.assertEqual((code, self.found(data, "time")), (0, []))
        code, data = self.timed(train, ["2024-01-10", "2024-02-02"])
        self.assertEqual(code, 1)
        self.assertEqual(self.found(data, "time", "problem")[0]["count"], 10)
        code, data = self.timed(train, ["2024-01-20"])
        self.assertEqual(code, 0)
        self.assertTrue(self.found(data, "time", "warning"))
        code, data = self.timed(list(range(1, 21)), [5.0])
        self.assertEqual(code, 1)

    def test_time_that_cannot_be_compared_is_not_checked(self):
        for train, test in ((["2024-01-01", "05/02/2024"], ["2024-02-01"]),
                            (["2024-01-01", "7"], ["2024-02-01"]),
                            (["2024-01-01T00:00Z"], ["2023-01-01"]),
                            (["2024-13-01"], ["2023-01-01"])):
            _, data = self.timed(train, test)
            self.assertEqual(self.found(data, "time"), [])
            self.assertTrue(any("time order" in s for s in data["not_checked"]))

    def test_exact_copy_is_a_problem(self):
        train = make_rows(100, 1)
        for row in train:
            row["copy"] = f"{row['y']}.0"
        code, data = self.check(train, make_rows_with(train, 2), "--id", "id")
        self.assertEqual(code, 1)
        self.assertTrue(self.found(data, "target-copy", "problem"))

    def test_mapping_and_strong_features_warn_but_are_not_problems(self):
        train = make_rows(500, 1)
        for row in train:
            row["word"] = "yes" if row["y"] else "no"
            row["strong"] = row["y"] * 10 + row["a"]
        code, data = self.check(train, make_rows_with(train, 2), "--id", "id")
        self.assertEqual(code, 0)
        self.assertTrue(self.found(data, "target-mapping", "warning"))
        self.assertTrue(self.found(data, "target-predictor", "warning"))

    def test_merely_good_feature_and_unique_column_not_flagged(self):
        train = make_rows(1000, 1)
        rng = random.Random(7)
        for i, row in enumerate(train):
            row["good"] = row["y"] + rng.gauss(0, 0.8)
            row["name"] = f"item-{i}"
            row["y"] = 1 if i % 100 == 0 else 0
        code, data = self.check(train, make_rows_with(train, 2), "--id", "id")
        self.assertEqual(code, 0)
        self.assertEqual(self.found(data, "target-predictor"), [])

    def test_numeric_target_correlation(self):
        rng = random.Random(3)
        train = [{"x": i, "lin": 0.0, "mono": 0.0, "noisy": 0.0, "y": rng.random()}
                 for i in range(200)]
        for row in train:
            row["lin"] = 3 * row["y"] + 1
            row["mono"] = row["y"] ** 9
            row["noisy"] = row["y"] + rng.gauss(0, 0.3)
        _, data = self.check(train, train[:1])
        names = " ".join(f["message"] for f in self.found(data, "target-correlation"))
        self.assertIn("'lin'", names)
        self.assertIn("'mono'", names)
        self.assertNotIn("'noisy'", names)

    def test_row_order_and_id_predict_target(self):
        train = make_rows(200, 1)
        for i, row in enumerate(train):
            row["y"] = "cat" if i < 100 else "dog"
        _, data = self.check(train, make_rows(10, 2, 1000), "--id", "id")
        self.assertEqual(len(self.found(data, "order", "warning")), 2)
        _, data = self.check(make_rows(200, 4), make_rows(10, 2, 1000), "--id", "id")
        self.assertEqual(self.found(data, "order"), [])

    def test_columns_constants_duplicates_and_ragged(self):
        train = self.raw("train.csv", "a,a,k,only,y\n1,2,9,3,0\n2,3,9,4,1\n5\n")
        test = self.raw("test.csv", "a,a,k,new,y\n7,8,9,1,0\n8,9,9,2,1\n")
        code, out, _ = self.run_cli("csv", "--train", train, "--test", test,
                                    "--target", "y", "--json")
        data = json.loads(out)
        text = " ".join(f["message"] for f in data["findings"])
        self.assertEqual(code, 0)
        for part in ("repeated column names", "'only' is in train", "'new' is in test",
                     "wrong number", "Constant columns in test"):
            self.assertIn(part, text)

    def test_suggests_id(self):
        _, data = self.check(make_rows(30, 1), make_rows(10, 2, 1000))
        self.assertTrue(self.found(data, "id", "info"))

    def test_could_not_run(self):
        good = self.write("good.csv", make_rows(5, 1))
        for bad in (self.raw("empty.csv", ""), self.raw("head.csv", "a,y\n"),
                    os.path.join(self.dir, "missing.csv")):
            code, _, err = self.run_cli("csv", "--train", bad, "--test", good,
                                        "--target", "y")
            self.assertEqual(code, 2)
            self.assertIn("Could not run", err)
        for extra in (["--target", "nope"], ["--target", "y", "--group", "nope"]):
            code, _, err = self.run_cli("csv", "--train", good, "--test", good, *extra)
            self.assertEqual(code, 2)

    def test_text_output_lists_what_was_not_checked(self):
        path = self.write("a.csv", make_rows(30, 1))
        code, out, _ = self.run_cli("csv", "--train", path, "--test", path,
                                    "--target", "y")
        self.assertEqual(code, 1)
        for part in ("[PROBLEM]", "Not checked:", "SMOTE", "no --time", "no --group"):
            self.assertIn(part, out)

    def test_100k_rows_are_fast(self):
        train = self.write("big.csv", make_rows(100_000, 1))
        test = self.write("small.csv", make_rows(20_000, 2, 200_000))
        start = time.perf_counter()
        code, _, _ = self.run_cli("csv", "--train", train, "--test", test,
                                  "--target", "y", "--id", "id")
        self.assertEqual(code, 0)
        self.assertLess(time.perf_counter() - start, 10)


def make_rows_with(train, seed):
    """Test rows with the same columns as train and fresh feature values."""
    rows = make_rows(30, seed, 100_000)
    for row in rows:
        for name in train[0]:
            row.setdefault(name, "z")
    return rows


class FileTests(Base):
    def test_same_content_across_splits(self):
        self.raw("train/cat/1.bin", "same")
        self.raw("train/cat/2.bin", "other")
        self.raw("test/dog/9.bin", "same")
        self.raw("test/.DS_Store", "other")
        args = ["files", "--train", os.path.join(self.dir, "train"),
                "--test", os.path.join(self.dir, "test")]
        code, out, _ = self.run_cli(*args)
        self.assertEqual(code, 1)
        self.assertIn("test/dog/9.bin = train/cat/1.bin", out)

    def test_clean_and_empty_files(self):
        self.raw("train/1", "a")
        self.raw("train/e", "")
        self.raw("test/2", "b")
        self.raw("test/e", "")
        args = ["files", "--train", os.path.join(self.dir, "train"),
                "--test", os.path.join(self.dir, "test"), "--json"]
        code, out, _ = self.run_cli(*args)
        self.assertEqual(code, 0)
        self.assertNotIn("same-file", out)

    def test_missing_folder(self):
        code, _, _ = self.run_cli("files", "--train", self.dir + "x", "--test", self.dir)
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
