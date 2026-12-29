#!/usr/bin/env python3
"""Look for data leakage between train, validation and test data.

Exit codes: 0 = no problems found, 1 = problems found, 2 = could not run.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import sys
from collections import Counter

MISSING = {"", "na", "n/a", "nan", "null"}
NUMBER = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?\Z")
INTEGER = re.compile(r"[+-]?\d+\Z")
ISO = re.compile(
    r"(\d{4})-(\d\d)-(\d\d)(?:[T ](\d\d):(\d\d)(?::(\d\d)(\.\d+)?)?"
    r"(Z|[+-]\d\d:?\d\d)?)?\Z")
FOLDS = 5
BINS = 20
MIN_ROWS = 20
ROW_NOTE = "Row numbers count data rows from 1 (the header is not counted)."

CODE_PATTERNS = [
    "fit or fit_transform (scaler, imputer, encoder, PCA, vocabulary) before the split",
    "feature selection that looks at the target before the split",
    "target / mean encoding computed outside the cross-validation folds",
    "SMOTE or other oversampling before the split",
    "shuffled split or shuffled K-fold on time series data",
    "early stopping, model choice or threshold tuning on the test set",
    "aggregate features computed over all rows, including future or test rows",
]


class CannotRun(Exception):
    pass


def canon(text):
    """Normalise a cell: None if missing, and make 1, 1.0 and 1e0 equal."""
    s = text.strip()
    if s.lower() in MISSING:
        return None
    if not NUMBER.match(s):
        return s
    digits = s.lstrip("+-")
    if len(digits) > 1 and digits[0] == "0" and digits[1].isdigit():
        return s  # leading zeros: an identifier such as 007, not a number
    if INTEGER.match(s):
        return str(int(s)) if len(s) < 100 else s
    value = float(s)
    if not math.isfinite(value):
        return s
    if value.is_integer() and abs(value) < 2 ** 53:
        return str(int(value))
    return repr(value)


def to_float(value):
    if value is None or not NUMBER.match(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


class Table:
    def __init__(self, name, path):
        self.name = name
        csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))
        try:
            with open(path, "r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.reader(handle)
                header = next(reader, None)
                if header is None:
                    raise CannotRun(f"{name} file is empty")
                width = len(header)
                columns = [[] for _ in range(width)]
                cache = {}
                self.ragged = []
                count = 0
                for row in reader:
                    if not row:
                        continue
                    count += 1
                    if len(row) != width:
                        self.ragged.append(count)
                        row = (row + [""] * width)[:width]
                    for column, cell in zip(columns, row):
                        value = cache.get(cell, False)
                        if value is False:
                            value = cache[cell] = canon(cell)
                        column.append(value)
        except (OSError, UnicodeDecodeError, csv.Error) as error:
            raise CannotRun(f"cannot read {name} file: {error}")
        if count == 0:
            raise CannotRun(f"{name} file has a header but no data rows")
        self.rows = count
        self.columns = {}
        self.duplicates = []
        for title, column in zip(header, columns):
            key, number = title.strip(), 1
            while key in self.columns:
                number += 1
                key = f"{title.strip()}__{number}"
            if number > 1:
                self.duplicates.append(title.strip())
            self.columns[key] = column


class Report:
    def __init__(self):
        self.findings = []
        self.not_checked = []

    def add(self, level, check, message, count=None, rows=()):
        self.findings.append({
            "level": level, "check": check, "message": message,
            "count": count, "rows": list(rows)[:3]})

    def skip(self, message):
        self.not_checked.append(message)

    def exit_code(self):
        return 1 if any(f["level"] == "problem" for f in self.findings) else 0


# ---------------------------------------------------------------- statistics

def pearson(xs, ys):
    n = len(xs)
    mx, my = math.fsum(xs) / n, math.fsum(ys) / n
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    sx = max(map(abs, dx), default=0)
    sy = max(map(abs, dy), default=0)
    if not sx or not sy or not math.isfinite(sx) or not math.isfinite(sy):
        return 0.0
    dx = [x / sx for x in dx]
    dy = [y / sy for y in dy]
    bottom = math.sqrt(math.fsum(x * x for x in dx) * math.fsum(y * y for y in dy))
    return math.fsum(x * y for x, y in zip(dx, dy)) / bottom if bottom else 0.0


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    for end in range(1, len(order) + 1):
        if end == len(order) or values[order[end]] != values[order[start]]:
            for i in order[start:end]:
                result[i] = (start + end - 1) / 2
            start = end
    return result


def quantile_bins(numbers):
    """Map numbers (None allowed) to equal-sized bins; ties share a bin."""
    present = sorted(x for x in numbers if x is not None)
    first = {}
    for position, x in enumerate(present):
        first.setdefault(x, position)
    return [None if x is None else first[x] * BINS // len(present) for x in numbers]


def out_of_fold(keys, labels, folds):
    """Accuracy of 'majority label of this value', learned on the other folds."""
    total, inside, overall = {}, {}, Counter(labels)
    fold_labels = [Counter() for _ in range(FOLDS)]
    for key, label, fold in zip(keys, labels, folds):
        total.setdefault(key, Counter())[label] += 1
        inside.setdefault((fold, key), Counter())[label] += 1
        fold_labels[fold][label] += 1
    fallback = []
    for fold in range(FOLDS):
        rest = overall - fold_labels[fold]
        fallback.append(rest.most_common(1)[0][0] if rest else None)
    correct = 0
    for (fold, key), here in inside.items():
        best, best_count = fallback[fold], 0
        for label, count in total[key].items():
            others = count - here.get(label, 0)
            if others > best_count:
                best, best_count = label, others
        correct += here.get(best, 0)
    return correct / len(labels)


def error_removed(keys, labels, folds):
    base = max(Counter(labels).values()) / len(labels)
    if base >= 1:
        return 0.0, 1.0, 1.0
    accuracy = out_of_fold(keys, labels, folds)
    return (accuracy - base) / (1 - base), accuracy, base


def one_to_one(values, labels):
    forward, backward = {}, {}
    for v, y in zip(values, labels):
        if forward.setdefault(v, y) != y or backward.setdefault(y, v) != v:
            return False
    return len(forward) > 1 and len(labels) >= 2 * len(forward)


# ---------------------------------------------------------------- csv checks

def parse_time(value):
    number = to_float(value)
    if number is not None:
        return "number", number
    match = ISO.match(value)
    if not match:
        return None, None
    year, month, day, hour, minute, second, fraction, zone = match.groups()
    try:
        moment = dt.datetime(
            int(year), int(month), int(day), int(hour or 0), int(minute or 0),
            int(second or 0), int(float(fraction or 0) * 1_000_000))
    except ValueError:
        return None, None
    seconds = (moment - dt.datetime(1970, 1, 1)).total_seconds()
    if zone and zone != "Z":
        sign = 1 if zone[0] == "+" else -1
        seconds -= sign * (int(zone[1:3]) * 3600 + int(zone[-2:]) * 60)
    return ("zoned date" if zone else "date"), seconds


def check_time(report, tables, column):
    parsed, kinds = {}, set()
    for table in tables:
        if column not in table.columns:
            report.skip(f"time order: column '{column}' is not in {table.name}")
            continue
        values, bad, missing = [], 0, 0
        for text in table.columns[column]:
            if text is None:
                missing += 1
                values.append(None)
                continue
            kind, number = parse_time(text)
            if kind is None:
                bad += 1
            else:
                kinds.add(kind)
            values.append(number)
        if bad:
            report.skip(f"time order: {bad} values of '{column}' in {table.name} "
                        "are not numbers or ISO dates")
            return
        if missing:
            report.skip(f"time order: {missing} rows of {table.name} have no time")
        parsed[table.name] = values
    if len(kinds) > 1:
        report.skip(f"time order: '{column}' mixes formats ({', '.join(sorted(kinds))})")
        return
    names = [t.name for t in tables if t.name in parsed]
    for i, early in enumerate(names):
        for late in names[i + 1:]:
            known = [v for v in parsed[late] if v is not None]
            if not known:
                report.skip(f"time order: {late} has no usable times")
                continue
            start = min(known)
            after = [n for n, v in enumerate(parsed[early], 1)
                     if v is not None and v > start]
            same = [n for n, v in enumerate(parsed[early], 1) if v == start]
            if after:
                report.add("problem", "time", f"{early} has rows later than the earliest "
                           f"{late} time ({len(same)} more are exactly equal to it).",
                           len(after), after)
            elif same:
                report.add("warning", "time", f"{early} has rows with the same time as the "
                           f"earliest {late} row; check where the cut should be.",
                           len(same), same)


def row_keys(table, names):
    return list(zip(*(table.columns[n] for n in names)))


def check_duplicates(report, tables, target, features):
    if not features:
        report.skip("identical rows: no feature columns shared by all files")
        return
    keys = {t.name: row_keys(t, features) for t in tables}
    train_counts = Counter(keys["train"])
    repeated = sum(c for c in train_counts.values() if c > 1) / tables[0].rows
    # Repeats are only natural when every feature has few values; copied or
    # oversampled rows with rich features must stay a problem.
    widest = max(len(set(tables[0].columns[n])) for n in features)
    coarse = widest <= max(20, tables[0].rows // 20)
    natural = len(features) <= 2 or (repeated > 0.2 and coarse)
    for i, left in enumerate(tables):
        for right in tables[i + 1:]:
            labels = {}
            column = left.columns.get(target)
            for n, key in enumerate(keys[left.name]):
                labels.setdefault(key, set()).add(column[n] if column else None)
            hits, agree, conflict = [], 0, 0
            other = right.columns.get(target)
            for n, key in enumerate(keys[right.name]):
                if key in labels and any(v is not None for v in key):
                    hits.append(n + 1)
                    if column and other and other[n] is not None:
                        if other[n] in labels[key]:
                            agree += 1
                        else:
                            conflict += 1
            if not hits:
                continue
            text = (f"{right.name} rows have exactly the same features as rows in "
                    f"{left.name}")
            if agree or conflict:
                text += f"; labels agree for {agree} and conflict for {conflict}"
            else:
                text += "; labels could not be compared"
            if natural:
                text += (". Features repeat often by nature here, so this may be "
                         "expected: check")
            report.add("warning" if natural else "problem", "duplicate-rows",
                       f"{text}. Row numbers are from {right.name}.", len(hits), hits)


def check_shared(report, tables, column, check, what):
    for table in tables:
        if column not in table.columns:
            report.skip(f"{what}: column '{column}' is not in {table.name}")
    present = [t for t in tables if column in t.columns]
    for i, left in enumerate(present):
        seen = set(left.columns[column]) - {None}
        for right in present[i + 1:]:
            hits = [n for n, v in enumerate(right.columns[column], 1) if v in seen]
            if hits:
                values = len({right.columns[column][n - 1] for n in hits})
                report.add("problem", check, f"{values} values of {what} '{column}' are in "
                           f"both {left.name} and {right.name}. Row numbers are from "
                           f"{right.name}.", len(hits), hits)


def check_columns(report, tables, target):
    train = tables[0]
    for table in tables:
        if table.duplicates:
            report.add("warning", "columns", f"{table.name} has repeated column names: "
                       f"{', '.join(table.duplicates)} (copies are renamed name__2).",
                       len(table.duplicates))
        if table.ragged:
            report.add("warning", "columns", f"{table.name} has rows with a wrong number of "
                       "fields; they were padded or cut.", len(table.ragged), table.ragged)
        constant = [n for n, c in table.columns.items()
                    if table.rows > 1 and len(set(c)) == 1]
        if constant:
            report.add("info", "constant", f"Constant columns in {table.name}: "
                       f"{', '.join(constant)}.", len(constant))
    for other in tables[1:]:
        for name in train.columns:
            if name in other.columns:
                continue
            if name == target:
                report.add("info", "columns", f"{other.name} has no target column "
                           f"'{target}', so its labels were not compared.")
            else:
                report.add("warning", "columns", f"Column '{name}' is in train but not in "
                           f"{other.name}. Is it known at prediction time?")
        for name in other.columns:
            if name not in train.columns:
                report.add("warning", "columns",
                           f"Column '{name}' is in {other.name} but not in train.")


def check_target(report, train, target, skip_columns):
    column = train.columns[target]
    keep = [n for n, y in enumerate(column) if y is not None]
    labels = [column[n] for n in keep]
    if len(keep) < MIN_ROWS or len(set(labels)) < 2:
        report.skip(f"features that give away the target: needs at least {MIN_ROWS} "
                    "labelled train rows and two different target values")
        return
    numbers = [to_float(y) for y in labels]
    numeric = all(y is not None for y in numbers) and len(set(labels)) > 2
    categorical = not numeric or len(set(labels)) <= 20
    folds = [i % FOLDS for i in range(len(keep))]
    random.Random(0).shuffle(folds)
    for name, full in train.columns.items():
        if name == target or name in skip_columns:
            continue
        values = [full[n] for n in keep]
        if values == labels:
            report.add("problem", "target-copy", f"Column '{name}' is an exact copy of the "
                       "target in train.", len(keep), [n + 1 for n in keep[:3]])
            continue
        if one_to_one(values, labels):
            report.add("warning", "target-mapping", f"Column '{name}' maps one-to-one to "
                       "the target in train. It may be the target under another name.",
                       len(keep))
            continue
        converted = [to_float(v) for v in values]
        is_numeric = all(x is not None for x, v in zip(converted, values) if v is not None)
        if numeric and is_numeric:
            pairs = [(x, y) for x, y in zip(converted, numbers) if x is not None]
            if len(pairs) >= MIN_ROWS:
                xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
                r = pearson(xs, ys)
                if abs(r) <= 0.98:
                    r = pearson(ranks(xs), ranks(ys))
                if abs(r) > 0.98:
                    report.add("warning", "target-correlation", f"Column '{name}' has "
                               f"correlation {r:.4f} with the target in train. Check that "
                               "it is known before the outcome.", len(pairs))
                    continue
        if categorical:
            keys = values
            if is_numeric and len(set(values)) > BINS:
                keys = quantile_bins(converted)
            removed, accuracy, base = error_removed(keys, labels, folds)
            if removed >= 0.9:
                report.add("warning", "target-predictor", f"Column '{name}' alone predicts "
                           f"the target with accuracy {accuracy:.3f} (always guessing the "
                           f"most common class gives {base:.3f}). It may be a strong real "
                           "feature or a leak.", len(keep))


def check_order(report, train, target, id_column):
    column = train.columns[target]
    keep = [n for n, y in enumerate(column) if y is not None]
    labels = [column[n] for n in keep]
    if len(keep) < 50 or len(set(labels)) < 2:
        report.skip("row order / id against target: needs at least 50 labelled rows")
        return
    sources = [("Row order", [float(n) for n in keep])]
    if id_column in train.columns:
        ids = [to_float(train.columns[id_column][n]) for n in keep]
        if all(x is not None for x in ids):
            sources.append((f"The id column '{id_column}'", ids))
        else:
            report.skip("id against target: the id is not a plain number")
    numbers = [to_float(y) for y in labels]
    numeric = all(y is not None for y in numbers) and len(set(labels)) > 20
    folds = [i % FOLDS for i in range(len(keep))]
    random.Random(0).shuffle(folds)
    for title, values in sources:
        if numeric:
            r = pearson(ranks(values), ranks(numbers))
            found, detail = abs(r) > 0.5, f"rank correlation {r:.3f}"
        else:
            removed, accuracy, base = error_removed(quantile_bins(values), labels, folds)
            found = removed >= 0.5
            detail = f"accuracy {accuracy:.3f} against a baseline of {base:.3f}"
        if found:
            report.add("warning", "order", f"{title} predicts the target ({detail}). The "
                       "file may be sorted by label, or there is a real trend in time.",
                       len(keep))


def run_csv(args):
    paths = [("train", args.train), ("valid", args.valid), ("test", args.test)]
    tables = [Table(name, path) for name, path in paths if path]
    train = tables[0]
    groups = args.group or []
    for name in [args.target, args.id, args.time, *groups]:
        if name is not None and name not in train.columns:
            raise CannotRun(f"column '{name}' is not in the train file")
    report = Report()
    check_columns(report, tables, args.target)
    features = [n for n in train.columns
                if n not in (args.target, args.id)
                and all(n in t.columns for t in tables)]
    if not args.id:
        looks = [n for n in features
                 if re.search(r"(^|_)(id|index)$|^$|^unnamed", n, re.I)
                 and len(set(train.columns[n])) == train.rows]
        if looks:
            report.add("info", "id", f"Columns that look like row ids: "
                       f"{', '.join(n or '(no name)' for n in looks)}. Pass --id, otherwise "
                       "they hide identical rows.", len(looks))
        report.skip("the same id in two splits (no --id given)")
    check_duplicates(report, tables, args.target, features)
    if args.id:
        check_shared(report, tables, args.id, "shared-id", "id")
    for name in groups:
        check_shared(report, tables, name, "shared-group", "group")
    if not groups:
        report.skip("the same group (person, device, session, source) on both sides "
                    "(no --group given)")
    if args.time:
        check_time(report, tables, args.time)
    else:
        report.skip("time order (no --time given)")
    check_target(report, train, args.target, {args.id})
    check_order(report, train, args.target, args.id)
    report.skip("near-duplicate rows (rounding, spelling, re-exports)")
    report.skip("leaks made by combining several columns, and whether each column is "
                "really known at prediction time")
    return report


# ---------------------------------------------------------------- file checks

def hash_tree(name, root):
    if not os.path.isdir(root):
        raise CannotRun(f"{name}: not a folder: {root}")

    def fail(error):
        raise CannotRun(f"{name}: cannot list a folder: {error}")

    hashes, empty = {}, 0
    for folder, folders, files in os.walk(root, onerror=fail):
        folders[:] = sorted(f for f in folders if not f.startswith("."))
        for file in sorted(files):
            if file.startswith(".") or file.lower() in ("thumbs.db", "desktop.ini"):
                continue
            path = os.path.join(folder, file)
            digest, size = hashlib.sha256(), 0
            try:
                with open(path, "rb") as handle:
                    for chunk in iter(lambda: handle.read(1 << 20), b""):
                        digest.update(chunk)
                        size += len(chunk)
            except OSError as error:
                raise CannotRun(f"{name}: cannot read a file: {error}")
            if size:
                relative = os.path.relpath(path, root).replace(os.sep, "/")
                hashes.setdefault(digest.hexdigest(), []).append(relative)
            else:
                empty += 1
    if not hashes:
        raise CannotRun(f"{name}: no non-empty files in {root}")
    return hashes, empty


def run_files(args):
    report = Report()
    paths = [("train", args.train), ("valid", args.valid), ("test", args.test)]
    splits = [(name, *hash_tree(name, path)) for name, path in paths if path]
    for name, hashes, empty in splits:
        extra = sum(len(v) - 1 for v in hashes.values())
        if extra:
            report.add("info", "repeated-files",
                       f"{name} contains extra copies of some files.", extra)
        if empty:
            report.add("info", "empty-files", f"{name} has empty files (not compared).",
                       empty)
    for i, (left, left_hashes, _) in enumerate(splits):
        for right, right_hashes, _ in splits[i + 1:]:
            shared = [(left_hashes[h], right_hashes[h])
                      for h in right_hashes if h in left_hashes]
            if not shared:
                continue
            count = sum(len(b) for _, b in shared)
            report.add("problem", "same-file", f"{right} files are byte-for-byte equal to "
                       f"files in {left}.", count)
            report.findings[-1]["examples"] = [
                f"{right}/{b[0]} = {left}/{a[0]}" for a, b in shared[:3]]
    report.skip("near-duplicates: re-encoded, resized, cropped or trimmed copies")
    report.skip("the same person, place or recording session in different files")
    report.skip("labels, file names and folder names that give away the answer")
    return report


# ---------------------------------------------------------------- output

def clean(text):
    return "".join(c if c.isprintable() else "?" for c in text)


def as_text(report):
    lines = []
    order = {"problem": 0, "warning": 1, "info": 2}
    totals = Counter(f["level"] for f in report.findings)
    lines.append(f"{totals['problem']} problem(s), {totals['warning']} warning(s), "
                 f"{totals['info']} note(s)")
    for f in sorted(report.findings, key=lambda f: order[f["level"]]):
        line = f"[{f['level'].upper()}] {f['check']}: {f['message']}"
        if f["count"] is not None:
            line += f" (count: {f['count']}"
            if f["rows"]:
                line += f"; rows: {', '.join(map(str, f['rows']))}"
            line += ")"
        lines.append(clean(line))
        lines.extend(clean(f"    {e}") for e in f.get("examples", []))
    if any(f["rows"] for f in report.findings):
        lines.append(ROW_NOTE)
    lines.append("")
    lines.append("Not checked:")
    lines.extend(clean(f"- {item}") for item in report.not_checked)
    lines.append("- the code. Read it for:")
    lines.extend(f"    * {pattern}" for pattern in CODE_PATTERNS)
    lines.append("No finding does not prove there is no leak.")
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(prog="leakcheck.py", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    table = commands.add_parser("csv", help="check CSV files")
    files = commands.add_parser("files", help="find identical files across folders")
    for command in (table, files):
        command.add_argument("--train", required=True)
        command.add_argument("--test", required=True)
        command.add_argument("--valid")
        command.add_argument("--json", action="store_true")
    table.add_argument("--target", required=True)
    table.add_argument("--id")
    table.add_argument("--group", nargs="+", action="extend")
    table.add_argument("--time")
    return parser


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    args = build_parser().parse_args(argv)
    try:
        report = run_csv(args) if args.command == "csv" else run_files(args)
    except CannotRun as error:
        print(f"Could not run: {error}", file=sys.stderr)
        return 2
    except Exception as error:  # exit code 1 must only ever mean "problems found"
        print(f"Could not run: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({
            "exit_code": report.exit_code(), "findings": report.findings,
            "not_checked": report.not_checked, "code_patterns": CODE_PATTERNS}, indent=2))
    else:
        print(as_text(report))
    return report.exit_code()


if __name__ == "__main__":
    sys.exit(main())
