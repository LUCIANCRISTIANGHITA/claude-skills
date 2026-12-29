# Claude Code skills: leakcheck and openverse-audio

Two skills, packaged as Claude Code plugins. The scripts need Python 3.10 or newer and
nothing outside the standard library.

## Install

In Claude Code:

    /plugin marketplace add LUCIANCRISTIANGHITA/claude-skills
    /plugin install leakcheck@lucian-skills
    /plugin install openverse-audio@lucian-skills

## leakcheck

Checks train, validation and test data for leakage before you trust a score: identical
rows, shared ids or groups, time order, columns that give away the target, row order,
column mismatches and, for folders, byte-identical files.

Part of the output on generated demo data (400 rows of made-up customers):

```text
3 problem(s), 1 warning(s), 0 note(s)
[PROBLEM] duplicate-rows: test rows have exactly the same features as rows in train; labels agree for 2 and conflict for 0. Row numbers are from test. (count: 2; rows: 81, 82)
[PROBLEM] shared-group: 54 values of group 'customer' are in both train and test. Row numbers are from test. (count: 70; rows: 1, 2, 3)
[PROBLEM] time: train has rows later than the earliest test time (2 more are exactly equal to it). (count: 312; rows: 5, 6, 7)
[WARNING] target-mapping: Column 'refund_code' maps one-to-one to the target in train. It may be the target under another name. (count: 320)
```

The full output also lists what was not checked and which code patterns to look for.

## openverse-audio

Searches [Openverse](https://openverse.org) for openly licensed audio, downloads a file
with its licence record, and writes the credits text for a folder.

`search "door slam" --limit 2`:

```text
240 results, showing 2

Door slam 1.wav
  id: bae79a22-4aa1-402f-848d-55f54f225691
  CC BY 4.0 | by bennstir | freesound | 1.3 s
  https://freesound.org/people/bennstir/sounds/80928

Door slam 2.wav
  id: a8682111-e459-4fa3-9802-4e97e534487f
  CC BY 4.0 | by bennstir | freesound | 1.4 s
  https://freesound.org/people/bennstir/sounds/80929

Nobody has listened to these files. Check the licence on the source page. This is not legal advice.
```

`credits` after downloading the first result:

```text
Credits (required, paste these):
- Door_slam_1_wav-bae79a22.mp3: "Door slam 1.wav" by bennstir is licensed under CC BY 4.0. To view a copy of this license, visit https://creativecommons.org/licenses/by/4.0/. Source: https://freesound.org/people/bennstir/sounds/80928

This is not legal advice.
```

## Running without Claude

From a copy of this repository:

    python plugins/leakcheck/skills/leakcheck/scripts/leakcheck.py csv --train train.csv --test test.csv --target y --id id --group user --time date
    python plugins/leakcheck/skills/leakcheck/scripts/leakcheck.py files --train data/train --test data/test
    python plugins/openverse-audio/skills/openverse-audio/scripts/openverse.py search "door slam" --commercial
    python plugins/openverse-audio/skills/openverse-audio/scripts/openverse.py get ID --out sounds
    python plugins/openverse-audio/skills/openverse-audio/scripts/openverse.py credits sounds

`--help` on any command lists its options. leakcheck exits with 0 (no problems),
1 (problems) or 2 (could not run).

## Limits

leakcheck:

- It reads data, not code. It cannot see preprocessing fitted on all data, encoding
  outside folds, or a test set used for choices.
- It finds exact matches only, not near-duplicate rows, images or recordings.
- It tests one column at a time against the target.
- The thresholds are rules of thumb. A warning is something to check, and no finding
  does not prove there is no leak.
- CSV files are read into memory.

openverse-audio:

- The service limits anonymous use, searches in particular. One search returns at most
  20 results.
- The download is the file the API points to. For Freesound that is a compressed
  preview, not the original upload.
- Licence data comes from the source sites and can be wrong. Check the source page.
- Nobody has listened to the files.
- Proxy settings from the environment are used; the address check on the open
  connection is then left to the proxy.
- This is not legal advice.

## Tests

    python -m unittest discover -s tests

The tests use no network.

## License

[Apache 2.0](LICENSE)
