# leakcheck

Checks train, validation and test data for leakage before you trust a model's score:
identical rows, shared ids or groups, time order, columns that give away the target and
identical files across folders. Needs Python 3.10 or newer, standard library only, and
makes no network requests.

Ask Claude to check your split for leakage, or run
`skills/leakcheck/scripts/leakcheck.py --help`. No finding does not prove there is no
leak.
