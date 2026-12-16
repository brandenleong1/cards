"""Small, exact summary of a player.py --eval log: the last leaderboard with 95% CIs, and every model pair's mean score
difference per set (95% CI) over the sets where both played. Output is a few KB, so it can be pasted where the full
log (several MB) can't.

Usage: python experiments/eval_tools/head_to_head.py games/gong_zhu/models/eval/<dir>/log-eval.txt
"""

import collections
import itertools
import math
import re
import sys

text = open(sys.argv[1]).read()

boards = [b for b in re.findall(r'LEADERBOARD \(\d+ sets\)\n(?: .*\n)+', text) if re.search(r'\[\d+, \d+\]', b)]
print(boards[-1] if boards else 'No leaderboard with 95% CIs yet')

sets = []
for block in text.split(' --- Eval Set')[1:]:
    pairs = re.findall(r'\[(gong_zhu_player_[^\]]+)\.pt\]:\s*\n\s*Aggregate Score = (-?[0-9.]+)', block)
    if len(pairs) == 4:
        sets.append({name[len('gong_zhu_player_'):]: float(score) for name, score in pairs})

diffs = collections.defaultdict(list)
for s in sets:
    for a, b in itertools.combinations(sorted(s), 2):
        diffs[(a, b)].append(s[a] - s[b])

print(f'{len(sets)} complete sets | head-to-head: mean (row - column) score difference per set, 95% CI')
for (a, b), d in sorted(diffs.items()):
    n = len(d)
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1)) if n > 1 else float('nan')
    print(f'  {a:>16s} - {b:<16s} {mean:+7.1f} +- {1.96 * sd / math.sqrt(n):5.1f}   (n={n})')
