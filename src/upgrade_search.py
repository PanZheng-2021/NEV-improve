"""Conservative, semantic no-downgrade domains and prefix-preserving DFS.

Unordered substitutions remain review-required alternatives, not proven upgrades.
No model training, data rewriting, or arbitrary extra edits occur here.
"""
import csv
import re
from check_constraints import DATA, VALUES, level
from recommend_car import meets
from no_downgrade import evaluate_change,parse

with (DATA/'feature_dictionary.csv').open(encoding='utf-8-sig', newline='') as f:
    FIELD_TYPES = {r['model_column']: r['rule_type'] for r in csv.DictReader(f)}


def components(text):
    result = {}
    for status, body in re.findall(r'([SO])\[([^\]]*)\]', text):
        for token in body.split(','):
            token = token.strip()
            result[token] = max(result.get(token, 0), 2 if status == 'S' else 1)
    return result


def upgrade_allowed(field, old_code, new_code, source_unknown=False):
    if old_code == new_code:
        return True
    old,new=VALUES.get((field,old_code)),VALUES.get((field,new_code))
    if source_unknown or parse(old)[0] is None:return False
    return evaluate_change(field,old,new)['allowed']


def reachable_leaves(tree, domains, map_one, stats, path=()):
    """DFS carries feasible domains for the prefix; only an impossible child is cut.

    The sibling receives the unchanged parent domains, including constraints from
    earlier nodes. Repeated-feature tests intersect domains rather than overwrite.
    """
    if tree['leaf']:
        stats['reachable_leaves'] += 1
        yield tree, path
        return
    field, value = tree['feat'], tree['value']
    for child, op in [('right', '=='), ('left', '!=')]:
        choices = tuple(v for v in domains[field] if meets(map_one(field, v), [(op, value)]))
        if not choices:
            stats['pruned_branches'] += 1
            continue
        branch = dict(domains)
        branch[field] = choices
        yield from reachable_leaves(tree[child], branch, map_one, stats,
                                   path + ((field, op, value),))


def relative_gain(before, after):
    # Relative increase has no finite definition at a zero baseline.
    return (after - before) / before if before > 0 else None
