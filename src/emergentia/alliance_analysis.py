"""Pure Phase 7E graph diagnostics; no groups are assigned to the agents."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
from random import Random

CONTACT_THRESHOLD = .20
MIN_JOINT_FRACTION = .50
NULL_METRICS = (
    'repeat_gifts', 'reciprocal_gift_pairs', 'return_gifts',
    'persistent_support_ties', 'support_groups', 'live_support_groups',
)


def pair(i, j):
    return min(i, j), max(i, j)


@dataclass(frozen=True)
class GiftChoice:
    tick: int
    donor: int
    recipient: int
    good: str
    recipient_in_need: bool
    alternatives: tuple[int, ...]

    def __post_init__(self):
        if (self.tick < 1 or self.donor == self.recipient
                or self.recipient not in self.alternatives
                or self.donor in self.alternatives
                or len(set(self.alternatives)) != len(self.alternatives)):
            raise ValueError('Invalid observed gift-choice set')


def components(edges):
    """Undirected, non-isolate connected components, deterministic order."""
    adjacency = defaultdict(set)
    for i, j in edges:
        if i == j:
            raise ValueError('Self edges not permitted')
        adjacency[i].add(j)
        adjacency[j].add(i)
    unseen = set(adjacency)
    groups = []
    while unseen:
        start = min(unseen)
        seen, stack = {start}, [start]
        while stack:
            i = stack.pop()
            for j in adjacency[i] - seen:
                seen.add(j)
                stack.append(j)
        unseen -= seen
        groups.append(tuple(sorted(seen)))
    return sorted(groups, key=lambda group: (-len(group), group))


def group_fields(groups, prefix):
    return {
        f'{prefix}_components': len(groups),
        f'{prefix}_groups': sum(len(g) >= 3 for g in groups),
        f'{prefix}_group_agents': sum(len(g) for g in groups if len(g) >= 3),
        f'{prefix}_largest_component': max(map(len, groups), default=0),
    }


def support_network(gifts, hostility, horizon, window, living):
    """Reciprocity is descriptive; persistent peaceful support is stricter.

    For a persistent tie require gifts in both directions within completed
    windows, exchanges in >=2 distinct complete windows, and zero attempted
    hostility in either direction during those completed windows.
    """
    if horizon < 1 or window < 1:
        raise ValueError('Positive horizon and window required')
    cutoff = horizon // window * window
    counts, complete = Counter(), Counter()
    gift_windows = defaultdict(set)
    returns = repeats = 0
    # Group by tick before updating directed counts: simultaneous gifts cannot
    # count as repayments or returns to a prior giver.
    ordered = sorted((g for g in gifts if g.tick <= horizon),
                     key=lambda x: (x.tick, x.donor, x.recipient))
    from itertools import groupby
    for tick, items in groupby(ordered, key=lambda g: g.tick):
        batch = list(items)
        repeats += sum(counts[g.donor, g.recipient] > 0 for g in batch)
        returns += sum(counts[g.recipient, g.donor] > 0 for g in batch)
        for g in batch:
            counts[g.donor, g.recipient] += 1
            if tick <= cutoff:
                complete[g.donor, g.recipient] += 1
                gift_windows[pair(g.donor, g.recipient)].add((tick-1)//window)
    forbidden = {pair(e['actor'], e['target']) for e in hostility if e['tick'] <= cutoff}
    reciprocal = {pair(i, j) for i, j in counts if counts[j, i] > 0}
    persistent = {pair(i, j) for i, j in complete
                  if complete[j, i] > 0 and len(gift_windows[pair(i, j)]) >= 2
                  and pair(i, j) not in forbidden}
    live = {p for p in persistent if p[0] in living and p[1] in living}
    groups, live_groups = components(persistent), components(live)
    stats = dict(
        repeat_gifts=repeats, return_gifts=returns,
        repeated_gift_edges=sum(n >= 2 for n in counts.values()),
        reciprocal_gift_pairs=len(reciprocal),
        persistent_support_ties=len(persistent),
        live_support_ties=len(live),
        **group_fields(groups, 'support'), **group_fields(live_groups, 'live_support'),
    )
    return stats, counts, gift_windows, persistent, groups, live_groups


def spatial_network(contact_windows, lifetimes, horizon, window, living):
    """Proximity is an association, not evidence of intentional cooperation."""
    if horizon < 1 or window < 1:
        raise ValueError('Positive horizon and window required')
    n = horizon//window
    pairs = list(combinations(sorted(lifetimes), 2))
    window_edges, active = [], defaultdict(set)
    windows = []
    for k in range(n):
        edges = set()
        eligible = 0
        start = k*window
        for i, j in pairs:
            # Agents exist from tick zero; lived ticks include their death tick.
            joint = max(0, min(window, min(lifetimes[i], lifetimes[j])-start))
            contact = contact_windows.get((k, i, j), 0)
            if not 0 <= contact <= joint:
                raise RuntimeError('Contact exceeds jointly lived ticks')
            if joint >= MIN_JOINT_FRACTION*window:
                eligible += 1
                if contact >= CONTACT_THRESHOLD*joint:
                    edges.add((i, j))
                    active[i, j].add(k)
        groups = components(edges)
        window_edges.append(edges)
        windows.append(dict(window=k, start_tick=start+1, end_tick=start+window,
                            eligible_pairs=eligible, association_pairs=len(edges),
                            **group_fields(groups, 'association')))
    persistent = {p for p, ks in active.items() if any(k+1 in ks for k in ks)}
    live = {p for p in persistent if p[0] in living and p[1] in living}
    groups, live_groups = components(persistent), components(live)
    jaccards = [len(a & b)/len(a | b) for a, b in zip(window_edges, window_edges[1:])
                if a | b]
    stats = dict(association_pairs=sum(bool(ks) for ks in active.values()),
                 persistent_association_pairs=len(persistent),
                 live_association_pairs=len(live),
                 association_jaccard_sum=sum(jaccards),
                 association_jaccard_comparisons=len(jaccards),
                 **group_fields(groups, 'association'),
                 **group_fields(live_groups, 'live_association'))
    return stats, active, persistent, groups, live_groups, windows


def conditional_null(gifts, hostility, horizon, window, living, draws, seed):
    """Hold each actual donor, tick, good and candidate set fixed.

    Reassign recipients uniformly among the *realized* feasible options that
    have the observed need flag. This is a fixed-trajectory descriptive null,
    not a rerun of the environment or a causal treatment.
    """
    if draws < 1:
        raise ValueError('At least one null draw required')
    rng = Random(seed)
    gifts = [g for g in gifts if g.tick <= horizon]
    for _ in range(draws):
        shuffled = [replace(g, recipient=rng.choice(g.alternatives)) for g in gifts]
        metrics = support_network(shuffled, hostility, horizon, window, living)[0]
        yield {k: metrics[k] for k in NULL_METRICS}


def empirical_comparison(observed, draws):
    if not draws:
        raise ValueError('At least one null draw required')
    expected = sum(draws)/len(draws)
    # This upper-tail fraction is descriptive: choices alter future feasibility
    # in the actual simulator, while the null deliberately holds it fixed.
    return expected, (1+sum(x >= observed for x in draws))/(len(draws)+1)
