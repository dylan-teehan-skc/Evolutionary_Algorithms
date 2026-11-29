# Real-coded GA on [0,1]^n with one seeded random.Random per run (copied from earlier_work/ladder_climber, plus batch scoring and seeds).


def initialise(rng, size, n):
    return [[rng.random() for _ in range(n)] for _ in range(size)]


def tournament(rng, population, scores, size, replace=True):
    picks = rng.choices(range(len(population)), k=size) if replace else rng.sample(range(len(population)), size)
    return population[max(picks, key=lambda i: scores[i])]


def blend(rng, a, b):
    # arithmetic crossover: one weight per gene, children mirror each other
    c, d = [], []
    for x, y in zip(a, b):
        w = rng.random()
        c.append(w * x + (1 - w) * y)
        d.append((1 - w) * x + w * y)
    return c, d


def mutate(rng, genome, prob, sigma):
    return [min(1.0, max(0.0, x + rng.gauss(0, sigma))) if rng.random() < prob else x for x in genome]


def _breed(rng, population, scores, s, room, pick=None):
    # one generation: the elites carry over with their scores, then tournament + blend + mutation children
    # (at most `room`, the budget left). pick(rng) -> parent replaces the tournament (evolve_qd)
    pick = pick or (lambda r: tournament(r, population, scores, s["tournament_size"]))
    ranked = sorted(range(len(population)), key=lambda i: scores[i], reverse=True)
    elites = [population[i] for i in ranked[:s["elites"]]]
    children = []
    want = min(s["population_size"] - len(elites), room)
    while len(children) < want:
        a, b = pick(rng), pick(rng)
        for c in blend(rng, a, b):
            children.append(mutate(rng, c, s["mutation_prob"], s["mutation_sigma"]))
    return elites, [scores[i] for i in ranked[:s["elites"]]], children[:want]


def diversity(population):
    # mean Euclidean distance between every pair of genomes: how spread out the search still is
    pairs = [(a, b) for i, a in enumerate(population) for b in population[i + 1:]]
    return sum(sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5 for a, b in pairs) / max(1, len(pairs))


def _record(history, population, scores, used, **extra):
    best = max(range(len(population)), key=lambda i: scores[i])
    history.append({"gen": len(history), "best_score": scores[best], "best_genome": list(population[best]),
                    "evaluations": used, "diversity": diversity(population), **extra})


def _result(history, used):
    last = history[-1]
    return {"best_genome": last["best_genome"], "best_score": last["best_score"], "history": history,
            "evaluations": used}


def evolve(evaluate, n, s, seed, mapper=map, seeds=(), on_generation=None, stop=None):
    # every evaluate call is a budget unit; elites keep their scores and are never re-evaluated.
    # mapper(evaluate, genomes) scores a batch (a process pool's map runs it in parallel);
    # seeds replace the first random genomes of generation 0 (e.g. a previous version's champion)
    import random
    rng = random.Random(seed)
    budget = s["max_evaluations"]
    population = initialise(rng, min(s["population_size"], budget), n)
    for i, g in enumerate(list(seeds)[:len(population)]):
        population[i] = list(g)
    cache = {}

    def score_all(gs):
        # a genome scored before reuses its score and costs no budget
        todo = list(dict.fromkeys(tuple(g) for g in gs if tuple(g) not in cache))
        for key, value in zip(todo, mapper(evaluate, [list(k) for k in todo])):
            cache[key] = value
        return [cache[tuple(g)] for g in gs]

    scores = score_all(population)
    used, history = len(cache), []
    _record(history, population, scores, used)
    if on_generation:
        on_generation(history[-1])
    patience, stale = s.get("patience"), 0  # early stop: this many generations in a row without a new best
    # stop(): asked once per generation; True ends the run there (elites keep the best so far)
    while used < budget and not (patience and stale >= patience) and not (stop and stop()):
        next_pop, next_scores, children = _breed(rng, population, scores, s, budget - used)
        next_pop += children
        next_scores += score_all(children)
        used = len(cache)
        population, scores = next_pop, next_scores
        _record(history, population, scores, used)
        stale = 0 if history[-1]["best_score"] > history[-2]["best_score"] else stale + 1
        if on_generation:
            on_generation(history[-1])
    return _result(history, used)


def migrate(populations, scores):
    # ring migration: each island's best (with its score) replaces the worst genome on the next island
    pops, scs = [list(p) for p in populations], [list(x) for x in scores]
    best = [max(range(len(x)), key=x.__getitem__) for x in scores]
    for i in range(len(pops)):
        j = (i + 1) % len(pops)
        worst = min(range(len(scores[j])), key=scores[j].__getitem__)
        pops[j][worst], scs[j][worst] = populations[i][best[i]], scores[i][best[i]]
    return pops, scs


def evolve_islands(evaluate, n, s, seed, islands=4, migrate_every=20, mapper=map, seeds=(), on_generation=None,
                   stop=None):
    # island model (Whitley et al.): `islands` populations of s["population_size"], each with its own seeded RNG,
    # evolve apart and swap their best every `migrate_every` generations. All islands' children are scored in one
    # mapper batch so every worker stays busy. Every island starts with the seeds. The run ends after the generation
    # in which the budget is reached (may overshoot by under one generation). History = best across islands.
    import random
    rngs = [random.Random(seed * 1000 + i) for i in range(islands)]
    pops = [initialise(rng, s["population_size"], n) for rng in rngs]
    for pop in pops:
        for i, g in enumerate(list(seeds)[:len(pop)]):
            pop[i] = list(g)
    cache = {}

    def score_all(gs):
        todo = list(dict.fromkeys(tuple(g) for g in gs if tuple(g) not in cache))
        for key, value in zip(todo, mapper(evaluate, [list(k) for k in todo])):
            cache[key] = value
        return [cache[tuple(g)] for g in gs]

    def batch(groups):
        flat = score_all([g for group in groups for g in group])
        out, i = [], 0
        for group in groups:
            out.append(flat[i:i + len(group)])
            i += len(group)
        return out

    def record():
        _record(history, [g for p in pops for g in p], [x for sc in scores for x in sc], len(cache),
                island_best=[max(sc) for sc in scores])
        if on_generation:
            on_generation(history[-1])

    scores, history = batch(pops), []
    record()
    while len(cache) < s["max_evaluations"] and not (stop and stop()):
        bred = [_breed(rng, pop, sc, s, s["population_size"]) for rng, pop, sc in zip(rngs, pops, scores)]
        child_scores = batch([children for _, _, children in bred])
        pops = [elites + children for elites, _, children in bred]
        scores = [elite_scores + cs for (_, elite_scores, _), cs in zip(bred, child_scores)]
        if len(history) % migrate_every == 0:
            pops, scores = migrate(pops, scores)
        record()
    return _result(history, len(cache))


def evolve_qd(evaluate, n, s, seed, mapper=map, seeds=(), on_generation=None, stop=None, share=0.5):
    # evolve plus a MAP-Elites archive (src/ga/map_elites.py): evaluate returns (score, cell); every genome scored goes into
    # the archive, and each parent comes from a uniformly chosen archive cell with probability `share`, else from the
    # usual tournament. Keeps stepping-stone climbers breeding after the population has moved past them.
    import random
    from src.ga.map_elites import insert
    rng = random.Random(seed)
    budget = s["max_evaluations"]
    population = initialise(rng, min(s["population_size"], budget), n)
    for i, g in enumerate(list(seeds)[:len(population)]):
        population[i] = list(g)
    cache, archive = {}, {}

    def score_all(gs):
        todo = list(dict.fromkeys(tuple(g) for g in gs if tuple(g) not in cache))
        for key, (value, where) in zip(todo, mapper(evaluate, [list(k) for k in todo])):
            cache[key] = value
            insert(archive, key, value, where)
        return [cache[tuple(g)] for g in gs]

    def pick(r):
        if r.random() < share:
            return archive[r.choice(sorted(archive))][1]
        return tournament(r, population, scores, s["tournament_size"])

    def record():
        best = max(archive.values(), key=lambda v: v[0])
        _record(history, population + [best[1]], scores + [best[0]], len(cache), cells=len(archive))
        if on_generation:
            on_generation(history[-1])

    scores, history = score_all(population), []
    record()
    while len(cache) < budget and not (stop and stop()):
        elites, elite_scores, children = _breed(rng, population, scores, s, budget - len(cache), pick)
        population, scores = elites + children, elite_scores + score_all(children)
        record()
    return _result(history, len(cache))


def random_search(evaluate, n, s, seed):
    # same budget and result shape; "generations" are batches of population_size samples
    import random
    rng = random.Random(seed)
    best_g, best_s, used, history = None, None, 0, []
    while used < s["max_evaluations"]:
        batch = initialise(rng, min(s["population_size"] - (s["elites"] if history else 0), s["max_evaluations"] - used), n)
        for g in batch:
            v = evaluate(g)
            if best_s is None or v > best_s:
                best_g, best_s = g, v
        used += len(batch)
        _record(history, [best_g], [best_s], used)
    return _result(history, used)


def hill_climb(evaluate, n, s, seed):
    # (1+1) baseline: mutate every gene of the current best, keep the child if not worse; same budget and result shape
    import random
    rng = random.Random(seed)
    best_g = initialise(rng, 1, n)[0]
    best_s, used, history = evaluate(best_g), 1, []
    _record(history, [best_g], [best_s], used)
    while used < s["max_evaluations"]:
        child = mutate(rng, best_g, 1.0, s["mutation_sigma"])
        v = evaluate(child)
        used += 1
        if v >= best_s:
            best_g, best_s = child, v
        if used % s["population_size"] == 0 or used == s["max_evaluations"]:
            _record(history, [best_g], [best_s], used)
    return _result(history, used)
