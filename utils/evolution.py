import numpy as np


ALGORITHMS = ("ga", "aco", "pso", "ae")


def fusion_weights(progress, scores):
    if len(scores) == 1:
        return {next(iter(scores)): 1.0}
    if progress < .3:
        base = [.35, .25, .22, .18]
    elif progress < .7:
        base = [.20, .28, .32, .20]
    else:
        base = [.16, .20, .24, .40]
    feedback = np.array([scores[name] for name in ALGORITHMS])
    weights = np.array(base) + .05 * (feedback - feedback.mean())
    return dict(zip(ALGORITHMS, (weights / weights.sum()).tolist()))


def decode(point, batches, optimizer, lambda_cls, beta, tune_loss):
    lr, batch, momentum, *extra = point
    if optimizer == "both":
        optimizer = "adam" if extra.pop(0) < .5 else "sgd"
    if tune_loss:
        lambda_cls, beta = [.5 + 1.5 * float(x) for x in extra]
    return dict(lr=10 ** (-5 + 3 * float(lr)),
                batch=batches[min(int(batch * len(batches)), len(batches) - 1)],
                momentum=.8 + .19 * float(momentum), optimizer=optimizer,
                lambda_cls=lambda_cls, beta=beta)


class Population:
    def __init__(self, name, count, dimensions, seed):
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.points = self.rng.random((count, dimensions))
        self.best = None
        self.score = -np.inf
        self.scores = np.full(count, -np.inf)
        self.personal = self.points.copy()
        self.velocity = np.zeros_like(self.points)
        self.trails = np.ones((dimensions, 10))
        self.heuristic = np.ones_like(self.trails)
        self.strength = .2
        self.elites = []

    def advance(self, scores):
        scores = np.asarray(scores, dtype=float)
        if scores.shape != self.scores.shape or not np.isfinite(scores).all():
            raise ValueError("Expected one finite fitness value per candidate")
        winner = scores.argmax()
        if scores[winner] > self.score:
            self.score = float(scores[winner])
            self.best = self.points[winner].copy()
        update = {"ga": self.genetic, "aco": self.ants, "pso": self.swarm, "ae": self.alpha}
        self.points = np.clip(update[self.name](scores), 0., 1.)

    def genetic(self, scores):
        n, d = self.points.shape

        def tournament():
            indices = self.rng.choice(n, min(3, n), replace=False)
            return self.points[indices[scores[indices].argmax()]]

        children = []
        for _ in range(n):
            child = tournament().copy()
            if self.rng.random() < .7:
                child = np.where(self.rng.random(d) < .5, child, tournament())
            children.append(np.where(self.rng.random(d) < .1, self.rng.random(d), child))
        return children

    def ants(self, scores):
        n, d = self.points.shape
        bins = np.minimum((self.points * 10).astype(int), 9)
        self.trails *= .5
        result = np.empty_like(self.points)
        for j in range(d):
            visits = np.bincount(bins[:, j], minlength=10)
            reward = np.bincount(bins[:, j], weights=scores, minlength=10)
            self.trails[j] += reward
            seen = visits > 0
            self.heuristic[j, seen] = 1 + reward[seen] / visits[seen]
            weights = self.trails[j] ** 1.0 * self.heuristic[j] ** 2.0
            path = self.rng.choice(10, n, p=weights / weights.sum())
            result[:, j] = (path + self.rng.random(n)) / 10
        return result

    def swarm(self, scores):
        better = scores > self.scores
        self.personal[better] = self.points[better]
        self.scores[better] = scores[better]
        r1, r2 = self.rng.random((2, *self.points.shape))
        self.velocity = (.5 * self.velocity + 1.5 * r1 * (self.personal - self.points)
                         + 2.0 * r2 * (self.best - self.points))
        return self.points + self.velocity

    def alpha(self, scores):
        n = len(scores)
        self.elites = [(s * (1 - .2), point) for s, point in self.elites]
        self.elites.extend(zip(scores, self.points.copy()))
        self.elites.sort(key=lambda pair: pair[0], reverse=True)
        self.elites = self.elites[:max(1, n // 4)]
        parents = np.stack([p for _, p in self.elites])
        centers = parents[self.rng.integers(len(parents), size=n)]
        children = centers + self.rng.normal(0, self.strength, self.points.shape)
        self.strength *= .9
        return children
