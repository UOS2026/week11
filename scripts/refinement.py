"""Label-free refinements for the frozen CLIP scores."""
from threadpoolctl import threadpool_limits
import re
import unicodedata

REFINEMENT_CACHE = {}


def unit_rows(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def pool_information(scores, X, subset_key):
    if subset_key not in REFINEMENT_CACHE:
        group, seed = subset_key.rsplit("_", 1)
        idx = SPLITS[int(seed)][group]
        names = np.asarray(DATA["artist"])[idx].astype(str)
        names = np.char.lower(np.char.strip(names))
        missing = np.isin(names, ["", "unknown", "anonymous", "nan", "none"])
        if missing.any():
            names = names.astype(object)
            names[missing] = [f"#unattributed-{i}" for i in np.flatnonzero(missing)]
        _, artist = np.unique(names, return_inverse=True)
        means = np.bincount(artist)
        with threadpool_limits(limits=1):
            phrases = X @ DATA["concept_embeddings"].T
        REFINEMENT_CACHE[subset_key] = {
            "artist": artist, "artist_size": means[artist, None],
            "phrases": phrases, "graphs": {}, "style_evidence": {},
            "artist_names": names, "indices": idx,
        }
        if len(REFINEMENT_CACHE) > 6:
            REFINEMENT_CACHE.pop(next(iter(REFINEMENT_CACHE)))
    return REFINEMENT_CACHE[subset_key]


def artist_mean(values, artist, weights=None):
    weights = np.ones(len(artist), dtype=np.float32) if weights is None else weights
    count = np.bincount(artist, weights=weights)
    pooled = np.zeros((len(count), values.shape[1]), dtype=np.float64)
    np.add.at(pooled, artist, values * weights[:, None])
    return (pooled / np.maximum(count[:, None], 1e-8))[artist]


def class_evidence(scores, pool, config):
    mode = config.get("concept_mode", "mean")
    center = config.get("phrase_center", 1.)
    key = (mode, center)
    if key not in pool["style_evidence"]:
        raw = pool["phrases"]
        phrases = raw - center * raw.mean(0)
        columns = []
        for style in range(scores.shape[1]):
            owned = phrases[:, DATA["concept_owner"] == style]
            if mode == "mean":
                column = owned.mean(1)
            elif mode == "top":
                column = np.sort(owned, axis=1)[:, -3:].mean(1)
            elif mode == "standard":
                column = (owned / np.maximum(raw[:, DATA["concept_owner"] == style].std(0), .01)).mean(1)
            else:
                raise ValueError(f"Unknown concept aggregation: {mode}")
            columns.append(column)
        evidence = np.column_stack(columns)
        evidence -= evidence.mean(1, keepdims=True)
        score_scale = (scores - scores.mean(1, keepdims=True)).std()
        evidence *= score_scale / max(evidence.std(), 1e-8)
        pool["style_evidence"][key] = evidence
    return pool["style_evidence"][key]


def graph_transition(X, pool, view, neighbors):
    key = (view, neighbors)
    if key not in pool["graphs"]:
        centered = X - X.mean(0)
        with threadpool_limits(limits=1):
            if view in ("white", "joint_white"):
                eigenvalues, basis = np.linalg.eigh(centered.T @ centered / len(X))
                centered = (centered @ basis) * np.maximum(eigenvalues, 2e-4) ** -.27
            if view in ("joint", "joint_white"):
                cue = pool["phrases"] - pool["phrases"].mean(0)
                centered = np.column_stack((unit_rows(centered), .65 * unit_rows(cue)))
            W = knn_graph(unit_rows(centered), neighbors)
        W.data = np.maximum(W.data, 1e-6) ** 3
        W = W + W.T
        pool["graphs"][key] = row_normalize(W)
    return pool["graphs"][key]


def balance_evidence(logits, strength):
    """Iteratively calibrate marginal probability with a soft uniform target."""
    adjusted = logits.copy()
    for _ in range(6):
        mass = softmax(adjusted).mean(0)
        adjusted += strength * (-np.log(np.maximum(mass, 1e-6)) - np.log(logits.shape[1]))
    return adjusted


def smooth_artist(logits, pool, amount, mode):
    artist = pool["artist"]
    if mode == "logits":
        group = artist_mean(logits, artist)
    elif mode == "probability":
        group = np.log(np.maximum(artist_mean(softmax(logits), artist), 1e-8))
    elif mode == "reliable":
        probs = softmax(logits)
        reliability = (1 - entropy(probs) / np.log(logits.shape[1])).clip(.08, 1.)
        group = artist_mean(logits, artist, reliability)
    elif mode == "adaptive":
        probs = softmax(logits)
        p_group = artist_mean(probs, artist)
        agreement = (1 - entropy(p_group) / np.log(logits.shape[1]))[:, None]
        amount = amount * np.clip(.6 + agreement, .65, 1.4)
        group = artist_mean(logits, artist)
    elif mode == "votes":
        prob = softmax(logits / .6)
        votes = artist_mean(prob, artist)
        group = np.log(np.maximum(votes, 1e-8))
    elif mode == "top_evidence":
        group = artist_mean(logits, artist)
        confidence = softmax(logits).max(1)
        leaders = artist_mean(logits, artist, confidence ** 3)
        group = .35 * group + .65 * leaders
    else:
        raise ValueError(f"Unknown artist pooling mode: {mode}")
    blend = np.clip(amount * (1 - 1 / pool["artist_size"]), 0, 1)
    return (1 - blend) * logits + blend * group


def prototype_evidence(logits, X, pool, config):
    """Build artist-diverse class prototypes from confident pseudo-labels."""
    prob = softmax(logits)
    vectors = unit_rows(X - X.mean(0))
    k = int(config.get("proto_count", 30))
    artists = pool["artist"]
    centroid = []
    for p in prob.T:
        order = np.argsort(-p, kind="stable")
        _, first = np.unique(artists[order], return_index=True)
        idx = order[np.sort(first)[:k]]
        centroid.append(np.average(vectors[idx], axis=0, weights=p[idx]))
    with threadpool_limits(limits=1):
        similarity = vectors @ unit_rows(np.asarray(centroid)).T
    similarity -= similarity.mean(0)
    similarity -= similarity.mean(1, keepdims=True)
    return similarity * (logits - logits.mean(1, keepdims=True)).std() / max(similarity.std(), 1e-8)


def same_artist_transition(X, pool, count):
    key = ("artist-local", count)
    if key not in pool["graphs"]:
        ids = np.argsort(pool["artist"], kind="stable")
        boundaries = np.flatnonzero(np.diff(pool["artist"][ids])) + 1
        rows, cols, values = [], [], []
        for group in np.split(ids, boundaries):
            sim = X[group] @ X[group].T
            k = min(count, len(group))
            top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
            similarity = np.take_along_axis(sim, top, axis=1)
            rows.append(np.repeat(group, k))
            cols.append(group[top.ravel()])
            values.append(np.exp(9. * (similarity - similarity.max(1, keepdims=True))).ravel())
        operator = csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(len(X), len(X)))
        pool["graphs"][key] = row_normalize(operator)
    return pool["graphs"][key]


def pseudo_discriminant(logits, X, pool, config):
    """Estimate a shared-covariance classifier from model-generated labels."""
    from scipy.linalg import cho_factor, cho_solve

    strength = float(config.get("ridge_regularizer", .4))
    if "covariance" not in pool:
        vectors = X - X.mean(0)
        with threadpool_limits(limits=1):
            covariance = vectors.T @ vectors / len(vectors)
        pool["covariance"] = vectors, covariance, {}
    vectors, covariance, factorizations = pool["covariance"]
    if strength not in factorizations:
        regularized = covariance + np.eye(covariance.shape[0], dtype=covariance.dtype) * covariance.diagonal().mean() * strength
        factorizations[strength] = cho_factor(regularized, check_finite=False)
    p = softmax(logits / float(config.get("pseudo_temperature", 1.)))
    class_count = logits.shape[1]
    top = int(config.get("pseudo_top", 80))
    cutoff = np.partition(p, -top, axis=0)[-top]
    assignment = np.where(p >= cutoff, p, 0.)
    assignment *= pool["artist_size"] ** -float(config.get("artist_discount", .55))
    assignment /= np.maximum(assignment.sum(0), 1e-8)
    means = vectors.T @ assignment
    classifier = cho_solve(factorizations[strength], means, check_finite=False)
    result = vectors @ classifier - float(config.get("discriminant_bias", .5)) * (means * classifier).sum(0)
    result -= result.mean(1, keepdims=True)
    scale = (logits - logits.mean(1, keepdims=True)).std()
    return result * scale / max(result.std(), 1e-8)


def words(text):
    plain = "".join(c for c in unicodedata.normalize("NFKD", str(text).casefold())
                    if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", plain)


def dictionary_artist_evidence(pool, classes, match_mode):
    """Match only artist mentions already present in the supplied dictionary."""
    key = f"artist-terms-{match_mode}"
    if key not in pool:
        phrases = [" " + " ".join(words(phrase)) + " " for phrase in DATA["concept_phrases"]]
        names, inverse = np.unique(pool["artist_names"].astype(str), return_inverse=True)
        artist_terms = [words(name) for name in names]
        surname_count = {}
        for tokens in artist_terms:
            if len(tokens) > 1:
                surname_count[tokens[-1]] = surname_count.get(tokens[-1], 0) + 1
        evidence = np.zeros((len(names), classes))
        for i, tokens in enumerate(artist_terms):
            if not tokens or tokens[0] == "unattributed":
                continue
            name = " ".join(tokens)
            surname = tokens[-1]
            for phrase, owner in zip(phrases, DATA["concept_owner"]):
                if len(name) >= 5 and " " + name + " " in phrase:
                    evidence[i, owner] += 1
                elif match_mode == "alias" and len(surname) >= 5 and surname_count.get(surname) == 1:
                    if " " + surname + " " in phrase:
                        evidence[i, owner] += .55
        pool[key] = np.log1p(evidence)[inverse]
    return pool[key]


def prompt_evidence(scores, X, pool, mode, examples=False):
    key = ("prompts", mode, examples)
    if key not in pool["style_evidence"]:
        constant = "EXAMPLE_PROMPT_FEATURES" if examples else "PROMPT_FEATURES"
        if constant in globals():
            vectors, names = globals()[constant]
        else:
            filename = "example_prompt_features.npz" if examples else "prompt_features.npz"
            with np.load(filename) as feature_file:
                vectors = feature_file["embeddings"].astype(np.float32)
                names = feature_file["names"]
        raw = X @ vectors.T
        raw -= raw.mean(0)
        output = []
        for name in CLASS_NAMES:
            owned = raw[:, names == name]
            if mode == "first":
                output.append(owned[:, 0])
            elif mode == "top":
                output.append(np.sort(owned, axis=1)[:, -2:].mean(1))
            else:
                output.append(owned.mean(1))
        evidence = np.column_stack(output)
        evidence -= evidence.mean(1, keepdims=True)
        scale = (scores - scores.mean(1, keepdims=True)).std()
        pool["style_evidence"][key] = evidence * scale / max(evidence.std(), 1e-8)
    return pool["style_evidence"][key]


def semantic_axes(scores, X, pool, damping):
    """Separate style prototypes against variation among their concept phrases."""
    from scipy.linalg import solve

    key = ("semantic-axes", damping)
    if key not in pool["style_evidence"]:
        concepts = DATA["concept_embeddings"].astype(np.float32)
        owners = DATA["concept_owner"]
        classes = scores.shape[1]
        centroids = np.stack([concepts[owners == c].mean(0) for c in range(classes)])
        residual = concepts - centroids[owners]
        target = .65 * centroids + .35 * DATA["class_text_embeddings"]
        target -= target.mean(0)
        covariance = residual.T @ residual / len(residual)
        covariance.flat[::len(covariance)+1] += damping * covariance.diagonal().mean()
        axes = solve(covariance, target.T, assume_a="pos").T
        evidence = (X - X.mean(0)) @ unit_rows(axes).T
        evidence -= evidence.mean(1, keepdims=True)
        scale = (scores - scores.mean(1, keepdims=True)).std()
        pool["style_evidence"][key] = evidence * scale / max(evidence.std(), 1e-8)
    return pool["style_evidence"][key]


def frozen_artist_text(logits, pool, mode):
    key = ("frozen-artist-text", mode)
    if key not in pool["style_evidence"]:
        if "ARTIST_TEXT_FEATURES" in globals():
            names, evidence = ARTIST_TEXT_FEATURES
        else:
            with np.load("artist_text_features.npz") as table:
                names, evidence = table["artists"], table["evidence"].astype(np.float32)
        artist_table = {name: i for i, name in enumerate(names)}
        indices = np.array([artist_table.get(name, -1) for name in pool["artist_names"]])
        if mode == "class":
            selected = evidence[0]
        elif mode == "description":
            selected = evidence[1]
        elif mode == "references":
            selected = evidence[2]
        elif mode == "references+description":
            selected = .65 * evidence[2] + .35 * evidence[1]
        else:
            selected = evidence[:2].mean(0)
        value = selected[np.maximum(0, indices)].copy()
        value -= value[indices >= 0].mean(0)
        value -= value.mean(1, keepdims=True)
        value[indices < 0] = 0
        pool["style_evidence"][key] = value / max(value.std(), 1e-8)
    scale = (logits - logits.mean(1, keepdims=True)).std()
    return pool["style_evidence"][key] * scale


def artist_network(X, pool, neighbors):
    key = ("artist-neighbors", neighbors)
    if key not in pool["graphs"]:
        artists = pool["artist"]
        counts = np.bincount(artists)
        estimates = np.zeros((len(counts), X.shape[1]), dtype=np.float32)
        np.add.at(estimates, artists, X)
        estimates /= counts[:, None]
        estimates = unit_rows(estimates - estimates.mean(0))
        sim = estimates @ estimates.T
        np.fill_diagonal(sim, -np.inf)
        nearest = np.argpartition(-sim, neighbors - 1, axis=1)[:, :neighbors]
        weights = np.take_along_axis(sim, nearest, axis=1)
        weights = np.exp(14 * (weights - weights.max(1, keepdims=True)))
        graph = csr_matrix((weights.ravel(), (np.repeat(np.arange(len(counts)), neighbors), nearest.ravel())),
                           shape=(len(counts), len(counts)))
        pool["graphs"][key] = row_normalize(graph), counts
    return pool["graphs"][key]


def artist_weighted_balance(logits, pool, strength, mass):
    """Use artists, rather than individual images, as the marginal units."""
    weight = pool["artist_size"].astype(float) ** -mass
    weight /= weight.sum()
    output = logits.copy()
    for _ in range(6):
        marginal = (softmax(output) * weight).sum(0)
        output -= strength * np.log(np.maximum(marginal, 1e-7) * logits.shape[1])
    return output


def mixture_refinement(logits, X, pool, config):
    """Refine soft pseudo-labels with several visual prototypes per style."""
    from scipy.special import logsumexp

    if "mixture_vectors" not in pool:
        centered = X - X.mean(0)
        cov = centered.T @ centered / len(X)
        eigenvalues, basis = np.linalg.eigh(cov)
        pool["mixture_vectors"] = unit_rows((centered @ basis[:, -96:]) *
                                           np.maximum(eigenvalues[-96:], 1e-4) ** -.18)
    vectors = pool["mixture_vectors"]
    classes = logits.shape[1]
    pieces = config.get("mixture_pieces", 3)
    temperature = config.get("mixture_temperature", .11)
    pseudo = softmax(logits)
    centers = []
    for evidence in pseudo.T:
        order = np.argsort(-evidence)[:110]
        chosen = [order[0]]
        while len(chosen) < pieces:
            affinity = (vectors[order] @ vectors[chosen].T).max(1)
            merit = evidence[order] * np.maximum(0., 1 - affinity)
            merit[np.isin(order, chosen)] = -1.
            chosen.append(order[merit.argmax()])
        centers.extend(vectors[chosen])
    centers = np.asarray(centers)
    anchor = np.repeat(np.log(np.maximum(pseudo, 1e-8)), pieces, axis=1)
    weights = pool["artist_size"] ** -.35
    for _ in range(config.get("mixture_steps", 4)):
        prob = softmax(vectors @ centers.T / temperature + anchor)
        centers = unit_rows((prob * weights).T @ vectors + .1 * centers)
    estimates = logsumexp((vectors @ centers.T / temperature).reshape(-1, classes, pieces), axis=2)
    estimates -= estimates.mean(0)
    estimates -= estimates.mean(1, keepdims=True)
    estimates *= logits.std() / max(estimates.std(), 1e-8)
    strength = config["mixture_weight"]
    return (1 - strength) * logits + strength * estimates


def custom_refine(scores, X, subset_key, config):
    """Refine a single unlabeled pool using frozen features and artist groups."""
    if "ensemble" in config:
        from scipy.special import ndtri

        predictions = []
        mode = config.get("ensemble_mode", "mean")
        for member in config["ensemble"]:
            value = custom_refine(scores, X, subset_key, member)
            value = value - value.mean(1, keepdims=True)
            if mode == "ranks":
                from scipy.stats import rankdata
                value = ndtri((rankdata(value, axis=0) - .5) / len(value))
            predictions.append(value / max(value.std(), 1e-8))
        stacked = np.stack(predictions)
        if mode == "reliability":
            reliability = 1 - entropy(softmax(stacked, axis=2).reshape(-1, scores.shape[1])) / np.log(scores.shape[1])
            weights = np.maximum(reliability.reshape(len(stacked), len(scores), 1), .03)
            result = (stacked * weights).sum(0) / weights.sum(0)
        elif mode == "robust":
            result = .5 * stacked.mean(0) + .5 * np.median(stacked, axis=0)
        else:
            result = stacked.mean(0)
        if config.get("title_weight"):
            result = add_title_evidence(result, pool_information(scores, X, subset_key), config)
        balance = config.get("ensemble_balance", 0.)
        result = balance_evidence(result, balance) if balance else result
        return mixture_refinement(result, X, pool_information(scores, X, subset_key), config) if config.get("mixture_weight") else result
    pool = pool_information(scores, X, subset_key)
    temperature = config.get("temperature", 1.8)
    centered = scores - config.get("center", 0.) * scores.mean(0)
    class_scale = config.get("class_scale", 0.)
    if class_scale:
        spread = scores.std(0)
        centered = centered / np.maximum(spread / spread.mean(), .2) ** class_scale
    quantile = config.get("score_quantile", 0.)
    if quantile:
        scale = np.quantile(scores, quantile, axis=0) - scores.mean(0)
        centered -= config.get("quantile_strength", 1.) * (scale - scale.mean())
    logits = centered / temperature
    concept_weight = config.get("concept", 0.)
    if concept_weight:
        evidence = class_evidence(scores, pool, config) / temperature
        logits = (1 - concept_weight) * logits + concept_weight * evidence
    prompt_weight = config.get("prompt", 0.)
    if prompt_weight:
        evidence = prompt_evidence(scores, X, pool, config.get("prompt_mode", "mean")) / temperature
        logits = (1 - prompt_weight) * logits + prompt_weight * evidence
    example_weight = config.get("example_prompt", 0.)
    if example_weight:
        evidence = prompt_evidence(scores, X, pool, config.get("example_mode", "mean"), examples=True)
        logits = (1 - example_weight) * logits + example_weight * evidence / temperature
    axis_weight = config.get("axis_weight", 0.)
    if axis_weight:
        evidence = semantic_axes(scores, X, pool, config.get("axis_damping", 1.))
        logits = (1 - axis_weight) * logits + axis_weight * evidence / temperature
    artist_weight = config.get("artist", 0.)
    if artist_weight:
        logits = smooth_artist(logits, pool, artist_weight, config.get("artist_mode", "logits"))
    local = config.get("local_artist", 0.)
    if local:
        transition = same_artist_transition(X, pool, config.get("artist_neighbors", 14))
        logits = (1 - local) * logits + local * (transition @ logits)
    artist_text = config.get("artist_text", 0.)
    if artist_text:
        text = frozen_artist_text(logits, pool, config.get("artist_text_mode", "both"))
        logits = (1 - artist_text) * logits + artist_text * text
    artist_graph = config.get("artist_graph", 0.)
    if artist_graph:
        operator, counts = artist_network(X, pool, config.get("artist_graph_neighbors", 8))
        group = np.zeros((len(counts), logits.shape[1]))
        np.add.at(group, pool["artist"], logits)
        group /= counts[:, None]
        logits = (1 - artist_graph) * logits + artist_graph * (operator @ group)[pool["artist"]]
    prototype_weight = config.get("prototype", 0.)
    if prototype_weight:
        logits = (1 - prototype_weight) * logits + prototype_weight * prototype_evidence(logits, X, pool, config)
    graph_weight = config.get("graph", 0.)
    if graph_weight:
        transition = graph_transition(X, pool, config.get("view", "centered"), config.get("neighbors", 24))
        anchor = logits
        for _ in range(config.get("steps", 2)):
            logits = (1 - graph_weight) * anchor + graph_weight * (transition @ logits)
    dictionary = config.get("dictionary_artist", 0.)
    if dictionary:
        logits = logits + dictionary * dictionary_artist_evidence(pool, logits.shape[1],
                                                                    config.get("dictionary_mode", "exact"))
    discriminant = config.get("discriminant", 0.)
    if discriminant:
        anchor = logits
        for _ in range(config.get("pseudo_steps", 1)):
            evidence = pseudo_discriminant(logits, X, pool, config)
            logits = (1 - discriminant) * anchor + discriminant * evidence
    balance = config.get("balance", 0.)
    if balance:
        mass = config.get("artist_balance", 0.)
        logits = artist_weighted_balance(logits, pool, balance, mass) if mass else balance_evidence(logits, balance)
    if dictionary:
        logits = logits + .25 * dictionary * dictionary_artist_evidence(pool, logits.shape[1],
                                                                         config.get("dictionary_mode", "exact"))
    if config.get("mixture_weight"):
        logits = mixture_refinement(logits, X, pool, config)
    if config.get("title_weight"):
        logits = add_title_evidence(logits, pool, config)
    return logits


def add_title_evidence(logits, pool, config):
    key = ("titles", config.get("title_pool", 0.))
    if key not in pool["style_evidence"]:
        if "TITLE_TEXT_FEATURES" in globals():
            values = TITLE_TEXT_FEATURES[0][pool["indices"]].copy()
        else:
            with np.load("title_text_features.npz") as data:
                values = data["evidence"][pool["indices"]].astype(np.float32)
        values -= values.mean(0)
        values -= values.mean(1, keepdims=True)
        group_weight = key[1]
        if group_weight:
            values = (1 - group_weight) * values + group_weight * artist_mean(values, pool["artist"])
        pool["style_evidence"][key] = values / max(values.std(), 1e-8)
    deviation = (logits - logits.mean(1, keepdims=True)).std()
    weight = config["title_weight"]
    return (1 - weight) * logits + weight * deviation * pool["style_evidence"][key]
