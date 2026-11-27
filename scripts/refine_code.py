def custom_refine(scores, X, subset_key, config):
    """Artist- and year-aware transductive EM (training-free). See §3.1.1.

    The whole pool is refined at once. Nothing here reads LABELS or the style
    folder of image_filename. Metadata used: DATA["artist"] and TITLE_YEAR
    (§2.4, the year written in the title).

    1. Fixed evidence: CLIP zero-shot log-probabilities + a log-mean-exp score
       over each style's 10 concept phrases.
    2. E-step: add the evidence re-estimated from the current soft labels Q,
       pool the probabilities over each artist's paintings, then balance the
       predicted styles with a few Sinkhorn steps (uniform column mass).
    3. M-step: from Q, re-estimate image-space style prototypes and a Gaussian
       over the year of each style.
    The soft labels are the method's own predictions (pseudo-labels); no
    ground-truth label is fitted anywhere.
    """
    cfg = dict(w_concept=0.25, concept_scale=100.0, w_artist=3.0, sinkhorn_iters=3,
               em_steps=5, kappa=20.0, w_image=0.5, w_year=1.0, year_min_sd=25.0)
    cfg.update(config)
    subset, seed = subset_key.rsplit("_", 1)
    idx = SPLITS[int(seed)][subset]                       # row -> painting id (for metadata)
    assert len(idx) == len(X) and np.allclose(X[:5], DATA["image_embeddings"][idx[:5]])
    n, n_cls = scores.shape
    eps = 1e-12

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)

    def sinkhorn(Q, iters):
        for _ in range(iters):                            # every style gets n / C mass
            Q = Q / Q.sum(axis=0, keepdims=True) * (n / n_cls)
            Q = Q / Q.sum(axis=1, keepdims=True)
        return Q

    # 1) fixed evidence
    Z0 = np.log(np.clip(scores, eps, None))               # scores = softmax(100 * cos)
    if cfg["w_concept"]:
        sim = cfg["concept_scale"] * X @ DATA["concept_embeddings"].T
        owner = DATA["concept_owner"]
        Zc = np.zeros((n, n_cls))
        for c in range(n_cls):
            s = sim[:, owner == c]
            top = s.max(axis=1, keepdims=True)
            Zc[:, c] = (top + np.log(np.exp(s - top).mean(axis=1, keepdims=True))).ravel()
        Z0 = Z0 + cfg["w_concept"] * Zc

    # 2) artist groups; year = own title year, else the median dated year of the artist
    _, group = np.unique(DATA["artist"][idx], return_inverse=True)
    n_groups = group.max() + 1
    group_size = np.bincount(group, minlength=n_groups).astype(float)
    own_year = TITLE_YEAR[idx].astype(float)
    artist_year = np.full(n_groups, np.nan)
    for gi in range(n_groups):
        dated = own_year[(group == gi) & (own_year > 0)]
        if len(dated):
            artist_year[gi] = np.median(dated)
    year = np.where(own_year > 0, own_year, artist_year[group])
    has_year = np.isfinite(year)

    def pool_and_balance(Z):
        if cfg["w_artist"]:
            P = softmax(Z)
            M = np.zeros((n_groups, n_cls))
            np.add.at(M, group, P)
            M /= group_size[:, None]                      # artist-level style distribution
            Z = Z + cfg["w_artist"] * np.log(M[group] + eps)
        Q = softmax(Z)
        return sinkhorn(Q, cfg["sinkhorn_iters"]) if cfg["sinkhorn_iters"] else Q

    Q = pool_and_balance(Z0)
    year_mean = year_sd = None
    for _ in range(cfg["em_steps"]):
        Z = Z0.copy()
        if cfg["w_image"]:                                # image-space style prototypes
            Z += cfg["w_image"] * cfg["kappa"] * X @ unit(Q.T @ X).T
        if cfg["w_year"] and has_year.any():              # one Gaussian over years per style
            w, yv = Q[has_year], year[has_year]
            year_mean = (w * yv[:, None]).sum(0) / w.sum(0)
            year_sd = np.sqrt((w * (yv[:, None] - year_mean) ** 2).sum(0) / w.sum(0))
            year_sd = np.maximum(year_sd, cfg["year_min_sd"])
            ll = -0.5 * ((yv[:, None] - year_mean) / year_sd) ** 2 - np.log(year_sd)
            Z[has_year] += cfg["w_year"] * (ll - ll.max(axis=1, keepdims=True))
        Q = pool_and_balance(Z)

    globals().setdefault("MY_DIAGNOSTICS", {})[subset_key] = {
        "artists": int(n_groups),
        "paintings per artist": float(n / n_groups),
        "own title year (%)": 100 * float((own_year > 0).mean()),
        "year incl. artist median (%)": 100 * float(has_year.mean()),
        "year mean per style": None if year_mean is None else np.round(year_mean).astype(int).tolist(),
        "year sd per style": None if year_sd is None else np.round(year_sd).astype(int).tolist(),
    }
    return Q
