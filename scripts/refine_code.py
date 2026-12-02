def custom_refine(scores, X, subset_key, config):
    """Team method (V6, course data only). See §2.4–2.5 and §3.1.1.

    The whole pool is refined at once with team_refine() from §2.5:
    V2 artist + title-year EM (two settings mixed 3:1) -> V3 artist-name and painter-prompt
    evidence -> V4 evidence from other artists' paintings -> V5 class-mass correction
    -> V6 messages along each artist's dated career.
    Nothing here reads LABELS or the style folder of image_filename. Metadata used:
    DATA["artist"] and the title part of DATA["image_filename"]; text: TEAM_TEXT (§2.4).
    The soft labels inside are the method's own predictions (pseudo-labels).
    """
    subset, seed = subset_key.rsplit("_", 1)
    idx = SPLITS[int(seed)][subset]                       # row -> painting id (for metadata only)
    assert len(idx) == len(X) and np.allclose(X[:5], DATA["image_embeddings"][idx[:5]])
    artists = DATA["artist"][idx].astype(str)
    titles = DATA["image_filename"][idx]                  # title_year() drops the style folder first
    return team_refine(scores, X, artists, titles, config)["v6"]
