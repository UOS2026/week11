"""Strings we embed with the provided encode_texts(). Nothing here reads a label or the style folder."""
import numpy as np


def artist_display(name):
    return " ".join(w[:1].upper() + w[1:] for w in str(name).split(" "))


def clean_title(fname):
    base = str(fname).split("/", 1)[-1]                  # drop the style folder (ground truth)
    stem = base.rsplit(".", 1)[0]
    title = stem.split("_", 1)[1] if "_" in stem else stem   # drop the artist slug
    title = title.replace("(1)", "").replace("-", " ").strip()
    return " ".join(title.split())


def artist_prompts(artists, style_names):
    names = [artist_display(a) for a in artists]
    by = [f"a painting by {n}" for n in names]
    styled = [f"a {s} painting by {n}" for n in names for s in style_names]
    return by, styled


def title_prompts(filenames):
    return [f'a painting titled "{clean_title(f)}"' for f in filenames]
