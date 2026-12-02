# TEAM TEXT FEATURES — frozen CLIP text embeddings of our own strings (encode_texts(), §2.3)
# Strings written by 김동윤 (branch dongyun, scripts/encode_prompts.py and encode_examples.py).
# Nothing here reads labels or the style folder of image_filename. The values are rounded to
# float16, the precision the team's saved files used, so the numbers match the branch runs.
STYLE_DESCRIPTIONS = {
    "Abstract Expressionism": ("a gestural abstract expressionist painting", "vigorous action painting with drips and splatters", "large abstract color fields with rough painterly edges", "an expressive nonrepresentational canvas of sweeping marks"),
    "Art Nouveau Modern": ("Art Nouveau or Jugendstil decorative art", "curvilinear botanical ornaments and flowing whiplash lines", "a turn-of-the-century decorative poster with an elegant elongated figure", "stylized floral borders and flat sinuous outlines"),
    "Baroque": ("a seventeenth-century Baroque oil painting", "theatrical chiaroscuro and dramatic diagonal movement", "an ornate dramatic religious scene with strongly lit figures and deep shadow", "rich dark colors and dynamic theatrical composition"),
    "Cubism": ("a cubist painting with fragmented interlocking facets", "analytic Cubism with muted fractured geometric planes", "a synthetic cubist collage with flat overlapping shapes", "a still life shown from several viewpoints at once"),
    "Expressionism": ("an expressionist figurative painting", "distorted recognizable figures and expressive outlines", "raw jagged brushwork and emotionally heightened unnatural colors", "an angular figure or landscape painted with psychological intensity"),
    "Impressionism": ("a French Impressionist painting", "fleeting effects of sunlight painted with loose broken brush marks", "a softly illuminated outdoor landscape with small optical strokes", "an impressionist plein-air view of everyday leisure or nature"),
    "Italian Renaissance": ("an Italian Renaissance fresco or oil painting", "classical proportion, central perspective and idealized figures", "serene Renaissance religious figures in a balanced architectural space", "sfumato modeling and harmonious humanist composition"),
    "Minimalism": ("a minimalist fine art painting", "a spare composition with repeated simple geometric forms", "a flat unmodulated monochrome field with clean hard edges", "minimal art with restrained nonrepresentational forms"),
    "Northern Renaissance": ("a Northern Renaissance oil painting", "minute naturalistic detail in a fifteenth-century Flemish painting", "meticulous glazed oil technique with rich fabrics and symbolic objects", "a German or early Netherlandish painting with crisp elaborate detail"),
    "Pointillism": ("a pointillist or Neo-Impressionist painting", "a landscape composed of thousands of distinct small points of pure color", "divisionist stippled brushwork with optical color mixing", "a systematically dotted painting with a granular luminous surface"),
    "Pop Art": ("a Pop Art painting or screen print", "bright commercial graphic imagery and bold flat colors", "comic-strip outlines and mass media imagery in a gallery artwork", "repeated screen-printed consumer imagery in saturated colors"),
    "Post Impressionism": ("a Post-Impressionist painting", "structured bold brushwork and deliberate color construction", "a landscape of thick expressive strokes and emphatic contour", "decorative flat colors or faceted landscape masses, with visible painted texture"),
    "Realism": ("a nineteenth-century realist oil painting", "a naturalistic unidealized depiction of ordinary people at work", "a sober painting of everyday life rendered with credible light and anatomy", "realist landscape or genre painting with earthy colors and solid forms"),
    "Rococo": ("an eighteenth-century Rococo painting", "light pastel colors and playful aristocratic scenes", "ornate curving decoration and a delicately painted courtly garden", "a fête galante with airy soft light and fanciful detail"),
    "Symbolism": ("a late nineteenth-century Symbolist painting", "mysterious allegorical imagery in a dreamlike space", "a mythological or spiritual vision rendered as a fin-de-siècle artwork", "melancholic fantasy with decorative enigmatic symbols"),
}
# Six well-known painters per style, written as text prompts ("a Baroque painting in the style of Rembrandt").
REFERENCE_PAINTERS = {
    "Abstract Expressionism": ("Jackson Pollock", "Mark Rothko", "Willem de Kooning", "Franz Kline", "Barnett Newman", "Joan Mitchell"),
    "Art Nouveau Modern": ("Alphonse Mucha", "Gustav Klimt", "Aubrey Beardsley", "Eugene Grasset", "Koloman Moser", "Jan Toorop"),
    "Baroque": ("Caravaggio", "Peter Paul Rubens", "Rembrandt", "Diego Velazquez", "Artemisia Gentileschi", "Gian Lorenzo Bernini"),
    "Cubism": ("Pablo Picasso", "Georges Braque", "Juan Gris", "Albert Gleizes", "Jean Metzinger", "Fernand Leger"),
    "Expressionism": ("Ernst Ludwig Kirchner", "Emil Nolde", "Egon Schiele", "Oskar Kokoschka", "Franz Marc", "Edvard Munch"),
    "Impressionism": ("Claude Monet", "Camille Pissarro", "Alfred Sisley", "Pierre-Auguste Renoir", "Berthe Morisot", "Mary Cassatt"),
    "Italian Renaissance": ("Leonardo da Vinci", "Raphael", "Sandro Botticelli", "Michelangelo", "Piero della Francesca", "Domenico Ghirlandaio"),
    "Minimalism": ("Agnes Martin", "Robert Ryman", "Frank Stella", "Ellsworth Kelly", "Ad Reinhardt", "Jo Baer"),
    "Northern Renaissance": ("Jan van Eyck", "Albrecht Durer", "Hans Holbein the Younger", "Lucas Cranach the Elder", "Rogier van der Weyden", "Hans Memling"),
    "Pointillism": ("Georges Seurat", "Paul Signac", "Henri-Edmond Cross", "Maximilien Luce", "Theo van Rysselberghe", "Albert Dubois-Pillet"),
    "Pop Art": ("Andy Warhol", "Roy Lichtenstein", "James Rosenquist", "Tom Wesselmann", "Peter Blake", "Richard Hamilton"),
    "Post Impressionism": ("Vincent van Gogh", "Paul Cezanne", "Paul Gauguin", "Henri de Toulouse-Lautrec", "Emile Bernard", "Maurice Denis"),
    "Realism": ("Gustave Courbet", "Jean-Francois Millet", "Honore Daumier", "Ilya Repin", "Thomas Eakins", "Rosa Bonheur"),
    "Rococo": ("Jean-Honore Fragonard", "Francois Boucher", "Antoine Watteau", "Nicolas Lancret", "Giovanni Battista Tiepolo", "Jean-Baptiste Pater"),
    "Symbolism": ("Gustave Moreau", "Odilon Redon", "Arnold Bocklin", "Fernand Khnopff", "Jean Delville", "Gustave Moreau"),
}
ARTIST_CAPTIONS = ("a fine-art painting by {}", "the painter {}", "artworks in the style of {}")


def _f16(a):
    return np.asarray(a, dtype=np.float16).astype(np.float32)


def _unit_rows(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


_styles = list(STYLE_DESCRIPTIONS)
_order = [_styles.index(c) for c in CLASS_NAMES]                     # dictionary order -> class order
_desc = encode_texts([f"An image of {d}." for s in _styles for d in STYLE_DESCRIPTIONS[s]],
                     cache_key="team_style_descriptions")
_refs = encode_texts([f"a {s} painting in the style of {p}" for s in _styles for p in REFERENCE_PAINTERS[s]],
                     cache_key="team_reference_painters")
_ref_style = np.array([CLASS_NAMES.index(s) for s in _styles for _ in REFERENCE_PAINTERS[s]])
_names = np.unique(np.char.lower(np.char.strip(DATA["artist"].astype(str))))   # every artist name in the metadata
_cap_strings = [t.format(n.replace("-", " ")) for t in ARTIST_CAPTIONS for n in _names]
_cap = np.concatenate([encode_texts(_cap_strings[i:i + 256], cache_key=f"team_artist_captions_{i // 256}")
                       for i in range(0, len(_cap_strings), 256)])   # 256 at a time: one batch of 1,917 needs > 1 GB
_artist = _unit_rows(_cap.reshape(len(ARTIST_CAPTIONS), len(_names), -1).mean(0))
_by_style = _unit_rows(_desc.reshape(len(_styles), 4, -1).mean(1))[_order]
_refs16 = _f16(_refs)
_nearest_ref = _artist @ _refs16.T
TEAM_TEXT = {
    "prompt": _f16(_desc), "prompt_style": np.array([s for s in _styles for _ in STYLE_DESCRIPTIONS[s]]),
    "reference": _refs16, "reference_style": _ref_style,
    "artists": _names,
    # artist-name evidence per style: vs class names, vs style descriptions, vs the two closest painter prompts
    "artist_evidence": _f16(np.stack([
        _artist @ DATA["class_text_embeddings"].T,
        _artist @ _by_style.T,
        np.stack([np.sort(_nearest_ref[:, _ref_style == c], axis=1)[:, -2:].mean(1) for c in range(NUM_CLASSES)], axis=1),
    ])),
}
print("style descriptions", TEAM_TEXT["prompt"].shape, "| painter prompts", TEAM_TEXT["reference"].shape,
      "| artist names", len(_names), "| artist evidence", TEAM_TEXT["artist_evidence"].shape)
