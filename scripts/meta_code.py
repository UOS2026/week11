# OUR METADATA FEATURE — the year written in the title (no labels, no style folder)
# image_filename looks like "Impressionism/claude-monet_the-cliff-walk-at-pourville.jpg".
# The folder before "/" is the ground-truth style, so it is cut off first and never read.
import re


def title_of(filename):
    stem = str(filename).split("/", 1)[-1].rsplit(".", 1)[0]   # drop style folder and extension
    return stem.split("_", 1)[1] if "_" in stem else stem      # drop the artist slug


def year_of(title):
    years = re.findall(r"(?<!\d)(1[2-9]\d\d|20[0-2]\d)(?!\d)", title)
    return int(years[-1]) if years else -1


TITLE_RAW = [title_of(f) for f in DATA["image_filename"]]
TITLE_YEAR = np.array([year_of(t) for t in TITLE_RAW])

_artist_dated = pd.Series(TITLE_YEAR > 0).groupby(DATA["artist"]).any()
print(f"paintings with a year in the title: {100 * (TITLE_YEAR > 0).mean():.1f}%")
print(f"artists with at least one dated title: {100 * _artist_dated.mean():.1f}%")
print("examples (artist | title | year):")
for _i in [0, 4000, 8000, 12000, 16000, 20000]:
    print(f"  {DATA['artist'][_i]:24s} | {TITLE_RAW[_i][:45]:45s} | {TITLE_YEAR[_i]}")
