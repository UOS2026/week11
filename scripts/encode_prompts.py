"""Encode new visual descriptions with the assignment's frozen text tower."""
from pathlib import Path

import numpy as np
import open_clip
import torch
import sys

STYLES = {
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


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(8)
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device=device)
    model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    descriptions = [f"An image of {description}." for group in STYLES.values() for description in group]
    with torch.inference_mode():
        vectors = model.encode_text(tokenizer(descriptions).to(device), normalize=True).float().cpu().numpy()
    np.savez_compressed("prompt_features.npz", embeddings=vectors.astype(np.float16),
                        names=np.asarray([name for name in STYLES for _ in STYLES[name]]))
    print("Frozen prompt feature export", vectors.shape, device, flush=True)
    if "--artist-evidence" in sys.argv:
        with np.load("ailab_wikiart_clip_vitb32.npz", allow_pickle=True) as data:
            names = np.unique(np.char.lower(np.char.strip(data["artist"].astype(str))))
            templates = data["class_text_embeddings"].astype(np.float32)
            classes = data["class_names"].astype(str)
        text_by_style = vectors.reshape(len(STYLES), 4, -1).mean(1)
        text_by_style /= np.linalg.norm(text_by_style, axis=1, keepdims=True)
        order = [list(STYLES).index(name) for name in classes]
        gallery = [templates, text_by_style[order]]
        example_path = Path("example_prompt_features.npz")
        if example_path.exists():
            with np.load(example_path) as examples:
                example_values = examples["embeddings"].astype(np.float32)
                example_names = examples["names"]
            gallery.append(np.stack([example_values[example_names == name].mean(0) for name in classes]))
        caption_templates = ("a fine-art painting by {}", "the painter {}", "artworks in the style of {}")
        captions = [pattern.format(name.replace("-", " ")) for pattern in caption_templates for name in names]
        features = []
        with torch.inference_mode():
            for start in range(0, len(captions), 96):
                text = tokenizer(captions[start:start+96]).to(device)
                features.append(model.encode_text(text, normalize=True).float().cpu().numpy())
        artist = np.concatenate(features).reshape(len(caption_templates), len(names), -1).mean(0)
        artist /= np.maximum(np.linalg.norm(artist, axis=1, keepdims=True), 1e-8)
        evidence = [artist @ table.T for table in gallery[:2]]
        if len(gallery) == 3:
            nearest = artist @ example_values.T
            evidence.append(np.stack([np.sort(nearest[:, example_names == name], axis=1)[:, -2:].mean(1)
                                      for name in classes], axis=1))
        np.savez_compressed("artist_text_features.npz", artists=names, evidence=np.stack(evidence).astype(np.float16))
        print("Read-only artist metadata scores", len(names), device, flush=True)
    if "--title-evidence" in sys.argv:
        with np.load("ailab_wikiart_clip_vitb32.npz", allow_pickle=True) as data:
            # Strip the directory and the artist prefix before looking at titles.
            filenames = data["image_filename"]
            classes = data["class_names"].astype(str)
            class_vectors = data["class_text_embeddings"].astype(np.float32)
        titles = []
        for filename in filenames:
            basename = str(filename).replace("\\", "/").rsplit("/", 1)[-1]
            title = basename.partition("_")[2].rsplit(".", 1)[0].replace("-", " ")
            titles.append(title or "untitled")
        unique, inverse = np.unique(titles, return_inverse=True)
        order = [list(STYLES).index(name) for name in classes]
        descriptions = vectors.reshape(len(STYLES), 4, -1).mean(1)[order]
        descriptions /= np.linalg.norm(descriptions, axis=1, keepdims=True)
        references = .6 * class_vectors + .4 * descriptions
        components = []
        with torch.inference_mode():
            for first in range(0, len(unique), 160):
                text = [f'A painting titled "{title}".' for title in unique[first:first + 160]]
                embedded = model.encode_text(tokenizer(text).to(device), normalize=True).float().cpu().numpy()
                components.append(embedded @ references.T)
        result = np.concatenate(components)[inverse]
        np.savez_compressed("title_text_features.npz", evidence=result.astype(np.float16))
        print("Read-only title metadata scores", result.shape, device, flush=True)


if __name__ == "__main__":
    main()
