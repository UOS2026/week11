"""Additional CLIP prompts using representative movements and painters."""
import numpy as np
import open_clip
import torch

MOVEMENT_EXAMPLES = {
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


def main():
    torch.set_num_threads(8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device=device)
    model.eval()
    tokenize = open_clip.get_tokenizer("ViT-B-32")
    names = np.asarray([name for name in MOVEMENT_EXAMPLES for _ in MOVEMENT_EXAMPLES[name]])
    text = [f"a {name} painting in the style of {painter}" for name, artists in MOVEMENT_EXAMPLES.items() for painter in artists]
    with torch.inference_mode():
        embedding = model.encode_text(tokenize(text).to(device), normalize=True).float().cpu().numpy()
    np.savez_compressed("example_prompt_features.npz", embeddings=embedding.astype(np.float16), names=names)
    print("Encoded visual reference prompts", embedding.shape, device, flush=True)


if __name__ == "__main__":
    main()
