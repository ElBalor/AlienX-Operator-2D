"""Hard negatives: real images pushed through ordinary post-processing.

These are labelled REAL on purpose. Heavy JPEG compression, colour grading,
resizing, upscaling and screenshot-style re-encoding are things people do to
authentic photographs and artwork, not evidence of manipulation. Without them
the detector can learn "compression artefact = fake", which is exactly the
shortcut that makes it flag graded real art and miss clean synthetic output.

Photoshop retouching is different: it changes content, so it stays labelled
FAKE and lives in the ``edited_photoshop`` bucket instead.
"""

from __future__ import annotations

import random

from PIL import Image, ImageEnhance, ImageFilter

VARIANTS = ("jpeg_heavy", "graded", "upscaled", "screenshot", "web_resize")


def _fit_within(image: Image.Image, max_side: int) -> Image.Image:
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image
    scale = max_side / longest
    return image.resize((max(8, round(width * scale)), max(8, round(height * scale))),
                        Image.Resampling.BICUBIC)


def _resize(image: Image.Image, scale: float, method=Image.Resampling.BICUBIC) -> Image.Image:
    width, height = image.size
    return image.resize((max(8, round(width * scale)), max(8, round(height * scale))), method)


def _grade(image: Image.Image, rng: random.Random) -> Image.Image:
    """Apply a display-style grade: contrast, colour, warmth, slight sharpening."""
    graded = ImageEnhance.Color(image).enhance(rng.uniform(0.75, 1.45))
    graded = ImageEnhance.Contrast(graded).enhance(rng.uniform(0.9, 1.2))
    graded = ImageEnhance.Brightness(graded).enhance(rng.uniform(0.92, 1.1))
    warmth = rng.uniform(-0.08, 0.10)
    red, green, blue = graded.split()
    red = red.point(lambda v, w=warmth: max(0, min(255, round(v * (1 + w)))))
    blue = blue.point(lambda v, w=warmth: max(0, min(255, round(v * (1 - w)))))
    graded = Image.merge("RGB", (red, green, blue))
    return graded.filter(ImageFilter.UnsharpMask(radius=1.2, percent=rng.randint(40, 110), threshold=3))


def hard_negative_variants(image: Image.Image, seed: int,
                           variants: tuple[str, ...] = VARIANTS) -> list[tuple[str, Image.Image]]:
    """Return [(variant_name, transformed_image)] for one real source image."""
    rng = random.Random(seed)
    original = image.convert("RGB")
    produced: list[tuple[str, Image.Image]] = []
    for variant in variants:
        if variant == "jpeg_heavy":
            # Detail survives; the block structure is what a detector must not
            # treat as manipulation evidence on its own.
            produced.append((variant, _resize(original, 1.0).filter(
                ImageFilter.GaussianBlur(radius=0.3))))
        elif variant == "graded":
            produced.append((variant, _grade(original, rng)))
        elif variant == "upscaled":
            small = _resize(original, rng.uniform(0.30, 0.45))
            produced.append((variant, small.resize(original.size, Image.Resampling.BICUBIC)))
        elif variant == "screenshot":
            scaled = _resize(original, rng.uniform(0.75, 0.9))
            produced.append((variant, _grade(scaled, rng).filter(
                ImageFilter.UnsharpMask(radius=0.8, percent=70, threshold=2))))
        elif variant == "web_resize":
            produced.append((variant, _fit_within(original, 720)))
        else:
            raise ValueError(f"Unknown hard-negative variant {variant!r}; expected {VARIANTS}")
    return produced


def save_variant(image: Image.Image, variant: str, destination) -> None:
    """Save a hard negative. Compression variants really are re-encoded."""
    if variant == "jpeg_heavy":
        image.save(destination, format="JPEG", quality=35, subsampling=2, optimize=False)
    elif variant == "screenshot":
        image.save(destination, format="JPEG", quality=70, subsampling=1, optimize=False)
    elif variant == "web_resize":
        image.save(destination, format="JPEG", quality=80, subsampling=1, optimize=False)
    else:
        image.save(destination, format="PNG", optimize=False)
