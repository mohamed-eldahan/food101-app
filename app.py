"""Food-101 food classifier: a single-file Streamlit app.

Rebuilds the GoogLeNet classifier from the "Food-101 GoogLeNet" notebook, loads a
checkpoint from models/, and predicts one of 101 food classes for an uploaded photo.
Everything runs in this one process: no API, no second server.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms

# The 101 Food-101 class names in the dataset's label order (0..100), exactly as the
# dataset's ClassLabel stores them. This order is load-bearing: reordering the list
# silently mislabels every prediction.
CLASS_NAMES = [
    "apple_pie",
    "baby_back_ribs",
    "baklava",
    "beef_carpaccio",
    "beef_tartare",
    "beet_salad",
    "beignets",
    "bibimbap",
    "bread_pudding",
    "breakfast_burrito",
    "bruschetta",
    "caesar_salad",
    "cannoli",
    "caprese_salad",
    "carrot_cake",
    "ceviche",
    "cheesecake",
    "cheese_plate",
    "chicken_curry",
    "chicken_quesadilla",
    "chicken_wings",
    "chocolate_cake",
    "chocolate_mousse",
    "churros",
    "clam_chowder",
    "club_sandwich",
    "crab_cakes",
    "creme_brulee",
    "croque_madame",
    "cup_cakes",
    "deviled_eggs",
    "donuts",
    "dumplings",
    "edamame",
    "eggs_benedict",
    "escargots",
    "falafel",
    "filet_mignon",
    "fish_and_chips",
    "foie_gras",
    "french_fries",
    "french_onion_soup",
    "french_toast",
    "fried_calamari",
    "fried_rice",
    "frozen_yogurt",
    "garlic_bread",
    "gnocchi",
    "greek_salad",
    "grilled_cheese_sandwich",
    "grilled_salmon",
    "guacamole",
    "gyoza",
    "hamburger",
    "hot_and_sour_soup",
    "hot_dog",
    "huevos_rancheros",
    "hummus",
    "ice_cream",
    "lasagna",
    "lobster_bisque",
    "lobster_roll_sandwich",
    "macaroni_and_cheese",
    "macarons",
    "miso_soup",
    "mussels",
    "nachos",
    "omelette",
    "onion_rings",
    "oysters",
    "pad_thai",
    "paella",
    "pancakes",
    "panna_cotta",
    "peking_duck",
    "pho",
    "pizza",
    "pork_chop",
    "poutine",
    "prime_rib",
    "pulled_pork_sandwich",
    "ramen",
    "ravioli",
    "red_velvet_cake",
    "risotto",
    "samosa",
    "sashimi",
    "scallops",
    "seaweed_salad",
    "shrimp_and_grits",
    "spaghetti_bolognese",
    "spaghetti_carbonara",
    "spring_rolls",
    "steak",
    "strawberry_shortcake",
    "sushi",
    "tacos",
    "takoyaki",
    "tiramisu",
    "tuna_tartare",
    "waffles",
]

DISPLAY_NAMES = [name.replace("_", " ") for name in CLASS_NAMES]
NUM_CLASSES = len(CLASS_NAMES)

MODELS_DIR = Path(__file__).resolve().parent / "models"

# The notebook's evaluation pipeline, step for step: shorter side to 256, centre crop to
# 224, ImageNet normalisation. Resize-then-crop copes with any aspect ratio, so a phone
# photo goes through the same steps as a Food-101 test image.
EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

# The run whose checkpoint belongs in models/: the 25,250-image Food-101 test split,
# scored once after training, no epoch picked on it. See README.md.
METRICS = {
    "test_top1": 0.7011,
    "test_top5": 0.9046,
    "test_images": 25250,
    "measured_against_this_file": False,
}

CHECKPOINT_HINT = (
    "Put the trained checkpoint (`googlenet_food101_best.pth`) in the `models/` folder "
    "next to `app.py`, then reload this page. Do not unzip it: a `.pth` is a zip on the "
    "inside, and unzipping breaks it."
)


class CheckpointError(Exception):
    """A problem with the checkpoint file. The message is shown to the user as it is."""


# --------------------------------------------------------------------------- #
# Checkpoint loading
# --------------------------------------------------------------------------- #


def _state_dict_from_dict(obj: dict):
    """Return the flat tensor dict inside a state_dict, or inside a small wrapper dict."""
    if not obj:
        return None
    if all(torch.is_tensor(value) for value in obj.values()):
        return obj
    for key in ("state_dict", "model_state_dict", "model_state", "model", "net", "weights"):
        inner = obj.get(key)
        if isinstance(inner, dict) and inner and all(torch.is_tensor(v) for v in inner.values()):
            return inner
    return None


def _strip_module_prefix(state_dict: dict) -> dict:
    if any(key.startswith("module.") for key in state_dict):
        return {
            key[len("module.") :] if key.startswith("module.") else key: value
            for key, value in state_dict.items()
        }
    return state_dict


def _first_line(text: str) -> str:
    for line in str(text).splitlines():
        if line.strip():
            return line.strip()
    return str(text)


def _build_googlenet() -> nn.Module:
    """GoogLeNet with a 101-way head, matching the notebook's model exactly.

    The notebook kept torchvision's default `aux_logits=True`, so a checkpoint saved from
    it carries the two auxiliary heads (20 tensors) as well as the main ones. Building the
    same way means those keys load instead of being reported as unexpected.
    """
    try:
        model = models.googlenet(weights=None, aux_logits=True, init_weights=False)
    except TypeError:  # older torchvision without the init_weights switch
        model = models.googlenet(weights=None, aux_logits=True)
    model.fc = nn.Linear(1024, NUM_CLASSES)
    return model


def _module_out_features(module: nn.Module) -> int:
    head = getattr(module, "fc", None)
    if not isinstance(head, nn.Linear):
        raise CheckpointError(
            "The saved model has no `fc` linear layer, so it is not the GoogLeNet "
            "classifier from the notebook."
        )
    return int(head.out_features)


def _model_from_state_dict(state_dict: dict):
    head_weight = state_dict.get("fc.weight")
    head_bias = state_dict.get("fc.bias")
    if head_weight is None or head_bias is None:
        raise CheckpointError(
            "This file holds tensors but not a GoogLeNet classifier: the keys "
            "`fc.weight` and `fc.bias` are missing."
        )

    num_classes = int(head_weight.shape[0])
    if num_classes != NUM_CLASSES:
        raise CheckpointError(
            f"This checkpoint outputs {num_classes} classes, but this app expects "
            f"{NUM_CLASSES} Food-101 classes. If it says 1000, the notebook saved the "
            "model before the head was replaced."
        )

    features = int(head_weight.shape[1])
    if features != 1024:
        raise CheckpointError(
            f"The head expects {features} features per image, but GoogLeNet's pooled "
            "output is 1024. This looks like a different backbone, so it is not the "
            "model from the notebook."
        )

    if "conv1.conv.weight" not in state_dict or "inception5b.branch4.1.conv.weight" not in state_dict:
        raise CheckpointError(
            "The keys are not a GoogLeNet state_dict (no `conv1.conv.weight` / "
            "`inception5b.branch4.1.conv.weight`). Re-export it from the notebook that "
            "trained it."
        )

    model = _build_googlenet()
    try:
        incompatible = model.load_state_dict(state_dict, strict=False)
    except RuntimeError as exc:
        raise CheckpointError(
            "The checkpoint does not fit the GoogLeNet architecture this app builds: "
            + _first_line(exc)
        ) from exc

    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)

    # The auxiliary heads are only used while training, so a checkpoint saved without
    # them (aux_logits=False) is fine. Anything else missing means the weights would be
    # random, which is not fine.
    missing_main = [key for key in missing if not key.startswith(("aux1.", "aux2."))]
    if missing_main:
        raise CheckpointError(
            "The checkpoint is missing "
            f"{len(missing_main)} key(s) the model needs, starting with "
            f"`{missing_main[0]}`. Re-export it from the notebook that trained it."
        )

    notes = []
    if missing:
        notes.append(
            f"no auxiliary-head weights in this file ({len(missing)} keys, `aux1.*` / "
            "`aux2.*`); they are only used during training, so the app does not need them"
        )
    if unexpected:
        shown = ", ".join(f"`{key}`" for key in unexpected[:3])
        more = "" if len(unexpected) <= 3 else f" and {len(unexpected) - 3} more"
        notes.append(f"ignored {len(unexpected)} unused key(s): {shown}{more}")

    return model, f"plain state_dict ({len(state_dict)} tensors)", notes


def load_checkpoint(path: Path):
    """Load a plain state_dict or a whole pickled nn.Module.

    Returns (model, description, notes).
    """
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # corrupt file, unzipped checkpoint, wrong torch version
        raise CheckpointError(
            f"`models/{path.name}` could not be read by torch ({type(exc).__name__}). "
            "If you unzipped it, that is the problem: torch saves a `.pth` as a zip and "
            "needs its layout intact. Re-export the weights from the notebook, or run "
            "`python fix_unzipped_checkpoint.py <unzipped folder>` to rebuild the file."
        ) from exc

    if isinstance(obj, nn.Module):
        num_classes = _module_out_features(obj)
        if num_classes != NUM_CLASSES:
            raise CheckpointError(
                f"The saved model outputs {num_classes} classes, but this app expects "
                f"{NUM_CLASSES} Food-101 classes."
            )
        obj.eval()
        return obj, f"full saved model ({type(obj).__name__})", []

    state_dict = _state_dict_from_dict(obj) if isinstance(obj, dict) else None
    if state_dict is None:
        raise CheckpointError(
            "This file is neither a state_dict nor a saved model. Save the weights with "
            "`torch.save(model.state_dict(), path)` or `torch.save(model, path)`."
        )

    state_dict = _strip_module_prefix(state_dict)
    model, label, notes = _model_from_state_dict(state_dict)
    model.eval()
    return model, label, notes


def find_checkpoint(models_dir: Path = MODELS_DIR):
    """Return the checkpoint to use: the newest .pth/.pt in models/, or None."""
    if not models_dir.is_dir():
        return None
    candidates = [
        p for p in models_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".pth", ".pt"}
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def unzipped_checkpoint_dir(models_dir: Path = MODELS_DIR):
    """Return a directory in models/ (or one level below it) that is an unzipped checkpoint."""
    if not models_dir.is_dir():
        return None

    def looks_unzipped(path: Path) -> bool:
        return path.is_dir() and (path / "data.pkl").is_file() and (path / "data").is_dir()

    for entry in sorted(models_dir.iterdir()):
        if looks_unzipped(entry):
            return entry
        if entry.is_dir():
            for nested in sorted(entry.iterdir()):
                if looks_unzipped(nested):
                    return nested
    return None


@st.cache_resource(show_spinner="Loading the model")
def cached_model(path_str: str, modified: float):
    return load_checkpoint(Path(path_str))


def prepare_image(image: Image.Image) -> Image.Image:
    """EXIF-correct and RGB. Sizing is the eval transform's job, so any shape works."""
    return ImageOps.exif_transpose(image).convert("RGB")


def predict(model: nn.Module, image: Image.Image) -> torch.Tensor:
    tensor = EVAL_TRANSFORM(prepare_image(image)).unsqueeze(0)
    with torch.no_grad():
        out = model(tensor)
    if isinstance(out, (tuple, list)):
        # GoogLeNet returns (main, aux1, aux2) while it is in training mode. Take the
        # main logits.
        out = out[0]
    return torch.softmax(out.squeeze(0), dim=0)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #


def _accuracy_sentence() -> str:
    base = (
        f"**How well it does.** {METRICS['test_top1']:.1%} top-1 and "
        f"{METRICS['test_top5']:.1%} top-5 on the {METRICS['test_images']:,}-image "
        "Food-101 test split, scored once after training and never used to pick an epoch. "
        "In plain terms: the right dish is the first guess about seven times in ten, and "
        "somewhere in the top five about nine times in ten."
    )
    if not METRICS["measured_against_this_file"]:
        base += (
            " Those numbers belong to the run that produced the checkpoint in `models/`; "
            "the app does not re-measure the file, so if you swap the weights they stay "
            "the old numbers until you update them."
        )
    return base


def about(loaded: str | None = None) -> None:
    st.markdown(
        f"""
**What this is.** A GoogLeNet image classifier trained on Food-101, a dataset of 101
food categories (apple pie, ramen, sushi, tacos, and 97 more). Give it a photo of one
dish and it returns its best guesses out of those 101 classes, with probabilities.

{_accuracy_sentence()}

**What it was trained on.** Food-101: 101 categories, 750 training and 250 test photos
each, 101,000 in total, gathered from food-sharing websites. The notebook trained on
68,175 of the training photos, held back 7,575 to watch progress, and scored the
25,250-image test split once at the end. GoogLeNet starts from ImageNet weights: the new
101-way head trains first with the backbone frozen, then the last two Inception blocks
train at a lower learning rate, nine epochs in total.

**What it is not.** Not a nutrition, calorie or allergen tool, and not a detector. It
classifies one dish filling the frame. A plate with several things on it, a photo where
the food is small, or a dish that is not one of the 101 classes still gets a confident
answer. Top-1 is 70%, so roughly one photo in three is labelled wrong even on the test
set, and the classes it mixes up are the close ones: steak, filet mignon and prime rib;
dumplings and gyoza; ravioli and tortellini.
"""
    )
    if loaded:
        st.caption(f"Loaded checkpoint: `models/{loaded}`.")


def main() -> None:
    st.set_page_config(page_title="Food-101 food classifier", page_icon="🍽️", layout="wide")

    st.title("Food-101 food classifier")
    st.markdown(
        "Upload a photo of one dish. The model picks its best guess out of 101 food "
        "classes and shows the top five with probabilities."
    )
    st.caption("GoogLeNet trained on Food-101. A demo, not a nutrition or allergen tool.")

    checkpoint = find_checkpoint()
    if checkpoint is None:
        st.error(f"No checkpoint found in `models/`. {CHECKPOINT_HINT}")
        unzipped = unzipped_checkpoint_dir()
        if unzipped is not None:
            st.warning(
                f"`models/{unzipped.name}/` is an unzipped checkpoint: it has `data.pkl` "
                "and a `data/` folder. torch cannot load it in that state. Run "
                f"`python fix_unzipped_checkpoint.py models/{unzipped.name}` to rebuild a "
                "valid `.pth`."
            )
        with st.expander("About this model"):
            about()
        st.stop()

    try:
        model, description, notes = cached_model(str(checkpoint), checkpoint.stat().st_mtime)
    except CheckpointError as exc:
        st.error(str(exc))
        st.caption(f"File: `models/{checkpoint.name}`")
        with st.expander("About this model"):
            about()
        st.stop()

    left, right = st.columns([1, 1.1], gap="large")

    image = None
    with left:
        upload = st.file_uploader(
            "Photo of one dish",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )
        if upload is not None:
            try:
                image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
            except (UnidentifiedImageError, OSError):
                st.error("That file could not be opened as an image. Try a JPEG or PNG.")
                image = None
        if image is not None:
            st.image(image, caption=f"Your image ({image.width}x{image.height})", width=420)

    with right:
        if image is None:
            st.info("Add a photo to see the prediction.")
        else:
            probs = predict(model, image)
            order = torch.argsort(probs, descending=True).tolist()[:5]

            c1, c2 = st.columns(2)
            c1.metric("Top prediction", DISPLAY_NAMES[order[0]])
            c2.metric("Confidence", f"{probs[order[0]].item():.1%}")

            st.markdown("**Top 5**")
            for rank, index in enumerate(order, start=1):
                bar, pct = st.columns([4, 1])
                bar.progress(
                    probs[index].item(), text=f"{rank}. {DISPLAY_NAMES[index]}"
                )
                pct.markdown(f"{probs[index].item():.1%}")

            st.caption(
                "These are the model's guesses, not a statement about what the food is. "
                "One photo in three is labelled wrong even on the test set."
            )

    with st.expander("About this model"):
        about(f"{checkpoint.name} ({description})")
        for note in notes:
            st.caption(f"Checkpoint note: {note}.")

    st.divider()
    st.caption(
        "Data: Food-101 (Bossard, Guillaumin and Van Gool, ECCV 2014). "
        "Model: torchvision GoogLeNet, fine-tuned. Not a nutrition or allergen tool."
    )


if __name__ == "__main__":
    main()
