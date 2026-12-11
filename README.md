# Food-101 food classifier

A single-file Streamlit app. Upload a photo of one dish and it picks its best guess out of
101 food classes, showing the top prediction with its confidence and the top five with
probabilities.

The whole thing is one Python file and one process: the model loads in the app, there is no
API, no second server, nothing to run in parallel. That is what Streamlit Community Cloud
can host.

**It is a demo, not a nutrition or allergen tool.** Details under [Limits](#limits).

## What the model is

- `torchvision.models.googlenet`, ImageNet weights loaded at train time
  (`GoogLeNet_Weights.IMAGENET1K_V1`), `fc` replaced with `Linear(1024, 101)`.
- The checkpoint is a plain state_dict: 364 tensors, `fc.weight` is `[101, 1024]`, about
  48 MB. The notebook kept torchvision's default `aux_logits=True`, so the file also
  carries the two auxiliary heads (`aux1.*`, `aux2.*`, 20 tensors). They are only used
  while training; the app builds the same model so they load cleanly, and it accepts a
  checkpoint without them too.
- The notebook's recipe, in two stages:
  1. Every parameter frozen, the new head only, 5 epochs, Adam, lr 1e-3.
  2. `inception5a`, `inception5b` and `fc` unfrozen at lr 1e-4, 4 epochs.
  Cross-entropy, mixed precision, batch 64 for training and 128 for evaluation, the
  BatchNorm layers of the frozen blocks held in eval mode so their statistics do not
  drift, and the best epoch picked on a validation split.
- Inference pipeline: shorter side to 256, centre crop to 224, `ToTensor`, ImageNet
  normalisation. That is the notebook's eval transform, step for step, so a photo goes
  through exactly what a Food-101 test image went through. Resize-then-crop handles any
  aspect ratio, so there is no separate crop step for phone photos.
- GoogLeNet returns `(main, aux1, aux2)` while it is in training mode and a single tensor
  in eval. The app takes the main logits when it sees a tuple.

## What it was trained on, and how well it does

- Dataset: **Food-101** (Bossard, Guillaumin and Van Gool, ECCV 2014,
  https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/). 101 categories, 101,000
  photos: 750 training and 250 test images per class, all rescaled to a maximum side of
  512 px. The official split is therefore 75,750 train / 25,250 test.
- **The run behind these numbers.** The notebook version that produced the checkpoint
  reads the Kaggle copy of the dataset and builds its splits from `meta/train.txt` and
  `meta/test.txt`: it holds back 10% of the training images (7,575) as a validation split,
  trains on 68,175, and scores the 25,250-image test split **once** at the end. Nothing is
  chosen on the test set.
- **Measured result:** top-1 **70.11%**, top-5 **90.46%** on the 25,250 test images.
- An earlier Colab run of the same notebook reported 70.17% on the same 25,250 images,
  but that figure was the best of nine epochs picked on them, so it was optimistic. The
  70.11% above is the number to quote: same model, honest protocol.
- **Where that sits.**

  | method | top-1 | top-5 | evaluated on | source |
  | --- | --- | --- | --- | --- |
  | AlexNet-style CNN, trained from scratch, 450k iterations | 56.40% | – | official test set | [Bossard et al., ECCV 2014](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/static/bossard_eccv14_food-101.pdf), Table 2 |
  | GoogLeNet, ImageNet pretrained, fine-tuned, 10,000 iterations | 70.2% | 91.0% | official test set | [Liu et al., DeepFood, 2016](https://arxiv.org/abs/1606.05675), Table 4 |
  | GoogLeNet, same recipe, up to 300,000 iterations | 77.4% | 93.7% | official test set | same table |
  | this app | 70.11% | 90.46% | official test set (25,250) | measured on this checkpoint |

  So this run sits exactly where a pretrained GoogLeNet sits after a short fine-tune, at
  the same level DeepFood reports after 10,000 iterations, and about seven points below
  what the same architecture reaches when it is trained for 30 times longer. The gap is
  training length, not architecture.

- **Re-measuring.** The app quotes the numbers above and does not score the file in
  `models/` itself. If you retrain, score the new checkpoint over the full 25,250-image
  test split with the app's own pipeline (`prepare_image` then `EVAL_TRANSFORM`, batch it,
  count top-1 and top-5), then update `METRICS` in `app.py` and this README. If a fresh
  measurement disagrees with 70.11%, the new number is the true one.

## Run it locally

```bash
cd food101-streamlit
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

It opens on http://localhost:8501. The first run takes a minute: torch is a large download,
and the checkpoint is about 48 MB.

## Put the weights in `models/`

The app looks for `*.pth` (or `*.pt`) inside `models/` next to `app.py`, and uses the most
recently modified one. Drop the file in and reload the page. This zip ships with `models/`
empty, so the page shows the "No checkpoint found" message until you add your file.

Three shapes are accepted, detected automatically:

1. A plain `state_dict`, which is what `torch.save(model.state_dict(), path)` writes and
   what `export_weights_cell.py` produces.
2. A small wrapper dict such as `{"model_state_dict": ...}`, and keys carrying a leading
   `module.` from `nn.DataParallel`. Both are unwrapped.
3. A whole pickled model, from `torch.save(model, path)`. The app uses it directly; it needs
   the same torchvision version family to unpickle.

A checkpoint saved with `aux_logits=False` is fine: the app notices the auxiliary-head keys
are absent and says so in the About panel instead of failing. Anything else, a corrupt file,
an unzipped checkpoint, a 1000-class head or a different backbone, produces a plain message
in the app instead of a traceback.

**Never unzip a `.pth`.** It looks like a zip, because it is one, but torch needs the layout
intact. If you already unzipped one, you get a folder holding `data.pkl` and a `data/`
directory. Put that folder back together with:

```bash
python fix_unzipped_checkpoint.py models/<the unzipped folder>
```

That writes `models/<folder name>.pth`, a file torch can load again. The app also spots an
unzipped folder in `models/` and says so on the page.

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repo. Commit `models/googlenet_food101_best.pth` too: at
   about 48 MB it is under GitHub's 100 MB per-file limit, so no Git LFS is needed. Do not
   deploy before the weights are in the repo: the app would start and show the "No
   checkpoint found" message.
2. Go to https://share.streamlit.io, click **New app**, pick the repo and branch, and set
   **Main file path** to `app.py`.
3. Deploy. No secrets, no API keys, no environment variables.
4. The first build takes a few minutes (installing CPU torch is the slow part). After that it
   starts in seconds.

`requirements.txt` points pip at the CPU-only torch wheel index, so the build does not pull
in the ~2 GB of CUDA libraries the default PyPI wheel brings. It also means inference runs on
the CPU: one image takes well under a second, so the free tier is enough.

## Files and where they go

| File | Path in the repo | What it is |
| --- | --- | --- |
| `app.py` | `app.py` (repo root) | The whole app: model build, checkpoint loading, UI. |
| `requirements.txt` | `requirements.txt` | Pinned packages for Community Cloud. |
| `README.md` | `README.md` | This file. |
| `googlenet_food101_best.pth` | `models/googlenet_food101_best.pth` | The trained weights, about 48 MB. Not in this zip; put your own file here. |
| `export_weights_cell.py` | not needed at runtime | The cell to paste into the notebook to save the state_dict. |
| `fix_unzipped_checkpoint.py` | `fix_unzipped_checkpoint.py` | Not used at runtime. Rebuilds a `.pth` from an unzipped checkpoint folder. |
| `.gitignore` | `.gitignore` | Python and venv noise. |
| `models/.gitkeep` | `models/.gitkeep` | Keeps the empty `models/` folder in git until the weights land. |

The app resolves `models/` relative to `app.py`, so the two must stay next to each other.

## Limits

- **One photo in three is wrong.** 70.11% top-1 on the test set means roughly three photos
  in ten get the wrong first guess. The top five are better (90.46%) but a top-5 hit is not
  a prediction you can act on.
- **The close classes are where it fails.** Steak, filet mignon and prime rib; dumplings and
  gyoza; ravioli and tortellini; pancakes and waffles; apple pie and carrot cake. Fine
  distinctions in one cuisine are exactly what 70% accuracy cannot do.
- **It classifies one dish filling the frame.** There is no detection step: a table with
  several plates, a photo where the food is small, or a heavily styled shot all get one
  label for the whole image.
- **Not a nutrition, calorie or allergen tool.** Food-101 has no nutrition data, and a
  predicted dish is not a verified ingredient list. Never use it for allergies.
- **101 classes only, and Western-leaning.** The dataset was gathered from food-sharing
  websites in 2014, so it skews to European and North American restaurant dishes. A dish
  that is not one of the 101 classes still gets a confident label from them.
- **The training images were deliberately not cleaned.** The dataset's own page says the
  training images still contain noise, mostly intense colours and "sometimes wrong labels".
  Some of the ceiling on this model is in the data.
- **512 px source images.** Food-101 was rescaled to a maximum side of 512 px, so the model
  never saw more detail than that during training.

## Data and licence

- **Food-101** comes from ETH Zurich's Computer Vision Lab: Bossard, Guillaumin and Van Gool,
  *Food-101 – Mining Discriminative Components with Random Forests*, ECCV 2014.
  Dataset page: https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/. Cite it as:

  > Bossard, L., Guillaumin, M. & Van Gool, L. Food-101 – Mining Discriminative Components
  > with Random Forests. European Conference on Computer Vision (2014).

- The images were collected from food-sharing websites, so the copyright stays with their
  original owners. The dataset page states no licence of its own; treat reuse beyond
  research and teaching as something to check against the page and the paper first.
- The starting weights are torchvision's GoogLeNet, BSD-3-Clause. The fine-tuned weights are
  yours.

## If something goes wrong

- **"No checkpoint found in `models/`"**: the folder is empty, or the file is not a
  `.pth`/`.pt`. Drop the file in and reload.
- **"is an unzipped checkpoint"**: you unzipped the `.pth`. Run
  `python fix_unzipped_checkpoint.py models/<folder>`.
- **"This checkpoint outputs N classes"**: the head is not the 101-class head. If it says
  1000, the file was saved before `model.fc` was replaced.
- **"The head expects N features"**: the file is a different backbone, not GoogLeNet (its
  pooled output is 1024).
- **"does not fit the GoogLeNet architecture"**: usually a state_dict from a different
  backbone, or one saved mid-training with a wrapper. The message names the first mismatched
  key.
- **First page load is slow**: the container is installing torch on a cold start.
