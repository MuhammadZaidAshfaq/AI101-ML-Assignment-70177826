# Flickr8k. The Kaggle copy (adityajn105/flickr8k) needs an API token, so this pulls the
# same dataset from a Hugging Face mirror, which needs no credentials and unpacks into
# exactly the layout the cells below expect: data/Images/*.jpg and data/captions.txt.
# With a kaggle.json to hand the original source is equivalent:
#   !kaggle datasets download -d adityajn105/flickr8k --unzip -p data/
import shutil, zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO = "shivangibithel/Flickr8k"
DATA = Path("data"); DATA.mkdir(exist_ok=True)
if not (DATA / "captions.txt").exists():
    shutil.copy(hf_hub_download(REPO, "captions.txt", repo_type="dataset"),
                DATA / "captions.txt")
if not (DATA / "Images").exists():
    with zipfile.ZipFile(hf_hub_download(REPO, "Images.zip", repo_type="dataset")) as z:
        z.extractall(DATA)                     # the archive carries a top-level Images/
    if not (DATA / "Images").exists():         # unless a mirror flattened it
        (DATA / "Images").mkdir()
        for f in list(DATA.glob("*.jpg")):
            f.rename(DATA / "Images" / f.name)
n_img = len(list((DATA / "Images").glob("*.jpg")))
n_cap = sum(1 for _ in (DATA / "captions.txt").open()) - 1
print(f"{n_img} images, {n_cap} captions")     # Flickr8k is 8,091 and 40,455
assert n_img > 8000 and n_cap > 40000, "download looks incomplete"
