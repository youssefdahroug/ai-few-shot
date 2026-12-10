# Few-shot character recognition on Omniglot

A prototypical network that names handwritten characters it has never seen, from a single
example of each one. Trained on 800 characters, scored on 659 characters from 20 alphabets
that appear nowhere in training.

![demo](demo.png)

## Results

5-way episodes, 15 query images per class, 400 episodes per setting (300 for 20-way).
Test characters only; no test class was ever used for training or model selection.

| setting | chance | raw pixels | supervised CNN | protoNet | gain vs pixels |
|---|---|---|---|---|---|
| 5-way 1-shot | 20.0% | 46.0% | 95.2% | **96.5%** | +50.5 pts |
| 5-way 5-shot | 20.0% | 71.3% | 98.7% | **99.1%** | +27.8 pts |
| 20-way 1-shot | 5.0% | 25.7% | 86.1% | **89.7%** | +63.9 pts |

95% CI on the protoNet numbers: ±0.4, ±0.1 and ±0.4 points.

Every method is scored on the same episodes:

- **chance** - guess one of the classes.
- **raw pixels** - average the 28x28 pixel vectors of each class and take the nearest class mean.
- **supervised CNN** - the same 4-block CNN trained as an ordinary 800-way classifier (77.4%
  training accuracy), then its 64-d penultimate features used as an embedding for the same
  prototype rule.
- **protoNet** - the same architecture trained episodically instead.

The gap between the two CNN rows is the part episodic training buys: about 1.3 points at
1-shot over features learned by plain classification. The large gap for both over raw pixels
is the representation itself.

## How it works

1. Embed every support image with a 4-block CNN (32-64-64-64 channels, batch norm, max pool).
2. Average the embeddings of each class into one prototype vector.
3. Embed each query image and assign the nearest prototype in Euclidean distance.

Training samples a fresh 10-way task every step: 1 to 5 support images per class, 8 queries,
random 2-pixel translations as augmentation. 1,200 steps, Adam at 1e-3, one CPU core.

## Data

[Omniglot](https://github.com/brendenlake/omniglot): 1,623 handwritten characters from 50
alphabets, 20 drawings each. The official `images_background` (964 characters) and
`images_evaluation` (659 characters) split is kept. Images are resized to 28x28 grayscale.

```bash
mkdir -p data && cd data
curl -LO https://github.com/brendenlake/omniglot/raw/master/python/images_background.zip
curl -LO https://github.com/brendenlake/omniglot/raw/master/python/images_evaluation.zip
unzip -q images_background.zip && unzip -q images_evaluation.zip
```

`src/data.py` caches both splits to `cache/*.npz` on first use.

## Run it

```bash
pip install -r requirements.txt
python src/data.py                         # build the cache
python src/train_protonet.py --steps 1200  # episodic training  (~9 min on 1 CPU core)
python src/train_supervised.py --epochs 5  # baseline classifier (~80 s)
python src/evaluate.py --episodes 400      # both 5-way settings
python src/evaluate.py --episodes 300 --n-way 20 --k 1 --out results_20way.json
python src/predict.py --seed 7             # one episode, printed
```

## Files

```
src/data.py              Omniglot loading and 28x28 caching
src/episodes.py          N-way K-shot episode sampler
src/model.py             embedding CNN, prototypes, prototype logits
src/train_protonet.py    episodic training
src/train_supervised.py  baseline 800-way classifier
src/evaluate.py          fixed-episode evaluation of all four methods
src/predict.py           run one episode and print the calls
make_demo.py             renders demo.png from the results files
results_5way.json        measured numbers
results_20way.json       measured numbers
```

## Notes

- Omniglot is easy as few-shot benchmarks go: the characters are clean, centred and
  high-contrast. These numbers say the method works on this data, not that it transfers to
  photographs.
- The embedding is trained on characters only. Nothing about the test alphabets, not even
  their number, is used before evaluation.
- 1,200 steps is small. The curve was still improving slowly at the end.
