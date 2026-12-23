# Bird Identifier

![Bird Identifier naming a Painted Bunting from a photo](docs/app.jpg)

Give it a photo of a North American bird and it tells you what it most likely is, how confident it is, and what else it could be. I trained the model, built the API and the web app around it, and put it online.

**Try it: <https://bird-identifier-zeta.vercel.app/>**

You don't need your own photo, there are five sample birds under the upload box. It runs on a free server, so one answer takes around 25 seconds, and longer if the server was asleep.

## Results

I tested the full-precision model on the 24,633 photos in the NABirds test set, which it never trained on.

| Metric | Full-precision model |
| --- | ---: |
| Right on the first guess (top-1) | 89.00% |
| Right within five guesses (top-5) | 98.78% |
| Macro-F1 | 0.869 |
| Average accuracy per category | 0.867 |

**The live app runs a smaller INT8 version of this model, and I haven't measured its accuracy yet.** The full-size model doesn't fit in the free server's memory. `scripts/measure_int8.py` runs both on the same test photos and will fill this gap.

| Version | Size | Typical time per photo |
| --- | ---: | ---: |
| PyTorch | 336.7 MB | 198 ms |
| ONNX, full precision | 336.9 MB | 145 ms |
| ONNX, INT8 (live) | 85.6 MB | 503 ms |

Those times are from my desktop's CPU. INT8 is about 4 times smaller but slower. On the free server, the five sample photos took 22 to 26 seconds each.

The numbers come from [`nabirds_test_metrics.json`](results/nabirds_test_metrics.json), [`optimization_benchmark.md`](results/optimization_benchmark.md) and [`live_samples.md`](results/live_samples.md).

### What the 555 means

The model picks from 555 visual categories, which cover about 400 species. Many birds look different by sex, age or season, so NABirds splits them up. An adult male Northern Cardinal is one category, and females and young ones are another.

## How it works

1. I fine-tuned ConvNeXt-V2-Base (88.3 million parameters, pretrained on ImageNet-22k) on NABirds for 30 epochs. That took about 3.3 hours on an RTX 3060.
2. I exported it to ONNX and made the INT8 version, so the server doesn't need PyTorch.
3. The web app (React and TypeScript, on Vercel) shrinks your photo and sends it to the API (FastAPI, on Render).
4. The API resizes and crops the photo, runs the model and sends back the top five.
5. The app looks up the winner on Wikipedia and Wikidata for a summary and its conservation status.

## Run it

You need Docker and Node. The INT8 model is already in the repo.

```bash
# the API, on port 8000
docker build -t bird-api .
docker run -p 8000:8000 bird-api

# the web app, in a second terminal, on port 5173
cd frontend
npm install
npm run dev
```

To train it yourself you need the NABirds data and an NVIDIA GPU. The commands are in [`results/RESULTS.md`](results/RESULTS.md).

To measure the INT8 model, with the data and both models in place:

```bash
python scripts/measure_int8.py              # 2,000 random test photos
python scripts/measure_int8.py --limit 0    # all 24,633, takes hours
```

More detail: [project report](docs/PROJECT_REPORT.md), [API](docs/API.md), [deployment](docs/DEPLOY.md).

## Honest limits

- The live model's accuracy is unmeasured, see above.
- The confidence is the model's raw score. On the test set the full-precision model was under-confident: it averaged 75.6% confidence and was right 89.0% of the time. I worked out a correction that cut the calibration error from 0.134 to 0.037, but I fitted it on the full-precision model, so the live app doesn't use it. The INT8 model needs its own.
- Look-alikes still trip it up. It called 28 female Greater Scaups female Lesser Scaups, and it mixes up Greater and Lesser Yellowlegs.
- Rare categories are weak. White-winged Dark-eyed Junco had 3 training photos and scored 0%.
- It only knows the birds in NABirds. Show it anything else and it still picks one of them, hopefully with the low confidence warning.
- I haven't tested it on my own wildlife photos yet.

## Credits

- **Training data:** [NABirds](https://dl.allaboutbirds.org/nabirds). Data provided by the Cornell Lab of Ornithology, with thanks to photographers and contributors of crowdsourced data at AllAboutBirds.org/Labs. This material is based upon work supported by the National Science Foundation under Grant No. 1010818.
- **NABirds terms:** the data is for non-commercial research only. It can't be passed on or used to make products without written permission from the Cornell Lab, so get the data from them. Read the [full terms](https://dl.allaboutbirds.org/merlin---computer-vision--terms-of-use) before you use the data or the model.
- **Paper:** Van Horn et al., [Building a bird recognition app and large scale dataset with citizen scientists](https://openaccess.thecvf.com/content_cvpr_2015/papers/Horn_Building_a_Bird_2015_CVPR_paper.pdf), CVPR 2015.
- **Base model:** ConvNeXt-V2 through [timm](https://github.com/huggingface/pytorch-image-models).
- **Sample photos:** US Fish and Wildlife Service, public domain. Each one is listed with its source in [CREDITS.md](frontend/public/samples/CREDITS.md).
- **Species info:** Wikipedia and Wikidata.
