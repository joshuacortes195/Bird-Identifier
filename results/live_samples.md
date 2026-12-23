# The sample photos on the live app

One request per photo to the live API on 2026-12-23, using the exact files in `frontend/public/samples`. The model name it reported was `model.int8`. This is a check that the samples work. Five photos say nothing about accuracy.

| Photo | First answer | Confidence | Low confidence warning | Model time |
| --- | --- | ---: | --- | ---: |
| Painted Bunting | Painted Bunting (Adult Male) | 81.5% | no | 21.6 s |
| Northern Cardinal | Northern Cardinal (Adult Male) | 85.3% | no | 24.6 s |
| Bald Eagle | Bald Eagle (Adult, subadult) | 77.7% | no | 25.6 s |
| Cedar Waxwing | Cedar Waxwing | 74.3% | no | 22.9 s |
| Great Blue Heron | Great Blue Heron | 15.7% | yes | 22.1 s |

The Painted Bunting request came back with a 502 the first time, right after the other four, and worked on a second try.
