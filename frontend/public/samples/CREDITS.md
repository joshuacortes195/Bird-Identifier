# Sample photo credits

These are the photos under the upload box. All of them are US Fish and Wildlife Service photos, so they're US government works in the public domain. I checked the license on each file's page on 2026-12-23. I only shrank them to 800 px on the long side and saved them again as JPEG.

| File | Bird | Photo by | License | Source |
| --- | --- | --- | --- | --- |
| `painted-bunting.jpg` | Painted Bunting | Kenny Seals/USFWS | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:Painted_Bunting_(54571342529).jpg) |
| `northern-cardinal.jpg` | Northern Cardinal | Grayson Smith/USFWS | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:Northern_Cardinal_(48934798463).jpg) |
| `bald-eagle.jpg` | Bald Eagle | Courtney Celley/USFWS | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:Bald_eagle_(54208337446).jpg) |
| `cedar-waxwing.jpg` | Cedar Waxwing | Grayson Smith/USFWS | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:Cedar_Waxwing_(48935535257).jpg) |
| `great-blue-heron.jpg` | Great Blue Heron | Courtney Celley/USFWS | Public domain | [Commons page](https://commons.wikimedia.org/wiki/File:Great_Blue_Heron_(48522491912).jpg) |

None of these come from NABirds, the dataset the model was trained on.

## Swapping a photo

1. Put the new JPEG in this folder. About 800 px on the long side is plenty.
2. Change its entry in `frontend/src/samples.json` (file, name, credit, license, source). `note` is optional small text under the name.
3. Update the table above. `tests/test_samples.py` checks that the photos, the list and this table still match.
