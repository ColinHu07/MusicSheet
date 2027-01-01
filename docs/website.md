# The public website

`scripts/melody_studio/public_site.py` is the upload page for anyone: no password, a song in, a sheet out. The page itself is cheap and always reachable. A graphics card is started for each song and paid for by the second. `cloud/modal_app.py` runs both on [Modal](https://modal.com). Another host needs its own version of that one file: a dictionary that outlives the process, and a function that starts a transcription.

## Putting it online

1. Make a Modal account. In its settings, set the spend limit, so that the site stops instead of sending a large bill.
2. `pip install modal`, then `modal setup` to sign in.
3. `modal serve cloud/modal_app.py` gives a temporary address that works until Ctrl+C. The first run builds the environment and downloads about 5 GB of models.
4. `modal deploy cloud/modal_app.py` is the launch. The address is `https://<account>--musicsheet-site.modal.run`. `modal app stop musicsheet` takes it down.

`MUSICSHEET_GPU` chooses the card (`L4` by default). The limits are at the top of `cloud/modal_app.py`: songs per day, songs per visitor per day, songs at once, and the longest a song may take.

By default the site uses only the models in this repository, and is less accurate than the full model (see [model status](model-status.md)). With `MUSICSHEET_PRIVATE_MODELS=1` the command also uploads `rhythm_sense` and `sheet_sense` from the local `checkpoints/`. Visitors cannot download them.

## What it keeps

The song is deleted as soon as its sheet is done or has failed, and the sheet after a day. Visitors are counted under a scrambled form of their address that changes every day. Song ids are the only key to a sheet.

## Licenses of the models it uses

Checked January 1, 2027. This is a reading of the published terms, not legal advice.

| Part | License of the code | License of the weights | Free site | Paid site or ads |
| --- | --- | --- | --- | --- |
| GAME 1.0.3 (notes) | MIT | Mirrors state CC BY-NC-SA 4.0 | Yes, with credit | No, unless its authors agree |
| ROSVOT (note starts) | MIT | Released with the MIT code, but trained only on M4Singer, which is CC BY-NC-SA 4.0 | Yes | Ask the authors |
| BS-RoFormer ep 317 by viperx (voice separation) | MIT | None stated by its author; some mirrors say MIT | Unclear, widely used | Ask, or replace it |
| RMVPE (pitch) | MIT (RVC) | The repository it is published in says MIT | Yes | Probably |
| Whisper large-v3, faster-whisper (words) | MIT | MIT | Yes | Yes |
| wav2vec2-xlsr-53-espeak-cv-ft (speech sounds) | Apache 2.0 | Apache 2.0 | Yes | Yes |

The syllable listener was trained on the outputs of GAME and ROSVOT, so replacing either means training it again.

## Checking an installation without a graphics card

`python cloud/fetch_models.py <folder>` prepares everything a transcription needs on Linux. Point `MUSICSHEET_BACKEND_ROOT` at the folder and the three `MUSICSHEET_*_PYTHON` variables at a Python 3.11 with `cloud/requirements.txt` installed. `MUSICSHEET_DEVICE=cpu` then runs it all on the processor, which is slow and only meant for checking.
