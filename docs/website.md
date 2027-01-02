# The public website and download

MusicSheet is free and runs on each visitor's own computer. `website/` is the page people find: plain files with no build step, so a Vercel project only needs its root directory set to `website`. `download/` makes the download it offers.

## The download

`python download/build.py <folder>` packs `MusicSheet.zip` (about 6 MB). It holds our own code and models. The two models learned from published violin sheets are not in this repository, so copy them into `checkpoints/` first. "Start MusicSheet" then sets itself up on the visitor's computer, inside its own folder: uv, Python 3.11, the packages in `download/requirements.txt`, and about 6 GB of models from their own authors (`download/fetch_models.py` checks each file). After that it opens the upload page at a local address.

With an NVIDIA card it works as on a Studio computer. Without one, `MUSICSHEET_DEVICE=cpu` makes every step use the processor. One minute of music first took 13.5 minutes that way on a slow four-core server, and now takes 10. With longer separation windows and whole-number weights the separation takes 4.6 minutes instead of about 11, and the separated voice differs by less than -32 dB.

Before a launch: put `MusicSheet.zip` where anyone can download it, and give its address to the button in `website/index.html`. ROSVOT's models come from its authors' Google Drive, which refuses downloads when many people ask in one day. Its license allows a copy of our own, for example next to the zip.

Known gaps: the setup has only been tried on Linux without a graphics card, where a one-minute song went from the upload to the finished sheet. On a Mac, the packaged FFmpeg is built for Intel, so it needs Rosetta. The memory and disk figures on the page are estimates.

## Why not inside the browser

The best model needs about 6 GB of files, and Whisper large and the voice separation take minutes even on a graphics card. Phones cannot hold that. A browser version would need smaller models and would be less accurate, so it would be a separate project.

# The version on a rented graphics card (not in use)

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

# Licenses of the models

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
