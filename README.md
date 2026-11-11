# Black Sheep video swarm

A team of AI agents that turns raw footage into a CapCut project: a reel with a hook, a body, an attention moment and a call to action, or a 5 to 10 second Story cut from one clip. An editor opens the project in CapCut, adds the final touch and exports.

It runs on the editing PC (Windows), because that is where the footage and CapCut are. GitHub holds the code and runs the tests.

```
offer -> footage -> strategy -> script -> cutting -> retention -> captions -> brand -> review
                                  ^                                               |
                                  +-------- sent back once if it fails -----------+

then: CapCut draft + edit sheet + (optional) preview video
later: performance agent learns from what each posted video brought
```

## The agents

| Agent | What it does | Uses Claude |
|---|---|---|
| Offer | Works out what this one video sells, to whom, and how the client counts what it brought | yes |
| Footage | Looks at stills from every clip and logs each usable moment with times, quality and energy | yes |
| Strategy | Picks the mode (sales, engagement, brand, news) and lays out the beats | yes |
| Script | Writes the edit on paper: three hooks to test, the shots in order, the words on screen | yes |
| Cutting | Builds the timeline, cuts silences out of speech, keeps every piece inside its clip and the edit inside the format's limit | no, plain code |
| Retention | Adds punch-ins, text pops and sound markers, then guarantees no shot sits still longer than the mode allows | yes, plus code |
| Captions | Places the hook line, labels, call to action and word-by-word speech captions inside the safe area | no, plain code |
| Brand | Applies the client's colours, font, logo and music | no, plain code |
| Review | Runs the automatic checks, then judges the hook and the offer. A failed edit goes back to the script agent once | yes, plus code |
| Performance | Reads what posted videos brought and writes guidance the next edits start from | yes |

## What every run gives you

For each edit, in `output/<client>/<date>_<format>_<mode>/<version>/`:

- **A CapCut draft.** Written straight into CapCut's project list when CapCut is installed on the same PC. A draft whose name starts with `CHECK` did not pass review.
- **`edit_sheet.md`.** One page for the editor: the cut shot by shot, the words on screen, the other hooks to test, what the review found, and a checklist to finish in CapCut. It is internal. It names the selling angle, so it never goes to a client.
- **`edit_plan.json`.** The whole edit as data.
- **`preview.mp4`** when you add `--preview`. A small rough video to check on a phone before opening CapCut. Text size is approximate and there is no music.

## Set it up on Windows

1. Install Python 3.12 from python.org. Tick **Add python.exe to PATH** in the installer.
2. Put this folder somewhere simple, for example `C:\BlackSheep\black-sheep-video-swarm`.
3. Open a terminal in the folder: in File Explorer click the address bar, type `cmd`, press Enter.
4. Install what it needs:
   ```
   python -m pip install -r requirements.txt
   ```
5. Copy `.env.example` to `.env` and paste your Claude API key into it. The key comes from the Claude Console (platform.claude.com). API use is paid per use there, separately from a Claude app subscription.
6. Check the setup:
   ```
   python -m swarm doctor
   ```
   It should end with `Ready.` and show CapCut's projects folder. If CapCut keeps its projects somewhere else, put that folder in `config/settings.yaml` under `capcut_drafts_dir`.

Speech captions are optional. To turn them on:
```
python -m pip install -r requirements-captions.txt
```
The first run then downloads a speech model once. Speech-to-text makes mistakes, more so in Lebanese Arabic, so read the captions in CapCut.

## Use it

Try it once without Claude. This costs nothing and proves the footage, the draft and the preview all work. The text comes out as placeholders:
```
python -m swarm make --client house-of-pizza --footage "D:\Shoots\HOP\2026-11-10" --offline --preview
```

A reel. The strategy agent picks the mode:
```
python -m swarm make --client house-of-pizza --footage "D:\Shoots\HOP\2026-11-10" --brief "New protein pizza. Push orders this week."
```

Three versions with three different hooks, to test which one holds people:
```
python -m swarm make --client house-of-pizza --footage "D:\Shoots\HOP\2026-11-10" --brief "New protein pizza" --variants 3
```

One edit for sales and one for engagement from the same footage:
```
python -m swarm make --client apero --footage "D:\Shoots\Apero" --mode sales,engagement
```

Stories. One clip each, 5 seconds by default, never more than 10. `--footage` can be a folder of clips or one finished video:
```
python -m swarm make --client apero --footage "D:\Shoots\Apero" --format story --count 3
python -m swarm make --client apero --footage "D:\Exports\apero-reel.mp4" --format story --seconds 8
```

Other commands:
```
python -m swarm modes      the formats and modes
python -m swarm clients    the client files
python -m swarm fonts      the CapCut fonts a client file can name
python -m swarm doctor     check the setup
```

Then open CapCut. If the new project is not in the list, close CapCut and open it again.

## Formats and modes

`config/modes.yaml` is the format library.

- **Formats** are the shape: `reel` (12 to 45 seconds) and `story` (3 to 10 seconds, one clip).
- **Modes** are the purpose: `sales`, `engagement`, `brand`, `news`. Each one says how its hook, body, attention moment and call to action should work, and how fast it cuts.

To add a mode, copy a block under `modes`, rename it and rewrite the lines. It works on the next run with `--mode your_name`. No code changes.

Every mode ends in a way to buy. That is the inside goal of the work. It is never written on screen as a promise.

## Client files

One file per client in `config/clients`. It holds the call to action, the confirmed facts, the words the client never says, and the brand look. To add a client, copy `_template.yaml`.

Five are filled in from the designer skills: `house-of-pizza`, `pirate-catch`, `apero`, `eat-smart`, `black-sheep`. Check each one before its first real run. Three things to know:

- `pirate-catch` has no confirmed way to order yet, so its call to action is a `[CONFIRM: ...]` placeholder and the review stops every Pirate Catch edit until you fill it in.
- `eat-smart` has an assumed call to action (booking by DM). Replace it with Cynthia's real booking detail.
- The `language` line in each file is how the words on screen get written. Change it if a client's audience reads Arabic better.

Logos go in `assets/logos` and are named in the client file. Sound effects go in `assets/sfx` (see the note in that folder).

## What the review will not let through

These checks are plain code and run on every edit, with or without Claude:

- A reel has a hook first, a body, an attention moment and a call to action last. A story is one clip.
- A story is never longer than 10 seconds. A reel stays inside its limits.
- No words that promise a result: guaranteed, 100%, risk-free and the like, in English and Arabic.
- None of the client's own banned words.
- Every number on screen is in the client file or in the brief. A price nobody confirmed blocks the edit.
- The call to action still carries the client's phone number, site or handle.
- No `[CONFIRM: ...]` or `[HOOK: ...]` placeholder is left on screen.
- Every line is short enough to read in the time it is on screen.

Claude then scores the hook and the offer out of 10. A hook under 6 goes back to the script agent once. The minimum is in `config/settings.yaml`.

## Teach it what sells

After a video is posted, record what it brought. The exact command is at the bottom of each edit sheet:
```
python -m swarm learn --client house-of-pizza --run "output\house-of-pizza\20261111-1010_reel_sales\A" --views 12000 --hold-3s 41 --messages 43 --orders 12
```

The numbers are typed in by hand for now. They are saved in `learnings/<client>.yaml`, ranked by what is closest to money (orders, then messages, then clicks), and the strategy and script agents read them before every new video for that client. With fewer than five videos the pattern is early and the agent says so.

## Put it on GitHub

Keep the repo **private**. The client files and the learning files hold client details and results.

1. Create an empty private repository on GitHub, for example `black-sheep-video-swarm`.
2. In the folder:
   ```
   git init
   git add .
   git commit -m "Black Sheep video swarm"
   git branch -M main
   git remote add origin https://github.com/elieazzi55-dev/black-sheep-video-swarm.git
   git push -u origin main
   ```

`.env` and `output/` are left out by `.gitignore`, so the API key and the footage never go up. On every push, GitHub runs the tests on Windows and Linux (`.github/workflows/tests.yml`). The tests need no API key.

## Settings

`config/settings.yaml`: the Claude model, how many stills the footage agent looks at, the review thresholds, speech-to-text, the canvas size and CapCut's folder. Every line is explained in the file.

Each run prints how many tokens it used. With the default model a reel should cost well under a dollar. That figure is an estimate from the size of the requests, not a measured bill, so check the first few runs in the Claude Console.

## Check these on the first real run

This was built and tested without CapCut and without a live Claude key: the tests use a stand-in for Claude, and the draft files were checked as data, not opened in the app. So look at three things the first time:

1. **The draft opens in CapCut** and the cut plays in order.
2. **The picture fills the frame.** Upright phone clips should fill it as they are. Sideways clips should be enlarged and cropped to fill it.
3. **The text is the right size and in the right place.** If all of it is too big or too small, change `text_scale` in the client file (1.2 is 20% bigger).

If any of the three is off, note which CapCut version you have and what you saw. Each one is a small fix in `swarm/exporters/capcut.py`.

## Limits you should know

- **CapCut has no official way to do this.** The draft is written with pycapcut, an open-source library whose authors list CapCut 8.2 and 9.5 for Windows as tested. A CapCut update can change the project format. If a draft stops opening, the edit sheet and the preview still hold the whole edit, and `pycapcut` is the part to update.
- **Export is manual.** Someone opens the draft and presses Export.
- **The footage agent sees stills, not video.** It reads about one frame every 1.5 seconds plus any transcript. It can miss a fast moment between two stills. More stills cost more: see `frames` in the settings.
- **Hard cuts only.** Transitions, effects, colour and music choice are left to the editor. Music and sound effects are added only when you provide the files.
- **Sideways footage is cropped to fill the screen.** The edit sheet warns when a clip is enlarged a lot. Check the framing.
- **Photos are not used yet.** Video files only.
- **Arabic next to a phone number** can show the number's groups in reverse order. The review adds a note when that can happen.

## Tests

```
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests make their own small videos with ffmpeg and use a stand-in for Claude that gives deliberately wrong answers (a clip that does not exist, a price nobody confirmed, a promise), to prove the code catches them.
