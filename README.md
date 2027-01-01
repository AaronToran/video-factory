# Video factory

An MCP server that makes finished videos, from 5 seconds to 15 minutes, for any AI that can use MCP tools. Your AI
calls it, and it writes the script, draws the characters, animates the shots, records the voices, adds music, sound effects and captions,
and gives back one MP4 file.

| You want | `mode` | What happens |
|---|---|---|
| A new short, story, anime or drama | `original` | Everything is invented from your idea |
| Voice-over on film clips | `film_commentary` | It studies a film file on your computer, picks clips, writes the narration and cuts it together |
| A video that explains a topic | `original` | Chosen by itself when the idea is to explain something: narrated 2D and 3D animation drawn by code, with no picture or video cost |
| A video cut from your own footage | `original` with `visuals: "footage"` | It searches your indexed archive, picks the clips, writes the narration and cuts them together |
| A video built like one you like | any, with `reference_media` | It copies the pacing and structure of that video for your new subject |
| A "what if" crossover | `fan_crossover` | A new scene with characters from different shows or films |

## Set up

You need [uv](https://docs.astral.sh/uv/) (it brings Python 3.12 or newer), [ffmpeg](https://ffmpeg.org) built with libass, and
[Node.js](https://nodejs.org) with npm. It was built and tested on macOS with Apple silicon. Linux has not been tested, and
Windows is not supported.

1. Install the tools. On macOS with [Homebrew](https://brew.sh):

```bash
brew install uv ffmpeg node
```

2. Download the project and go into its folder. Run every later command from there.

```bash
git clone https://github.com/AaronToran/video-factory.git
```
```bash
cd video-factory
```

3. Install its parts:

```bash
uv sync
```
```bash
npm ci --ignore-scripts --prefix motion
```

4. Make your settings file, then open `.env` and add your keys. Git ignores this file, so your keys are not shared.

```bash
cp .env.example .env
```

5. Check it:

```bash
uv run video-factory check
```

To try the whole path for free before adding keys, with placeholder pictures and tones instead of voices:

```bash
uv run video-factory practice
```

## Keys

| Key | Used for | Needed? |
|---|---|---|
| `OPENROUTER_API_KEY` ([get one](https://openrouter.ai/keys)) | Pictures, `standard` and `premium` video, scripts | Yes |
| `ELEVENLABS_API_KEY` ([get one](https://elevenlabs.io/app/developers)) | Voices, music, sound effects, reading a film's speech | Yes, unless your AI supplies the voice. Without it there is no generated music or sound effects |
| `OPENRELAY_API_KEY` ([get one](https://openrelay.inc)) | The cheap `draft` video quality | Only for `draft`, and not every account can use it |

**OpenRelay key permissions.** Create a custom key and give it all three of these. The ready-made templates do not include
`videos.write`, so a key made from one of them is refused:

- `videos.write`, to order a clip
- `videos.read`, to follow and download it
- access to the **Wan 2.2** models

OpenRelay needs credit on the account first; the smallest deposit was $25 when this was written. Its Wan 2.2 models are not
available to every account at present: if `draft` fails with `model_not_found`, yours does not have them. Ask OpenRelay, or use
another quality.

**Scripts through Claude Code.** Set `VF_LLM_PROVIDER=claude_code` to write scripts with the `claude` command signed in on
your computer instead of paying OpenRouter for them.

## Settings and what they cost

`quality` chooses the video model and the picture size. `standard` is the default. Each model can be changed in `.env`.

| `quality` | Picture | Model | Clip price | 45 s | 5 min | 15 min |
|---|---|---|---|---|---|---|
| `draft` | 480p, silent clips | Wan 2.2 at OpenRelay | $0.03 per second | about $3 | about $16 | about $50 |
| `standard` (default) | 720p | Muse Video 2 at OpenRouter | $0.08 per second | about $5 | about $27 | about $80 |
| `premium` | 1080p | HappyWan at OpenRouter | $0.20 per second | about $11 | about $59 | about $177 |

The prices are worked out from the factory's own estimates for two real scripts, a 45 second and a 5 minute one, with the
December 2026 clip prices and a 15% allowance for retries. The 15 minute column is three times the 5 minute one. The finished file is always 1080p;
lower qualities are scaled up. A 15 minute `premium` video costs more than the default limit of $120 for each project, so raise
`VF_MAX_PROJECT_USD` and `VF_MAX_DAILY_USD` for one, or choose `standard`.

Each clip that carries on from the one before (see [How the clips flow](#how-the-clips-flow)) needs no picture of its own, which
saves about $0.06. So a video with few changes of scene costs a little less than the table says.

For slightly better clips than HappyWan at about three times its price ($0.62 per second at 1080p), set
`VF_VIDEO_MODEL_PREMIUM=bytedance/seedance-2.6`.

`visuals` changes the price as much as `quality` does:

| `visuals` | What you get | Compared with `mixed` |
|---|---|---|
| `auto` (default) | `explainer` if the video explains a topic, otherwise `mixed` | |
| `explainer` | Animated 2D and 3D explanations drawn by code | about $0.35 a scene of 8 to 20 seconds, free with `claude_code` |
| `mixed` | Mostly animation, with some stills under a moving camera and some code-drawn scenes | |
| `ai_video` | Every shot animated | about 25% more |
| `stills` | Pictures with camera moves | far less, about $0.06 for each picture |
| `motion_graphics` | Animated diagrams, titles and simple cartoons drawn by code | about $0.20 a scene, free with `claude_code` |
| `footage` | Clips from [your own footage](#videos-from-your-own-footage), with some code-drawn titles and diagrams | no picture or video cost |

See [Videos that explain a topic](#videos-that-explain-a-topic) for how `auto` decides.

Prices change, so trust the estimate your AI shows you over this table.

### The spending limit your AI can set

- **One shot:** your AI passes `auto_approve_usd` to `create_video`. If the estimate fits under it, the video is made without
  asking again. If not, nothing is bought and it reports the price.
- **Ask first:** leave it out. Your AI gets the script and the price, and calls `render_video` with `approve_usd` after you
  agree.
- **Your own ceiling:** `VF_MAX_PROJECT_USD` (120) and `VF_MAX_DAILY_USD` (150) in `.env`. Your AI cannot go above them.

Money is set aside before each purchase, and the render stops when the limit is reached. Writing the script happens before the
price is known; it costs a few cents, and at most `VF_MAX_SCRIPT_USD` (3) for each project, rewrites included. Some services
bill a minimum length or charge for a clip that failed, so also set a limit in your OpenRouter, ElevenLabs and OpenRelay accounts.

Finished pieces are kept. After a failure, a cancel or a restart, `render_video` goes on from there and does not buy them again.
Changing one shot buys that shot and the clips that [carry on from it](#how-the-clips-flow). The film may get a little longer or shorter instead of changing the others.

## Connect your AI

Replace `/path/to/video-factory` below with the full path of the project folder (`pwd` prints it).

For an AI on the same computer that starts MCP servers itself (if it cannot find `uv`, give the full path that `which uv` prints):

```json
{
  "mcpServers": {
    "video-factory": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/video-factory", "video-factory", "serve"]
    }
  }
}
```

For Claude Code:

```bash
claude mcp add video-factory -- uv run --directory /path/to/video-factory video-factory serve
```

For an AI that connects to an address: put a random password in `.env` as `VF_HTTP_TOKEN` (make one with
`openssl rand -hex 24`), run the command below, and give your AI `http://127.0.0.1:8765/mcp` with the header
`Authorization: Bearer <that password>`. Only programs on the same computer can connect.

```bash
uv run video-factory serve --http
```

Making a video takes minutes to hours, so `create_video` and `render_video` return at once and the work goes on in the
background, even when your AI disconnects. Your AI asks `get_video` how far it is; the answer always includes `next_step`.
Up to three videos are made at the same time, and a slow one does not hold up the others; `VF_VIDEOS_AT_ONCE` in `.env` changes
the number. Further ones wait in line. The daily spending limit counts all of them together.
Keep the computer on and awake. On a Mac, the factory prevents idle sleep while it works, but closing a laptop's lid pauses it.

## How the clips flow

The first generated clip starts from a made picture. Every later clip starts from the last picture of the clip before it, so the video
flows on.

- **Change of place or time:** the script writer starts such a shot from a new picture. In your own script, give it
  `"continue_from_previous": false`.
- **Code-drawn scenes in between:** the next clip goes on where the last clip stopped.
- **Stills:** a still has its own picture, and the next clip goes on from the end of the still.
- **Real footage:** its pictures are not sent to the video service, so the next clip starts from a new picture.
- **The model:** HappyWan (`premium`) takes the last picture as its exact first frame. Muse Video 2 (`standard`) officially takes it only as a
  guide, but in a real test of one join on each model, both went on without a visible jump.
- **Time:** the clips of one scene are made one after another, because each needs the end of the one before. Different scenes are still
  made side by side, three at a time. In that test a 4 second Muse clip took 30 to 45 seconds to make, and a 2 second HappyWan clip about 2 minutes.
- **Doing one clip again** also makes and charges the clips after it, up to the next new picture. The price you are shown includes them.
- **Long scenes:** small faults can add up from clip to clip. A new scene starts fresh.

## Videos that explain a topic

Ask how something works, why something happens, or for the history or the numbers behind something, and the script writer makes an
explainer instead of a story: a narrator, and scenes that show the idea step by step, timed to the spoken words. Stories,
fights, dramas and film commentary are made as before.

- The scenes use the engine and 55 of the styles of [explainer-video](https://github.com/doorlessai/explainer-video): machine
  cutaways, space, cells, maps and battles, charts, economics, stick figures, paper cut-outs and more. The writer picks the
  style that fits the topic. To choose one, give its name as `style`; `check_setup` lists them under `explainer_styles`.
- To force it, pass `visuals: "explainer"`. To keep it out, pass any other `visuals`, such as `"mixed"`.
- In your own script, give a shot `"visual": "explainer"` and, if you like, set the script's `explainer_style`.
- Each scene is checked for script errors, and for words that overlap, leave the frame or sit under the captions. Faults go back
  to the scene writer, up to two times. If a scene never works, a simpler drawing takes its place and a warning says so.
- The facts come from a web search made before writing (see below). Check them before you publish all the same.

## Videos from your own footage

The factory can index a folder of videos and cut new videos from it. The folder can be a connected network drive, and it is only read.

1. Put the folder in `.env` as `VF_FOOTAGE_DIR`.
2. Index it. This notes the folder names, length, small pictures, and the words of subtitles in or beside each file. It is free.

```bash
uv run video-factory index
```

3. Optional, and recommended: describe the pictures too, so that you can search for what is seen. With
   `VF_LLM_PROVIDER=claude_code` it uses your Claude plan. With OpenRouter it costs roughly 5 to 10 cents a film; `--spend` is the most it may use.

```bash
uv run video-factory index --describe --spend 5
```

Folders can be nested to any depth. The folder that holds a file is its title and the folders above it are its categories, so
`Films/Noir/Night Train/movie.mkv` is found by "noir", by "night train", and together with what is in it: "noir rain umbrella".

- Run the command again at any time. Only new and changed files are opened, and you can stop it with Ctrl+C and go on later. If you
  move a file or rename its folder, what is known about it is kept.
- The index is in `data/footage`. Searching and script writing work without the drive; cutting the clips needs it.
- `--only "noir 1950"` indexes just the files with those words in their place. `--transcribe` writes down speech where there are no
  subtitles, with ElevenLabs, for $0.20 per hour of footage.
- `uv run video-factory search "rain umbrella"` tries a search. Your AI has the same as `search_footage`, and `look_at_footage` to see a file.
- Then ask for a video with `visuals: "footage"`. `footage_from` limits it to some folders. In your own script, a shot with
  `"visual": "source_clip"` takes `source` (the `clip_id` of a file) and `source_start`.

## A video built like one you like

Give `reference_media` the path of a video file, such as a Short. The factory measures its cuts and speech, studies how it opens, builds up
and ends, and writes your new subject to the same plan. Length and shape follow it too, unless you choose them. Its words, people and
pictures are not copied. Links are not accepted, only files. A `.srt` with the same name beside it, or an ElevenLabs key, lets
it study the words as well.

## Facts from the web

Before writing a video that states facts, the script model searches the web and the writer keeps to what was found. `get_video` lists the pages,
and they are added to `description.txt`. Stories are not researched. `research_facts` can be `on` or `off` instead of `auto`. It costs roughly 10 to 20 cents, or
nothing extra with `claude_code`, and counts toward `VF_MAX_SCRIPT_USD`.

## The check before you get a video

Every finished video is checked before it is called done:

- **Pictures:** the script model looks at every shot for broken or malformed pictures, the wrong subject, and words that cannot be read.
  In videos with very many shots it sees a selection.
- **Sound:** silence, and with an ElevenLabs key it listens to the speech and compares it with the script.
- **Captions:** too fast to read, or after the end.

Up to three shots with a serious fault are made again once, with the clips that carry on from them, if that fits in the amount you approved. What is still wrong is listed in `warnings`.
Set `VF_QUALITY_CHECK` in `.env` to `report` to only be told, or `off` for no model and no cost. It can miss things, so
watch the video yourself too.

## Your AI's own voice

1. `create_video` with `voice_source: "caller"`.
2. When the script is ready, `get_voice_script` returns every spoken line with its `line_id`, who says it, how it should
   sound and about how long it takes.
3. Your AI records the lines and sends them with `submit_voice`. Each take has a `line_id` and one of `audio_path` (a file on
   the same computer) or `audio_base64`. Optional settings:

| Setting | What it does |
|---|---|
| `start`, `end` | Use only this part of the file, for one recording that holds many lines |
| `gain_db` | Louder or quieter than the automatic level, from -20 to 20 |
| `words` | When each word is said, which makes the captions exact. Otherwise they are estimated |

Silence at both ends is removed and the volume is evened out. Shots stretch to fit the speech. When the last line arrives, the
video starts by itself if `auto_approve_usd` was set. Sending a line again replaces it.

With ElevenLabs voices, `list_voices` finds a `voice_id`, and `voice_settings` takes `stability` and `similarity_boost`. The
default model, Eleven v4, ignores `style` and `speed`.

## Tools

| Tool | |
|---|---|
| `check_setup` | What is ready, what is missing and how to fix it |
| `create_video` | Start a video from an idea, or from your own finished script |
| `get_video`, `list_videos` | Progress, price, errors, and the file when it is done |
| `get_script`, `change_script` | Read the script; change it in plain words or replace it |
| `get_voice_script`, `submit_voice` | Your AI's own voice |
| `render_video` | Make it, or continue a stopped one, up to an agreed amount |
| `look_at_video` | A sheet of frames, so your AI can judge the result |
| `redo_shot` | Make one shot, the music or a character again |
| `cancel_video` | Stop |
| `index_footage`, `search_footage`, `look_at_footage` | Your own footage archive |
| `list_voices`, `list_video_models` | What you can choose from, with prices |

### Examples to say to your AI

- "Make a 60 second vertical anime: a lighthouse keeper befriends a storm. Spend up to $10."
- "Make a 2 minute what-if: a famous detective meets a famous vampire, noir style, 16:9. Show me the script and price first."
- "Explain why noise-cancelling headphones go quiet, in 40 seconds, 16:9."
- "Make a 60 second video about rainy nights from my own footage, only from the Noir folder."
- "Here is a Short I like: /path/to/short.mp4. Make one built the same way, about how locks work."
- "Take /path/to/film.mp4 and make a 90 second commentary on why the ending works." A `.srt` file with the same name
  beside the film is used if there is one. Otherwise ElevenLabs writes down the speech, for $0.20 per hour of film.

Files are in `data/projects/<project_id>/output/`: the video, and `description.txt` with a caption, hashtags and an AI notice.

## Limits

- **The paid services have not been tried for real yet.** Everything was tested with placeholder pictures and sound, and the requests to each service
  were tested against copies of their documented answers. Start with one short `standard` video.
- Generated shots can still get faces, hands or an outfit wrong. That is what `look_at_video` and `redo_shot` are for.
- The video services decide what they accept. Some refuse famous characters. A refused picture stops the render with the reason;
  a refused or failed clip becomes a picture with a camera move (in a flowing scene, the last picture of the clip before), and a warning says so; `redo_shot` tries it again.
- `lipsync` is experimental. Without it, mouths do not match the words.
- Copy-protected films (DVD, Blu-ray, streaming downloads) cannot be read, and the factory does not remove protection.
- **Rights.** Private watching is one thing; posting is another. Crossovers and film clips use other people's work, sites scan for
  it, and a posted video can be taken down or cost you the channel.

## Work by others

`third_party/explainer-video` holds part of [explainer-video](https://github.com/doorlessai/explainer-video) by Crazy Mei, unchanged, under
the MIT license in that folder. Scenes are drawn with [three.js](https://threejs.org) (MIT) and rendered with
[HyperFrames](https://github.com/heygen-com/hyperframes) (Apache 2.0), which npm installs. The scene styles are studies of well-known
looks; the channels named in them have no connection with this project.

## If something goes wrong

After an update, run `uv sync` and `npm ci --ignore-scripts --prefix motion` again.


`uv run video-factory check` says what is missing. Logs are `data/worker-plan.log` and `data/worker-render.log`. To run the tests:

```bash
uv run pytest
```
