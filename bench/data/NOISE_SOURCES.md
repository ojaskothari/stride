# Noise credits and licenses

The benchmark uses 126 noise recordings. The audio isn't stored in this repository:
`stride bench noise fetch` downloads it from the original sources, and every file used is listed in
[`manifests/noise.jsonl`](manifests/noise.jsonl). Recordings were converted to 16 kHz mono, trimmed of
digital silence at the ends, and mixed with speech.

| Source | Recordings | Used for | License |
|---|---|---|---|
| [DEMAND](https://zenodo.org/records/1227121) | 8 | crowds, outdoor | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | 117 | wind, breathing, footsteps | [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/) |
| My own | 1 | a busy café, used only for testing | not distributed |

ESC-50 is for non-commercial use, and it was part of the fine-tuning data.

## DEMAND

J. Thiemann, N. Ito and E. Vincent, *DEMAND: a collection of multi-channel recordings of acoustic noise in
diverse environments*, Zenodo, [doi:10.5281/zenodo.1227121](https://doi.org/10.5281/zenodo.1227121).
Channel 1 of these recordings: `NFIELD`, `NPARK`, `NRIVER`, `PCAFETER`, `PRESTO`, `PSTATION`, `SPSQUARE`, `STRAFFIC`.

## ESC-50

K. J. Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM Multimedia, 2015,
[doi:10.1145/2733373.2806390](https://doi.org/10.1145/2733373.2806390).

Its clips come from these Freesound recordings. Licenses are as listed by ESC-50.

### Wind

| Recording | By | License | Clips |
|---|---|---|---|
| [Rain And Wind On Glass.flac](https://freesound.org/people/Benboncan/sounds/137296/) | Benboncan | CC-BY | 1 |
| [Wind In Bamboo.wav](https://freesound.org/people/Benboncan/sounds/69760/) | Benboncan | CC-BY | 1 |
| [Wind With Rigging.flac](https://freesound.org/people/Benboncan/sounds/134699/) | Benboncan | CC-BY | 3 |
| [Wind Houling 1 .wav](https://freesound.org/people/Bosk1/sounds/144083/) | Bosk1 | CC-BY-NC | 3 |
| [Wind Houling little 2.wav](https://freesound.org/people/Bosk1/sounds/144085/) | Bosk1 | CC-BY-NC | 1 |
| [Wind at door howling 4.wav](https://freesound.org/people/Bosk1/sounds/217186/) | Bosk1 | CC-BY | 3 |
| [20080322.wind.light.wav](https://freesound.org/people/dobroide/sounds/51035/) | dobroide | CC-BY | 1 |
| [20080322.wind.medium.wav](https://freesound.org/people/dobroide/sounds/51036/) | dobroide | CC-BY | 1 |
| [20080322.wind.strong.wav](https://freesound.org/people/dobroide/sounds/51037/) | dobroide | CC-BY | 1 |
| [20101121.wind.howl.furious.01.wav](https://freesound.org/people/dobroide/sounds/109371/) | dobroide | CC-BY | 4 |
| [20101121.wind.howl.soft.01.wav](https://freesound.org/people/dobroide/sounds/109374/) | dobroide | CC-BY | 1 |
| [wind3.wav](https://freesound.org/people/eliasheuninck/sounds/29532/) | eliasheuninck | CC0 | 1 |
| [Vent - wind (1).wav](https://freesound.org/people/Glaneur%20de%20sons/sounds/104952/) | Glaneur de sons | CC-BY | 2 |
| [howling wind.WAV](https://freesound.org/people/inchadney/sounds/157204/) | inchadney | CC-BY | 2 |
| [Wind 02.flac](https://freesound.org/people/Jovica/sounds/47709/) | Jovica | CC-BY | 1 |
| [Wind 07.flac](https://freesound.org/people/Jovica/sounds/47714/) | Jovica | CC-BY | 1 |
| [Medium Wind](https://freesound.org/people/kangaroovindaloo/sounds/205966/) | kangaroovindaloo | CC-BY | 1 |
| [Pt. Lonsdale Wind #3](https://freesound.org/people/kangaroovindaloo/sounds/246513/) | kangaroovindaloo | CC-BY | 2 |
| [winter wind 01a.aiff](https://freesound.org/people/klangfabrik/sounds/117504/) | klangfabrik | CC0 | 2 |
| [roaring wind.aiff](https://freesound.org/people/klangfabrik/sounds/117773/) | klangfabrik | CC0 | 1 |
| [Wind, strong. through power cables.wav](https://freesound.org/people/Leandros.Ntounis/sounds/163606/) | Leandros.Ntounis | CC-BY | 1 |
| [Wind, strong. through rocks 2.wav](https://freesound.org/people/Leandros.Ntounis/sounds/163608/) | Leandros.Ntounis | CC-BY | 1 |
| [Wind, strong. through rocks 1.wav](https://freesound.org/people/Leandros.Ntounis/sounds/163609/) | Leandros.Ntounis | CC-BY | 2 |
| [Wind in small Forrest\_01.wav](https://freesound.org/people/TheSoundcatcher/sounds/136608/) | TheSoundcatcher | CC-BY | 1 |
| [111224\_04 wind.WAV](https://freesound.org/people/toiletrolltube/sounds/179496/) | toiletrolltube | CC0 | 2 |

### Breathing

| Recording | By | License | Clips |
|---|---|---|---|
| [Breathing\_scared.wav](https://freesound.org/people/Adam_N/sounds/166125/) | Adam\_N | CC0 | 2 |
| [Shaky breaths - frightened scared young lady girl teenager.wav](https://freesound.org/people/AderuMoro/sounds/213293/) | AderuMoro | CC-BY | 1 |
| [Breath\_Woman.wav](https://freesound.org/people/audione/sounds/108160/) | audione | CC0 | 1 |
| [Breath Human Sci.wav](https://freesound.org/people/cidchili/sounds/54961/) | cidchili | CC0 | 1 |
| [Breath human Sci2.wav](https://freesound.org/people/cidchili/sounds/54962/) | cidchili | CC0 | 1 |
| [breath ambiance.wav](https://freesound.org/people/Ebrown15/sounds/84965/) | Ebrown15 | CC-Sampling+ | 1 |
| [Breathing](https://freesound.org/people/gogo199432/sounds/198025/) | gogo199432 | CC-BY-NC | 1 |
| [man\_breathing\_asleep.wav](https://freesound.org/people/harleto/sounds/207116/) | harleto | CC0 | 1 |
| [Man breathing.wav](https://freesound.org/people/jason130178/sounds/210000/) | jason130178 | CC-BY | 2 |
| [Breathe01.wav](https://freesound.org/people/JCH321/sounds/66205/) | JCH321 | CC-BY | 1 |
| [Werewolf breathing and sniffing ](https://freesound.org/people/kd_jack/sounds/261464/) | kd\_jack | CC0 | 1 |
| [man breathing 140804\_0339.wav](https://freesound.org/people/klankbeeld/sounds/260164/) | klankbeeld | CC-BY | 1 |
| [breathing\_female.wav](https://freesound.org/people/Kuroseishin/sounds/95567/) | Kuroseishin | CC0 | 1 |
| [3\_Breath sport.wav](https://freesound.org/people/mariiao2/sounds/238492/) | mariiao2 | CC0 | 1 |
| [Breath](https://freesound.org/people/mcroce/sounds/234335/) | mcroce | CC0 | 1 |
| [Breathing.mp3](https://freesound.org/people/movethemoon/sounds/205526/) | movethemoon | CC0 | 2 |
| [Frightened Breathing.aiff](https://freesound.org/people/nickrave/sounds/112557/) | nickrave | CC0 | 2 |
| [Female Breathing heavily](https://freesound.org/people/OwlStorm/sounds/151206/) | OwlStorm | CC-BY | 1 |
| [Women breath. Desirable. Dry+Reverb](https://freesound.org/people/Pashee/sounds/144128/) | Pashee | CC-BY | 2 |
| [01315 tunnel breath.wav](https://freesound.org/people/Robinhood76/sounds/82455/) | Robinhood76 | CC-BY-NC | 1 |
| [03897 breath effort loop.wav](https://freesound.org/people/Robinhood76/sounds/171706/) | Robinhood76 | CC-BY-NC | 1 |
| [breath2.ogg](https://freesound.org/people/smcameron/sounds/50774/) | smcameron | CC-BY | 1 |
| [Girl\_Heavy\_Breathing.wav](https://freesound.org/people/tcrocker68/sounds/235593/) | tcrocker68 | CC0 | 1 |
| [breaths\_solo4.aif](https://freesound.org/people/thanvannispen/sounds/36397/) | thanvannispen | CC-BY | 1 |
| [breaths\_solo7.aif](https://freesound.org/people/thanvannispen/sounds/36400/) | thanvannispen | CC-BY | 1 |
| [breaths\_solo9.aif](https://freesound.org/people/thanvannispen/sounds/36402/) | thanvannispen | CC-BY | 1 |
| [Breath 06.wav](https://freesound.org/people/The%20Baron/sounds/98392/) | The Baron | CC-BY | 1 |
| [breath.wav](https://freesound.org/people/UncleSigmund/sounds/30709/) | UncleSigmund | CC0 | 3 |
| [female deep breathing.aif](https://freesound.org/people/Walter_Odington/sounds/18631/) | Walter\_Odington | CC0 | 1 |
| [Contained Breath](https://freesound.org/people/xavimuse/sounds/232816/) | xavimuse | CC0 | 1 |
| [Contained breathing](https://freesound.org/people/xavimuse/sounds/233260/) | xavimuse | CC0 | 1 |

### Footsteps

| Recording | By | License | Clips |
|---|---|---|---|
| [Dirt & Rocks Footsteps SFX #3.wav](https://freesound.org/people/AdamWayneGistarb/sounds/243025/) | AdamWayneGistarb | CC-BY | 1 |
| [Footsteps - Wood](https://freesound.org/people/Fewes/sounds/234263/) | Fewes | CC-BY | 1 |
| [walking-in-a-hut-with-stream.mp3](https://freesound.org/people/floating%20tree/sounds/103597/) | floating tree | CC-BY-NC | 1 |
| [walking-in-the-lone-shieling.mp3](https://freesound.org/people/floating%20tree/sounds/103598/) | floating tree | CC-BY-NC | 1 |
| [walking-lone-shieling-quack.mp3](https://freesound.org/people/floating%20tree/sounds/103599/) | floating tree | CC-BY-NC | 2 |
| [walking slow on the street](https://freesound.org/people/hintringer/sounds/249913/) | hintringer | CC0 | 1 |
| [Walking on pavement.wav](https://freesound.org/people/JohnsonBrandEditing/sounds/244310/) | JohnsonBrandEditing | CC0 | 1 |
| [footsteps snow wet crunchy.wav](https://freesound.org/people/lwdickens/sounds/263490/) | lwdickens | CC0 | 1 |
| [footsteps crunchy ice.wav](https://freesound.org/people/lwdickens/sounds/263491/) | lwdickens | CC0 | 1 |
| [footsteps wet snow.wav](https://freesound.org/people/lwdickens/sounds/263501/) | lwdickens | CC0 | 1 |
| [01-21 Footsteps, sneakers on gravel and leaves.wav](https://freesound.org/people/MentalSanityOff/sounds/218304/) | MentalSanityOff | CC0 | 2 |
| [Footsteps\_Carpet.wav](https://freesound.org/people/mlsulli/sounds/234855/) | mlsulli | CC0 | 1 |
| [footsteps on wood](https://freesound.org/people/Mydo1/sounds/198962/) | Mydo1 | CC0 | 2 |
| [Footsteps in Factory Hall on Wood and Concrete.wav](https://freesound.org/people/RutgerMuller/sounds/155858/) | RutgerMuller | CC0 | 6 |
| [Wet Footsteps in Small Shower Cabin.wav](https://freesound.org/people/RutgerMuller/sounds/51147/) | RutgerMuller | CC0 | 1 |
| [Footsteps Wooden Stairs Squeaking 1.wav](https://freesound.org/people/RutgerMuller/sounds/51149/) | RutgerMuller | CC0 | 1 |
| [Fotsteg i p\xe5 v\xe5ta l\xf6v.wav](https://freesound.org/people/Ryding/sounds/94342/) | Ryding | CC0 | 1 |
| [Fotsteg p\xe5 asfalt.wav](https://freesound.org/people/Ryding/sounds/94343/) | Ryding | CC0 | 1 |
| [Fotsteg p\xe5 grus.wav](https://freesound.org/people/Ryding/sounds/94344/) | Ryding | CC0 | 1 |
| [footsteps\_down\_stairs\_1.WAV](https://freesound.org/people/sinatra314/sounds/209471/) | sinatra314 | CC-BY | 1 |
| [footsteps\_down\_stairs\_5.WAV](https://freesound.org/people/sinatra314/sounds/209472/) | sinatra314 | CC-BY | 1 |
| [footsteps\_down\_stairs\_4.WAV](https://freesound.org/people/sinatra314/sounds/209473/) | sinatra314 | CC-BY | 1 |
| [footsteps\_down\_stairs\_3.WAV](https://freesound.org/people/sinatra314/sounds/209474/) | sinatra314 | CC-BY | 1 |
| [footsteps\_down\_stairs\_2.WAV](https://freesound.org/people/sinatra314/sounds/209475/) | sinatra314 | CC-BY | 1 |
| [footsteps\_up\_stairs\_3.WAV](https://freesound.org/people/sinatra314/sounds/209476/) | sinatra314 | CC-BY | 1 |
| [footsteps\_up\_stairs\_2.WAV](https://freesound.org/people/sinatra314/sounds/209477/) | sinatra314 | CC-BY | 1 |
| [footsteps\_up\_stairs\_1.WAV](https://freesound.org/people/sinatra314/sounds/209478/) | sinatra314 | CC-BY | 1 |
| [footsteps - gravel pavement.wav](https://freesound.org/people/soundmary/sounds/117627/) | soundmary | CC0 | 1 |
| [footsteps woodland.wav](https://freesound.org/people/soundmary/sounds/117630/) | soundmary | CC0 | 1 |
| [footsteps in long grass.mp3](https://freesound.org/people/soundmary/sounds/194979/) | soundmary | CC-BY | 1 |
| [footsteps on snow .mp3](https://freesound.org/people/soundmary/sounds/194981/) | soundmary | CC-BY | 1 |
