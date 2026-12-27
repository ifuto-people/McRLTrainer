VexBot voice lines

Put your own audio clips in these folders. When it happens, the bot plays one of them at random:
  spawn      the bot spawns
  fight      it starts a fight
  kill       it gets a kill
  death      it dies
  totem_pop  it pops a totem
  heal       it starts healing

Clips must be .ogg (Ogg Vorbis). Mono clips get quieter with distance; stereo ones don't.
Other formats (.mp3, .wav, ...) work only if ffmpeg is installed on the server, which converts them.

Then: /vexbot settings voicelines on, and /vexbot voicelines reload after adding or removing clips.
Players are offered a small resource pack with the clips when they join (or right after a reload) and hear them
once they accept it. It is a server pack: it is not listed in the Resource Packs menu.
Nothing is offered while voice lines are off, and they are off until you turn them on.
How far away they are heard: /vexbot settings voicelinedistance <blocks> (default 48).
How loud: /vexbot settings voicelinevolume <percent> (default 100).
How often bots speak: vexbot_voicelines.json, next to this folder.
