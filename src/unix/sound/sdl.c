/*
Copyright (C) 2007-2008 Andrey Nazarov

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
*/

//
// snd_sdl.c
//

#include "shared/shared.h"
#include "common/zone.h"
#include "client/sound/dma.h"
#include <SDL3/SDL.h>

static SDL_AudioStream *stream;

static void SDLCALL Filler(void *userdata, SDL_AudioStream *to, int len, int total)
{
    int size = dma.samples << 1;

    while (len > 0) {
        int pos = dma.samplepos << 1;
        int part = min(len, size - pos);

        SDL_PutAudioStreamData(to, dma.buffer + pos, part);
        dma.samplepos = (pos + part) % size >> 1;
        len -= part;
    }
}

static void Shutdown(void)
{
    Com_Printf("Shutting down SDL audio.\n");

    SDL_DestroyAudioStream(stream);
    stream = NULL;
    SDL_QuitSubSystem(SDL_INIT_AUDIO);

    Z_Freep((void**)&dma.buffer);
}

static sndinitstat_t Init(void)
{
    SDL_AudioSpec desired;

    if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
        Com_EPrintf("Couldn't initialize SDL audio: %s\n", SDL_GetError());
        return SIS_FAILURE;
    }

    memset(&desired, 0, sizeof(desired));
    switch (s_khz->integer) {
    case 48:
        desired.freq = 48000;
        break;
    case 44:
        desired.freq = 44100;
        break;
    case 22:
        desired.freq = 22050;
        break;
    default:
        desired.freq = 11025;
        break;
    }

    // SDL converts this to what the device wants
    desired.format = SDL_AUDIO_S16LE;
    desired.channels = 2;

    dma.speed = desired.freq;
    dma.channels = desired.channels;
    dma.samples = 0x8000 * desired.channels;
    dma.submission_chunk = 1;
    dma.samplebits = 16;
    dma.buffer = Z_Mallocz(dma.samples * 2);
    dma.samplepos = 0;

    SDL_SetHint(SDL_HINT_AUDIO_DEVICE_SAMPLE_FRAMES, "512");
    stream = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &desired, Filler, NULL);
    if (!stream) {
        Com_EPrintf("Couldn't open SDL audio: %s\n", SDL_GetError());
        Z_Freep((void**)&dma.buffer);
        SDL_QuitSubSystem(SDL_INIT_AUDIO);
        return SIS_FAILURE;
    }

    Com_Printf("Using SDL audio driver: %s\n", SDL_GetCurrentAudioDriver());

    SDL_ResumeAudioStreamDevice(stream);

    return SIS_SUCCESS;
}

static void BeginPainting(void)
{
    SDL_LockAudioStream(stream);
}

static void Submit(void)
{
    SDL_UnlockAudioStream(stream);
}

static void Activate(bool active)
{
    if (active) {
        SDL_ResumeAudioStreamDevice(stream);
    } else {
        SDL_PauseAudioStreamDevice(stream);
    }
}

const snddma_driver_t snddma_sdl = {
    .name = "sdl",
    .init = Init,
    .shutdown = Shutdown,
    .begin_painting = BeginPainting,
    .submit = Submit,
    .activate = Activate,
};
