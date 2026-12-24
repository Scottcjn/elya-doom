/* Bare-metal platform layer for doomgeneric: boot, screen, keys, clock, WAD. */
#include "mlibc.h"
#include "guest.h"

#include "doomtype.h"
#include "d_event.h"
#include "doomdef.h"
#include "doomstat.h"
#include "doomgeneric.h"
#include "i_system.h"
#include "i_video.h"
#include "m_fixed.h"
#include "i_sound.h"
#include "r_local.h"
#include "tables.h"
#include "v_video.h"
#include "w_file.h"
#include "w_wad.h"
#include "z_zone.h"

/* ---- boot ---- */
__asm__(".section .text.start,\"ax\"\n.globl _start\n_start:\n"
        "lui sp, %hi(_stack_top)\naddi sp, sp, %lo(_stack_top)\n"
        "call guest_main\n1: j 1b\n.text\n");

void guest_main(void)
{
    static char *argv[32] = {"doom", "-iwad", "doom1.wad", "-mb", "5", "-nogui"};
    static char line[256];
    int argc = 6;
    memcpy(line, MB->cmdline, sizeof line - 1);
    for (char *p = line; *p && argc < 31;) {
        while (*p == ' ') *p++ = 0;
        if (!*p) break;
        argv[argc++] = p;
        while (*p && *p != ' ') p++;
    }
    doomgeneric_Create(argc, argv);
    for (;;)
        doomgeneric_Tick();
}

/* ---- clock and keys ---- */
void DG_Init(void) {}
void DG_DrawFrame(void) {}
void DG_SetWindowTitle(const char *t) { (void)t; }
uint32_t DG_GetTicksMs(void) { return MB->time_ms; }
void DG_SleepMs(uint32_t ms) { guest_call(SYS_SLEEP, ms, 0, 0); }
int DG_GetKey(int *pressed, unsigned char *key)
{
    static uint32_t tail;
    if (tail == MB->key_head)
        return 0;
    uint32_t i = (tail++ & 63) * 2;
    *pressed = MB->key_ring[i];
    *key = MB->key_ring[i + 1];
    return 1;
}

/* ---- the WAD is mapped, so lumps are read in place ---- */
static wad_file_t *open_wad(char *path);
static void close_wad(wad_file_t *w) { (void)w; }
static size_t read_wad(wad_file_t *w, unsigned int off, void *buf, size_t n)
{
    if (off >= w->length) return 0;
    if (n > w->length - off) n = w->length - off;
    memcpy(buf, w->mapped + off, n);
    return n;
}
static wad_file_class_t mapped_class = {open_wad, close_wad, read_wad};
static wad_file_t mapped_wad = {&mapped_class, (byte *)WAD_BASE, 0};
static wad_file_t *open_wad(char *path) { mapped_wad.length = WAD_SIZE; return fopen(path, "rb") ? &mapped_wad : NULL; }
wad_file_t *W_OpenFile(char *path) { return open_wad(path); }
void W_CloseFile(wad_file_t *w) { (void)w; }
size_t W_Read(wad_file_t *w, unsigned int off, void *buf, size_t n) { return read_wad(w, off, buf, n); }

/* ---- sound: Doom picks the sound, its loudness and its side; the host only plays that stretch of the WAD ---- */
static uint32_t rings_until[16];
int I_GetSfxLumpNum(sfxinfo_t *s)
{
    char n[12] = "ds";
    if (s->link) s = s->link;
    for (int i = 0; i < 6 && s->name[i]; i++) n[i + 2] = s->name[i];
    return W_CheckNumForName(n);
}
int I_StartSound(sfxinfo_t *s, int ch, int vol, int sep)
{
    if (s->lumpnum < 0 || ch < 0 || ch > 15) return -1;
    lumpinfo_t *l = &lumpinfo[s->lumpnum];
    rings_until[ch] = MB->time_ms + l->size * 10 / 110;
    guest_call(SYS_SOUND, ch | vol << 8 | sep << 16, WAD_BASE + l->position, l->size);
    return ch;
}
void I_StopSound(int ch) { rings_until[ch & 15] = 0; }
boolean I_SoundIsPlaying(int ch) { return MB->time_ms < rings_until[ch & 15]; }
void I_UpdateSoundParams(int ch, int vol, int sep) { (void)ch; (void)vol; (void)sep; }

/* Music the same way: Doom says which song and when, the host has the instruments. */
static struct { void *data; int len; } song;
void *I_RegisterSong(void *data, int len) { song.data = data; song.len = len; return &song; }
void I_UnRegisterSong(void *h) { (void)h; }
void I_PlaySong(void *h, boolean looping) { if (h) guest_call(SYS_SOUND, looping ? 0x3000000 : 0x1000000, (uint32_t)song.data, song.len); }
void I_StopSong(void) { guest_call(SYS_SOUND, 0x4000000, WAD_BASE, 0); }

/* ---- screen: 320x200 palette indices, shown by the host ---- */
byte *I_VideoBuffer = NULL;
boolean screensaver_mode = false;
boolean screenvisible;
float mouse_acceleration = 2.0f;
int mouse_threshold = 10;
int usegamma = 0;
int usemouse = 0;
int fb_scaling = 1;
static byte rgb[768];

void I_InitGraphics(void)
{
    I_VideoBuffer = Z_Malloc(SCREENWIDTH * SCREENHEIGHT, PU_STATIC, NULL);
    screenvisible = true;
}
void I_ShutdownGraphics(void) {}
void I_StartFrame(void) {}
extern void I_GetEvent(void);
void I_StartTic(void)
{
    static uint32_t btn;
    I_GetEvent();
    if (MB->mouse_dx || MB->mouse_btn != btn) { /* the mouse, or the reflex net turning the head */
        event_t e = {ev_mouse, btn = MB->mouse_btn, MB->mouse_dx, 0, 0};
        MB->mouse_dx = 0;
        D_PostEvent(&e);
    }
}
void I_UpdateNoBlit(void) {}
extern void mind_tic(void), mind_report(void);
void I_FinishUpdate(void)
{
    static uint32_t asked;
    static int thought;
    if (gametic != thought) { thought = gametic; mind_tic(); }
    mobj_t *me = players[consoleplayer].mo;
    if (me) { MB->px = me->x >> FRACBITS; MB->py = me->y >> FRACBITS; }
    if (MB->ask != asked) { asked = MB->ask; mind_report(); fflush(stdout); }
    guest_call(SYS_FRAME, (uint32_t)I_VideoBuffer, (uint32_t)rgb, 0);
}
void I_ReadScreen(byte *scr) { memcpy(scr, I_VideoBuffer, SCREENWIDTH * SCREENHEIGHT); }
void I_SetPalette(byte *p)
{
    for (int i = 0; i < 768; i++)
        rgb[i] = gammatable[usegamma][p[i]];
}
int I_GetPaletteIndex(int r, int g, int b)
{
    int best = 0, bd = 0x7fffffff;
    for (int i = 0; i < 256; i++) {
        int dr = r - rgb[i * 3], dg = g - rgb[i * 3 + 1], db = b - rgb[i * 3 + 2];
        int d = dr * dr + dg * dg + db * db;
        if (d < bd) { bd = d; best = i; }
    }
    return best;
}
void I_BeginRead(void) {}
void I_EndRead(void) {}
void I_SetWindowTitle(char *t) { (void)t; }
void I_GraphicsCheckCommandLine(void) {}
void I_SetGrabMouseCallback(grabmouse_callback_t f) { (void)f; }
void I_EnableLoadingDisk(void) {}
void I_BindVideoVariables(void) {}
void I_DisplayFPSDots(boolean on) { (void)on; }
void I_CheckIsScreensaver(void) {}
void I_InitInput(void);

/* ---- fixed point through the custom instructions, same results as id's ---- */
fixed_t FixedMul(fixed_t a, fixed_t b) { return fxmul(a, b); }
fixed_t FixedDiv(fixed_t a, fixed_t b)
{
    if ((abs(a) >> 14) >= abs(b))
        return (a ^ b) < 0 ? (int)0x80000000 : 0x7fffffff;
    uint32_t q = fxdivu(a < 0 ? -(uint32_t)a : (uint32_t)a, b < 0 ? -(uint32_t)b : (uint32_t)b);
    return (a ^ b) < 0 ? -q : q;
}

/* ---- the two inner drawing loops, eight pixels per turn, same pixels ---- */
extern byte *ylookup[];
extern int columnofs[];

void R_DrawColumn(void)
{
    int count = dc_yh - dc_yl + 1;
    if (count <= 0)
        return;
    byte *dest = ylookup[dc_yl] + columnofs[dc_x];
    const byte *src = dc_source, *cm = dc_colormap;
    uint32_t step = (uint32_t)dc_iscale << 9;
    uint32_t frac = (uint32_t)(dc_texturemid + (dc_yl - centery) * dc_iscale) << 9;
    while (count >= 8) {
        byte a = cm[src[frac >> 25]]; frac += step;
        byte b = cm[src[frac >> 25]]; frac += step;
        byte c = cm[src[frac >> 25]]; frac += step;
        byte d = cm[src[frac >> 25]]; frac += step;
        byte e = cm[src[frac >> 25]]; frac += step;
        byte f = cm[src[frac >> 25]]; frac += step;
        byte g = cm[src[frac >> 25]]; frac += step;
        byte h = cm[src[frac >> 25]]; frac += step;
        dest[0] = a; dest[320] = b; dest[640] = c; dest[960] = d;
        dest[1280] = e; dest[1600] = f; dest[1920] = g; dest[2240] = h;
        dest += 2560;
        count -= 8;
    }
    while (count > 0) {
        *dest = cm[src[frac >> 25]];
        frac += step;
        dest += 320;
        count--;
    }
}

#define SPOT(p) (((p) >> 26) | (((p) >> 4) & 0x0fc0))
void R_DrawSpan(void)
{
    uint32_t pos = ((ds_xfrac << 10) & 0xffff0000u) | ((ds_yfrac >> 6) & 0xffff);
    uint32_t step = ((ds_xstep << 10) & 0xffff0000u) | ((ds_ystep >> 6) & 0xffff);
    byte *dest = ylookup[ds_y] + columnofs[ds_x1];
    const byte *src = ds_source, *cm = ds_colormap;
    int count = ds_x2 - ds_x1 + 1;
    if (count < 1)
        count = 1;
    while (count >= 8) {
        byte a = cm[src[SPOT(pos)]]; pos += step;
        byte b = cm[src[SPOT(pos)]]; pos += step;
        byte c = cm[src[SPOT(pos)]]; pos += step;
        byte d = cm[src[SPOT(pos)]]; pos += step;
        byte e = cm[src[SPOT(pos)]]; pos += step;
        byte f = cm[src[SPOT(pos)]]; pos += step;
        byte g = cm[src[SPOT(pos)]]; pos += step;
        byte h = cm[src[SPOT(pos)]]; pos += step;
        dest[0] = a; dest[1] = b; dest[2] = c; dest[3] = d;
        dest[4] = e; dest[5] = f; dest[6] = g; dest[7] = h;
        dest += 8;
        count -= 8;
    }
    while (count > 0) {
        *dest++ = cm[src[SPOT(pos)]];
        pos += step;
        count--;
    }
}
