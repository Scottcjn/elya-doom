/* Doom built for this PC, no screen, no waiting: the practice arena for the reflex net. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "doomtype.h"
#include "d_event.h"
#include "doomgeneric.h"
#include "i_video.h"
#include "guest.h"
#include "z_zone.h"

struct mailbox guest_mailbox;

void DG_Init(void) {}
void DG_DrawFrame(void) {}
void DG_SetWindowTitle(const char *t) { (void)t; }
static uint32_t fake_ms = 1; /* time only passes when Doom waits for it */
uint32_t DG_GetTicksMs(void) { return fake_ms; }
void DG_SleepMs(uint32_t ms) { fake_ms += ms ? ms : 1; }
int DG_GetKey(int *pressed, unsigned char *key)
{
    static uint32_t tail;
    if (tail == MB->key_head) return 0;
    uint32_t i = (tail++ & 63) * 2;
    *pressed = MB->key_ring[i];
    *key = MB->key_ring[i + 1];
    return 1;
}

byte *I_VideoBuffer = NULL;
boolean screensaver_mode = false, screenvisible = false;
float mouse_acceleration = 2.0f;
int mouse_threshold = 10, usegamma = 0, usemouse = 0, fb_scaling = 1;
void I_InitGraphics(void) { I_VideoBuffer = Z_Malloc(320 * 200, PU_STATIC, NULL); screenvisible = false; }
void I_ShutdownGraphics(void) {}
void I_StartFrame(void) {}
extern void I_GetEvent(void);
void I_StartTic(void)
{
    static uint32_t btn;
    I_GetEvent();
    if (MB->mouse_dx || MB->mouse_btn != btn) {
        event_t e = {ev_mouse, btn = MB->mouse_btn, MB->mouse_dx, 0, 0};
        MB->mouse_dx = 0;
        D_PostEvent(&e);
    }
}
void I_UpdateNoBlit(void) {}
void I_FinishUpdate(void) {}
void I_ReadScreen(byte *s) { memcpy(s, I_VideoBuffer, 64000); }
void I_SetPalette(byte *p) { (void)p; }
int I_GetPaletteIndex(int r, int g, int b) { (void)r; (void)g; (void)b; return 0; }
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
