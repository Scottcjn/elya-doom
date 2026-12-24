/* One practice game. Loaded many times over (each copy has its own globals). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "doomstat.h"
#include "d_loop.h"
#include "d_items.h"
#include "doomgeneric.h"
#include "guest.h"
#include "g_game.h"
#include "info.h"
#include "p_local.h"
#include "tables.h"

extern boolean singletics, screenvisible;
extern int prndindex, rndindex;
extern gameaction_t gameaction;
void G_InitNew(skill_t skill, int episode, int map);
void mind_tic(void);
void mind_set_id(int, mobj_t *);
int mind_random_cell(unsigned, fixed_t *, fixed_t *);
int mind_exit_dist(mobj_t *);
int mind_nav_info(int *, int *, int *, int *);
int mind_useful(mobj_t *);

enum { G_NONE, G_EXIT, G_EXPLORE, G_THING, G_HOLD, G_BACK };
enum { FIGHT, EVADE, PEACE };

/* what happened during one step; the trainer turns this into reward */
typedef struct { float progress, kills, dealt, taken, items, reached, died, exited, wasted, use_bad, dawdled, focus; } events;

static uint32_t rng;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
static int chance(int pct) { return (int)(rnd() % 100) < pct; }

static int keys_down[256], cap, t_goal, goal_len, last_left, last_plan, last_kills, last_health, last_armor, last_sum, last_status, eval_mode, ep_tics, last_shells, idle, best, last_exit;
static fixed_t idle_x, idle_y;
static mobj_t *focus;
static int focus_hp, dmg_acc;

static void key(int k, int down)
{
    if (keys_down[k] == down) return;
    keys_down[k] = down;
    MB->key_ring[(MB->key_head & 63) * 2] = down;
    MB->key_ring[(MB->key_head & 63) * 2 + 1] = k;
    MB->key_head++;
}
static int monsters_hp(void)
{
    int s = 0;
    for (thinker_t *t = thinkercap.next; t != &thinkercap; t = t->next) {
        mobj_t *m = (mobj_t *)t;
        if (t->function.acp1 == (actionf_p1)P_MobjThinker && (m->flags & MF_COUNTKILL) && m->health > 0) s += m->health;
    }
    return s;
}
static int stuff(player_t *p)
{
    return p->ammo[am_clip] + 3 * p->ammo[am_shell] + 40 * p->weaponowned[wp_shotgun] + 60 * p->weaponowned[wp_chaingun];
}

void arena_goal(int kind, int arg, int stance)
{
    MB->goal_kind = kind; MB->goal_arg = arg; MB->stance = stance; MB->goal_seq++;
    t_goal = best = last_left = last_exit = 0;
}
static void new_goal(void)
{
    mobj_t *me = players[0].mo, *pick = NULL;
    int r = rnd() % 100, kind = G_EXIT, n = 0;
    int st = chance(76) ? FIGHT : chance(80) ? EVADE : PEACE;
    if (r < 42) kind = G_EXIT;
    else if (r < 56) kind = G_EXPLORE;
    else if (r < 64) kind = G_HOLD;
    else if (r < 68) kind = G_BACK;
    else { /* a monster, a barrel or an item somewhere around */
        int boom = r < 74, want = r < 86 ? MF_COUNTKILL : MF_SPECIAL;
        for (thinker_t *t = thinkercap.next; t != &thinkercap; t = t->next) {
            mobj_t *m = (mobj_t *)t;
            if (t->function.acp1 != (actionf_p1)P_MobjThinker || m == me || (boom ? m->type != MT_BARREL : !(m->flags & want))) continue;
            if (want == MF_COUNTKILL && m->health <= 0) continue;
            if (want == MF_SPECIAL && !mind_useful(m)) continue;
            int d = P_AproxDistance(m->x - me->x, m->y - me->y) >> FRACBITS;
            if (d < (boom ? 700 : 1400) && (!boom || P_CheckSight(me, m)) && rnd() % ++n == 0) pick = m;
        }
        if (pick) { kind = G_THING; mind_set_id(0, pick); if (want == MF_COUNTKILL) st = FIGHT; }
    }
    focus = kind == G_THING && (pick->flags & MF_SHOOTABLE) ? pick : NULL;
    focus_hp = focus ? focus->health : 0;
    arena_goal(kind, 0, st);
    goal_len = kind == G_HOLD ? 200 + rnd() % 200 : 500 + rnd() % 600;
}

void arena_init(const char *wad, uint32_t seed)
{
    static char *av[] = {"doom", "-iwad", 0, "-warp", "1", "1", "-skill", "4", "-nogui", 0};
    av[2] = strdup(wad);
    doomgeneric_Create(9, av);
    singletics = 1;
    screenvisible = 0;
    rng = seed * 2654435761u | 1;
    MB->mind_on = 1;
}

/* eval: 0 = practice (random starts, gear and goals), 1 = the real thing: level start, told to reach the exit */
void arena_reset(int map, int skill, int eval)
{
    for (int k = 0; k < 256; k++) if (keys_down[k]) key(k, 0);
    MB->mouse_dx = 0; MB->mouse_btn = 0;
    G_InitNew(skill - 1, 1, map);
    prndindex = rnd() & 255;
    player_t *p = &players[0];
    doomgeneric_Tick();
    eval_mode = eval;
    key(0xb6, 1); /* always run */
    MB->goal_kind = G_NONE; MB->goal_seq++;
    mind_tic();
    if (!eval) {
        fixed_t x, y;
        int ep_start = 1;
        if (chance(50) && mind_random_cell(rnd(), &x, &y) && P_TeleportMove(p->mo, x, y)) {
            ep_start = 0;
            p->mo->z = p->mo->floorz;
            p->mo->angle = rnd();
            if (chance(50)) { p->weaponowned[wp_shotgun] = 1; p->ammo[am_shell] = 4 + rnd() % 30; p->pendingweapon = wp_shotgun; }
            if (chance(10)) { p->weaponowned[wp_chaingun] = 1; p->ammo[am_clip] = 60 + rnd() % 100; p->pendingweapon = wp_chaingun; }
            if (chance(7)) p->pendingweapon = wp_fist;
            if (chance(6)) { p->ammo[am_clip] = p->ammo[am_shell] = 0; p->pendingweapon = wp_fist; } /* nothing left: find some */
            p->health = p->mo->health = 30 + rnd() % 80;
            if (chance(30)) { p->armorpoints = rnd() % 100; p->armortype = 1; }
        }
        for (int n = rnd() % 20; n--;) doomgeneric_Tick();
        mind_tic();
        new_goal();
        if (ep_start && chance(60)) { arena_goal(G_EXIT, 0, FIGHT); focus = NULL; goal_len = 1 << 30; }
        cap = 3150;
    } else {
        for (int n = rnd() % 30; n--;) doomgeneric_Tick();
        arena_goal(G_EXIT, 0, FIGHT);
        goal_len = 1 << 30;
        focus = NULL;
        cap = 35 * 180;
    }
    mind_tic();
    ep_tics = 0; idle = 0; idle_x = p->mo->x; idle_y = p->mo->y; last_exit = mind_exit_dist(p->mo);
    last_left = MB->path_left; last_plan = MB->plan_seq; last_kills = p->killcount;
    last_health = p->health; last_armor = p->armorpoints; last_sum = stuff(p); dmg_acc = monsters_hp();
}

static const float TURN[13] = {-60, -30, -12, -5, -2, -.7f, 0, .7f, 2, 5, 12, 30, 60}; /* degrees, left positive */

/* act: turn 0-12, forward 0-2, strafe 0-2, fire 0-1, use 0-1. Two tics per step.
   Returns 1 when the game is over, 2 when it is only cut short. */
int arena_step(const uint8_t *act, events *ev)
{
    player_t *p = &players[0];
    memset(ev, 0, sizeof *ev);
    MB->mouse_dx = -(int)(TURN[act[0]] * 22.7556f + (TURN[act[0]] > 0 ? .5f : -.5f));
    key(0xad, act[1] == 2); key(0xaf, act[1] == 0);
    key(0xa0, act[2] == 0); key(0xa1, act[2] == 2);
    key(0xa3, act[3]); key(0xa2, act[4]);
    int ammo0 = p->ammo[am_clip] + p->ammo[am_shell], hint = MB->sense[11];
    for (int k = 0; k < 2; k++) {
        doomgeneric_Tick();
        ep_tics++; t_goal++;
        if (gameaction == ga_completed || gamestate != GS_LEVEL) { ev->exited = 1; return 1; }
        mind_tic();
        if (p->playerstate == PST_DEAD) break;
    }
    int hp = monsters_hp(), left = MB->path_left, st = MB->status;
    /* Closer to the exit is closer to the exit, whatever way she has in mind; it cannot be earned twice.
       On the way to other things a new plan may cost her, but never pay. */
    int ex = mind_exit_dist(p->mo);
    if (MB->goal_kind == G_EXIT) ev->progress = ex && last_exit ? last_exit - ex : 0;
    else if (left && last_left) ev->progress = MB->plan_seq == last_plan || left > last_left ? last_left - left : 0;
    last_plan = MB->plan_seq; last_exit = ex;
    if (left) last_left = left;
    ev->kills = p->killcount - last_kills; last_kills = p->killcount;
    if (hp < dmg_acc) ev->dealt = dmg_acc - hp;
    dmg_acc = hp;
    if (p->health < last_health) ev->taken = last_health - p->health;
    int s = stuff(p);
    ev->items = (p->health > last_health ? p->health - last_health : 0) + (p->armorpoints > last_armor ? (p->armorpoints - last_armor) * .5f : 0) + (s > last_sum ? s - last_sum : 0);
    last_health = p->health; last_armor = p->armorpoints; last_sum = s;
    if (p->ammo[am_clip] + p->ammo[am_shell] < ammo0 && !MB->sense[50] && !MB->sense[26]) ev->wasted = 1;
    if (act[4] && !hint) ev->use_bad = 1;
    if (focus && MB->goal_kind == G_THING) {
        int h = MB->status == 4 ? 0 : focus->health > 0 ? focus->health : 0;
        if (h < focus_hp) { ev->focus = focus_hp - h; focus_hp = h; }
    }
    if (st != last_status && (st == 2 || st == 4)) ev->reached = 1;
    last_status = st;
    /* pacing up and down is dawdling too */
    int gained = 0;
    if (MB->goal_kind == G_EXIT && ex) { if (!best || ex <= best - 4) { best = ex; gained = 1; } }
    else if (P_AproxDistance(p->mo->x - idle_x, p->mo->y - idle_y) > 300 * FRACUNIT) gained = 1;
    if (gained || ev->dealt || MB->goal_kind == G_HOLD) { idle = 0; idle_x = p->mo->x; idle_y = p->mo->y; }
    else if (!MB->sense[50]) idle += 2;
    else idle++;
    if (p->playerstate == PST_DEAD) { ev->died = 1; return 1; }
    if (!eval_mode && (t_goal > goal_len || ((st == 2 || st == 4) && MB->goal_kind != G_HOLD) || (st == 3 && t_goal > 100))) {
        if (st != 2 && st != 4 && MB->goal_kind != G_HOLD && idle > 350) { ev->dawdled = 1; return 1; }
        new_goal();
        last_status = 0;
    }
    if (idle > (eval_mode ? 1400 : 500)) { ev->dawdled = 1; return eval_mode ? 2 : 1; }
    return ep_tics >= cap ? 2 : 0;
}
void arena_sense(float *out, const uint8_t *last)
{
    for (int i = 0; i < NSENSE; i++) out[i] = MB->sense[i] / 256.f;
    out += NSENSE;
    out[0] = TURN[last[0]] / 30; out[1] = last[1] - 1.f; out[2] = last[2] - 1.f; out[3] = last[3]; out[4] = last[4];
}
void arena_info(int *o)
{
    player_t *p = &players[0];
    o[0] = p->health; o[1] = p->killcount; o[2] = totalkills; o[3] = leveltime; o[4] = MB->status; o[5] = MB->path_left;
    o[6] = p->mo ? p->mo->x >> FRACBITS : 0; o[7] = p->mo ? p->mo->y >> FRACBITS : 0; o[8] = MB->goal_kind; o[9] = p->readyweapon;
    o[10] = gamemap; o[11] = ep_tics;
}
int arena_nav(int *o) { return mind_nav_info(o, o + 1, o + 2, o + 3); }
