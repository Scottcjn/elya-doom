/* What a player has in their head: a map of where one can walk, a goal and the way to it,
   and a feel for what is around right now. Runs once per tic, integers only.

   The same file is compiled twice: into the weights (for playing) and natively (for practice),
   so what the reflex net learns on is bit for bit what it sees when it plays.
   Fairness: enemies, items and shots are only sensed in line of sight. */
#include "mlibc.h"
#include "guest.h"

#include "doomstat.h"
#include "d_loop.h"
#include "d_items.h"
#include "info.h"
#include "m_bbox.h"
#include "m_fixed.h"
#include "p_local.h"
#include "r_local.h"
#include "r_state.h"
#include "tables.h"
#include "w_wad.h"

/* ------------------------------------------------ the walkable map ---- */
#define CELL 32
#define NAVMAX 49152
enum { UNKNOWN, WALK, WALL };

static short nfloor[NAVMAX], nceil[NAVMAX];
static unsigned short exitd[NAVMAX]; /* steps to the exit, 0 = no way known */
static byte nkind[NAVMAX], nhurt[NAVMAX], from[NAVMAX];
static unsigned short mark[NAVMAX], queue[NAVMAX];
static byte seen[128 * 128], been[128 * 128]; /* 128-unit squares she has looked at, and those she has been near */
static int again; /* she has looked at everything: now she shows people into the rooms */
static byte doorsec[1024];
static int nw, nh, nx0, ny0, nav_ok, nav_map = -1, start_cell, exit_cell, stamp, nav_cards;
static fixed_t box[4], cf, cc;
static struct { unsigned short c; int until; } bump[8]; /* spots she bumped into and avoids for a while */

static int unbump(void) /* she was wrong about those spots, or things moved: open them again */
{
    int n = 0;
    for (int i = 0; i < 8; i++)
        if (bump[i].until) { bump[i].until = 0; nkind[bump[i].c] = WALK; n++; }
    return n;
}

static const signed char DX[8] = {1, 0, -1, 0, 1, -1, -1, 1}, DY[8] = {0, 1, 0, -1, 1, 1, -1, -1};

static int have_cards(void)
{
    int m = 0;
    for (int i = 0; i < NUMCARDS; i++) m |= players[consoleplayer].cards[i] << i;
    return m;
}
/* 0 = not a door you open by hand, 1 = one you can open, 2 = locked for now */
static int hand_door(int special)
{
    boolean *c = players[consoleplayer].cards;
    switch (special) {
    case 1: case 31: case 117: case 118: return 1;
    case 26: case 32: return c[it_bluecard] || c[it_blueskull] ? 1 : 2;
    case 27: case 34: return c[it_yellowcard] || c[it_yellowskull] ? 1 : 2;
    case 28: case 33: return c[it_redcard] || c[it_redskull] ? 1 : 2;
    }
    return 0;
}

static boolean nav_line(line_t *ld)
{
    if (box[BOXRIGHT] <= ld->bbox[BOXLEFT] || box[BOXLEFT] >= ld->bbox[BOXRIGHT]
        || box[BOXTOP] <= ld->bbox[BOXBOTTOM] || box[BOXBOTTOM] >= ld->bbox[BOXTOP])
        return true;
    if (P_BoxOnLineSide(box, ld) != -1) return true;
    if (!ld->backsector || (ld->flags & ML_BLOCKING)) return false;
    if (hand_door(ld->special) == 2) return false;
    P_LineOpening(ld);
    if (openbottom > cf) cf = openbottom;
    if (!doorsec[ld->frontsector - sectors] && !doorsec[ld->backsector - sectors] && opentop < cc) cc = opentop;
    return true;
}
static int cell_at(fixed_t x, fixed_t y)
{
    int cx = (((x - FRACUNIT / 2) >> FRACBITS) - nx0) >> 5, cy = (((y - FRACUNIT / 2) >> FRACBITS) - ny0) >> 5;
    if (cx < 1 || cy < 1 || cx >= nw - 1 || cy >= nh - 1) return -1;
    return cy * nw + cx;
}
/* Cells are shifted by half a unit: walls sit on whole units, so each one falls inside a cell, never between two. */
static fixed_t cell_x(int c) { return ((nx0 + (c % nw) * CELL + CELL / 2) << FRACBITS) + FRACUNIT / 2; }
static fixed_t cell_y(int c) { return ((ny0 + (c / nw) * CELL + CELL / 2) << FRACBITS) + FRACUNIT / 2; }

static int hurts(int special) { return special == 5 || special == 7 || special == 16 || special == 4 || special == 11; }

static int lab(void);
static int water = 0x7fff; /* the first of the four pictures of open water; it does no harm, but a lady has a dress to think of */
static int walkable(int c)
{
    if (nkind[c]) return nkind[c] == WALK;
    fixed_t x = cell_x(c), y = cell_y(c), r = 16 * FRACUNIT - 1;
    subsector_t *ss = R_PointInSubsector(x, y);
    sector_t *s = ss->sector;
    for (int i = 0; i < ss->numlines; i++) /* behind the walls there is nothing to stand on */
        if (R_PointOnSegSide(x, y, &segs[ss->firstline + i])) { nkind[c] = WALL; return 0; }
    box[BOXTOP] = y + r; box[BOXBOTTOM] = y - r; box[BOXRIGHT] = x + r; box[BOXLEFT] = x - r;
    cf = s->floorheight;
    cc = doorsec[s - sectors] ? 0x7fff0000 : s->ceilingheight;
    validcount++;
    int ok = 1;
    for (int bx = (box[BOXLEFT] - bmaporgx) >> MAPBLOCKSHIFT; ok && bx <= (box[BOXRIGHT] - bmaporgx) >> MAPBLOCKSHIFT; bx++)
        for (int by = (box[BOXBOTTOM] - bmaporgy) >> MAPBLOCKSHIFT; ok && by <= (box[BOXTOP] - bmaporgy) >> MAPBLOCKSHIFT; by++)
            ok = P_BlockLinesIterator(bx, by, nav_line);
    nfloor[c] = cf >> FRACBITS;
    nceil[c] = cc >> FRACBITS > 32000 ? 32000 : cc >> FRACBITS;
    nhurt[c] = hurts(s->special) ? 1 : s->floorpic >= water && s->floorpic < water + 4 ? 3 : 0;
    ok = ok && nceil[c] - nfloor[c] >= 56;
    nkind[c] = ok ? WALK : WALL;
    return ok;
}
static int passes(int a, int b) /* both walkable: can one step from a to b? */
{
    int f = nfloor[a] > nfloor[b] ? nfloor[a] : nfloor[b], t = nceil[a] < nceil[b] ? nceil[a] : nceil[b];
    return nfloor[b] - nfloor[a] <= 24 && t - f >= 56;
}
static int step(int c, int d, int back) /* neighbour in direction d if one can go there (or come from there), else -1 */
{
    int n = c + DY[d] * nw + DX[d];
    if (n < nw || n >= nw * (nh - 1) || !walkable(n)) return -1;
    if (d >= 4 && !(walkable(c + DX[d]) && walkable(c + DY[d] * nw))) return -1;
    return (back ? passes(n, c) : passes(c, n)) ? n : -1;
}

/* Distance to the exit from everywhere, walking backwards from it. Drawn beside the old map, a piece per tic if need be. */
static unsigned short exitd2[NAVMAX], equeue[NAVMAX];
static int eh, et, remapping;
static void exit_map_start(void)
{
    if (exit_cell < 0) return;
    unbump();
    memset(exitd2, 0, nw * nh * sizeof *exitd2);
    exitd2[exit_cell] = 1;
    equeue[0] = exit_cell;
    eh = 0; et = 1;
    remapping = 1;
}
static void exit_map_step(int budget)
{
    while (remapping && budget-- > 0) {
        if (eh == et) { memcpy(exitd, exitd2, nw * nh * sizeof *exitd); remapping = 0; return; }
        int c = equeue[eh++];
        for (int d = 0; d < 8; d++) {
            int n = step(c, d, 1);
            if (n >= 0 && !exitd2[n]) { exitd2[n] = exitd2[c] + (nhurt[n] ? 6 : 1); equeue[et++] = n; }
        }
    }
}
static void exit_map(void) { exit_map_start(); while (remapping) exit_map_step(1000); }
static void nav_build(void)
{
    mobj_t *me = players[consoleplayer].mo;
    int x0 = 32767, y0 = 32767, x1 = -32768, y1 = -32768;
    nav_map = gameepisode * 16 + gamemap;
    nav_cards = have_cards();
    if (lab() && W_CheckNumForName("FWATER1") >= 0) water = R_FlatNumForName("FWATER1");
    for (int i = 0; i < numvertexes; i++) {
        int x = vertexes[i].x >> FRACBITS, y = vertexes[i].y >> FRACBITS;
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
    }
    nx0 = x0 - 64; ny0 = y0 - 64;
    nw = (x1 - nx0 + 96) / CELL + 1; nh = (y1 - ny0 + 96) / CELL + 1;
    nav_ok = nw * nh <= NAVMAX && numsectors <= 1024;
    if (!nav_ok) return;
    memset(nkind, 0, sizeof nkind);
    memset(exitd, 0, sizeof exitd);
    memset(mark, 0, sizeof mark);
    memset(doorsec, 0, sizeof doorsec);
    memset(bump, 0, sizeof bump);
    stamp = 0;
    line_t *ex = NULL;
    for (int i = 0; i < numlines; i++) {
        if (hand_door(lines[i].special) && lines[i].backsector) doorsec[lines[i].backsector - sectors] = 1;
        if (lines[i].special == 11 || lines[i].special == 52) ex = &lines[i];
    }
    for (thinker_t *t = thinkercap.next; t != &thinkercap; t = t->next) { /* lamps, pillars, candelabras */
        mobj_t *m = (mobj_t *)t;
        if (t->function.acp1 != (actionf_p1)P_MobjThinker || !(m->flags & MF_SOLID) || (m->flags & MF_SHOOTABLE)) continue;
        int c = cell_at(m->x, m->y);
        for (int j = -2; c >= 0 && j <= 2; j++)
            for (int i = -2; i <= 2; i++) {
                int n = c + j * nw + i;
                if (n > 0 && n < nw * nh && abs(cell_x(n) - m->x) < m->radius + 16 * FRACUNIT && abs(cell_y(n) - m->y) < m->radius + 16 * FRACUNIT) nkind[n] = WALL;
            }
    }
    start_cell = cell_at(me->x, me->y);
    exit_cell = -1;
    if (ex) { /* stand a step in front of the exit line */
        fixed_t mx = ex->v1->x / 2 + ex->v2->x / 2, my = ex->v1->y / 2 + ex->v2->y / 2;
        angle_t a = (R_PointToAngle2(ex->v1->x, ex->v1->y, ex->v2->x, ex->v2->y) - ANG90) >> ANGLETOFINESHIFT;
        for (int d = 20; d < 72 && exit_cell < 0; d += 8) {
            int c = cell_at(mx + d * finecosine[a], my + d * finesine[a]);
            if (c >= 0 && walkable(c)) exit_cell = c;
        }
    }
    exit_map();
}

/* --------------------------------------------------- goals and paths ---- */
enum { G_NONE, G_EXIT, G_EXPLORE, G_THING, G_HOLD, G_BACK, G_DROP };
enum { S_NONE, S_GOING, S_THERE, S_NOWAY, S_GONE, S_OFF }; /* S_OFF: dead, or between levels. Her reflexes let go of everything */
#define PATHMAX 512
static unsigned short path[PATHMAX];
static int wading, plen, ppos, planning, qh, qt, pass_hurt, plan_from, plan_age, goal_cell, goal_seq_seen, still;
static mobj_t *ids[16], *target; /* what the last report called E1.. I1.. B1.. */
static fixed_t hold_x, hold_y, last_x, last_y, tx, ty;
static struct { mobj_t *m; int until; } nogo[8]; /* things not worth naming for a while */
static int nogo_n;
static mobj_t *chased;
static int chase_t, chase_best, chase_hp;
static void give_up(int secs) /* no way to that thing, or it isn't worth the trouble */
{
    if (target) { nogo[nogo_n].m = target; nogo[nogo_n].until = gametic + 35 * secs; nogo_n = (nogo_n + 1) & 7; }
    planning = plen = chase_t = 0;
    chased = NULL;
    MB->status = S_NOWAY;
}

static int exists(mobj_t *m)
{
    for (thinker_t *t = thinkercap.next; t != &thinkercap; t = t->next)
        if (t == (thinker_t *)m) return t->function.acp1 == (actionf_p1)P_MobjThinker;
    return 0;
}
static int coarse(int c) { return ((c / nw) >> 2 & 127) * 128 + ((c % nw) >> 2 & 127); }

static int cell_near(fixed_t x, fixed_t y)
{
    int c = cell_at(x, y), best = -1, bd = 0x7fffffff;
    if (c < 0 || walkable(c)) return c;
    for (int r = 1; r <= 2 && best < 0; r++)
        for (int j = -r; j <= r; j++)
            for (int i = -r; i <= r; i++) {
                int n = c + j * nw + i;
                if ((abs(i) != r && abs(j) != r) || n <= nw || n >= nw * (nh - 1) || !walkable(n)) continue;
                int d = P_AproxDistance(cell_x(n) - x, cell_y(n) - y);
                if (d < bd) { bd = d; best = n; }
            }
    return best;
}
static void plan_start(int c, int hurt)
{
    if (++stamp == 65535) { memset(mark, 0, sizeof mark); stamp = 1; }
    plan_from = c;
    pass_hurt = hurt;
    qh = qt = 0;
    mark[c] = stamp;
    from[c] = 8;
    queue[qt++] = c;
    planning = 1;
}
static fixed_t anchor_x, anchor_y;
static int anchor_t, detour, detour_t;
static int soaks(int c) { return nhurt[c] && nhurt[c] != 2; } /* the bayou, or worse. Pine-Sol (2) is only slippery */
static int known(int c) { return seen[coarse(c)] && (!again || been[coarse(c)]); }
static int plan_done(int c)
{
    if (detour) return c == detour;
    if (MB->goal_kind == G_EXPLORE) return !known(c) && !(soaks(c) && lab());
    return c == goal_cell;
}
static void plan_step(int budget)
{
    while (planning && budget-- > 0) {
        if (qh == qt) {
            if (unbump()) { plan_start(plan_from, pass_hurt); continue; }
            int tour = MB->goal_kind == G_EXPLORE && lab();
            if (!pass_hurt) { plan_start(plan_from, tour ? 2 : 1); continue; } /* no dry way: go through the slime, or on the tour only over the Pine-Sol */
            if (tour && !detour && !again) { again = 1; plan_start(plan_from, 0); continue; }
            if (MB->goal_kind == G_THING && target && !(target->flags & MF_COUNTKILL)) { give_up(30); return; }
            planning = plen = 0;
            MB->status = S_NOWAY;
            return;
        }
        int c = queue[qh++];
        if (plan_done(c)) {
            int n = 0;
            for (int k = c; from[k] != 8 && n < 4096; k -= DY[from[k]] * nw + DX[from[k]]) n++;
            if (MB->goal_kind == G_THING && target && target->type == MT_BARREL && !detour && n > 24
                && n > 2 * (P_AproxDistance(cell_x(c) - cell_x(plan_from), cell_y(c) - cell_y(plan_from)) >> FRACBITS) / CELL) { give_up(90); return; } /* across the pond: let it be */
            plen = n + 1 < PATHMAX ? n + 1 : PATHMAX;
            for (int k = c, i = n; i >= 0; i--) {
                if (i < PATHMAX) path[i] = k;
                if (from[k] != 8) k -= DY[from[k]] * nw + DX[from[k]];
            }
            ppos = 0;
            planning = 0;
            plan_age = 0;
            MB->status = S_GOING;
            MB->plan_seq++;
            return;
        }
        for (int d = 0; d < 8; d++) {
            int n = step(c, d, 0);
            if (n >= 0 && mark[n] != stamp && (pass_hurt == 1 || !nhurt[n] || soaks(c) || (!soaks(n) && (pass_hurt || nhurt[c])))) {
                mark[n] = stamp;
                from[n] = d;
                queue[qt++] = n;
            }
        }
    }
}
/* Follow the exit map downhill; no search needed. */
static void path_to_exit(int c)
{
    plen = 0;
    while (c >= 0 && exitd[c] && plen < PATHMAX) {
        path[plen++] = c;
        if (c == exit_cell) break;
        int best = -1, bd = exitd[c];
        for (int d = 0; d < 8; d++) {
            int n = step(c, d, 0);
            if (n >= 0 && exitd[n] && exitd[n] < bd) { bd = exitd[n]; best = n; }
        }
        c = best;
    }
    ppos = 0;
    plan_age = 0;
    MB->status = plen ? S_GOING : S_NOWAY;
    MB->plan_seq++;
}
static int straight(fixed_t x, fixed_t y, int c) /* can one walk straight from here to cell c? */
{
    fixed_t gx = cell_x(c), gy = cell_y(c);
    int n = (P_AproxDistance(gx - x, gy - y) >> FRACBITS) / 20 + 1, a = cell_at(x, y);
    fixed_t sx = (gx - x) / n, sy = (gy - y) / n;
    int wet = a >= 0 && nhurt[a];
    while (n-- > 0) {
        x += sx; y += sy;
        int b = cell_at(x, y);
        if (b < 0 || !walkable(b) || (a >= 0 && a != b && nkind[a] == WALK && !passes(a, b)) || (nhurt[b] && !wet)) return 0;
        a = b;
    }
    return 1;
}

static mobj_t *foe[4];
static void bumped(mobj_t *me) /* walking but not getting anywhere: remember the spot as blocked for a while */
{
    angle_t a = R_PointToAngle2(me->x, me->y, cell_x(path[ppos]), cell_y(path[ppos])) >> ANGLETOFINESHIFT;
    for (int d = 28; d <= 44; d += 16) {
        int c = cell_at(me->x + d * finecosine[a], me->y + d * finesine[a]);
        if (c < 0 || nkind[c] != WALK || (exitd[c] && exitd[c] < 7) || doorsec[R_PointInSubsector(cell_x(c), cell_y(c))->sector - sectors]) continue;
        for (int i = 0; i < 8; i++)
            if (!bump[i].until) { bump[i].c = c; bump[i].until = gametic + 35 * 12; nkind[c] = WALL; break; }
    }
    plen = planning = still = 0;
}

static void follow(mobj_t *me)
{
    for (int i = 0; i < 8; i++)
        if (bump[i].until && gametic > bump[i].until) { bump[i].until = 0; nkind[bump[i].c] = WALK; }
    int here = cell_near(me->x, me->y), kind = MB->goal_kind;
    if (here < 0) return;
    if (MB->goal_seq != goal_seq_seen) {
        goal_seq_seen = MB->goal_seq;
        planning = plen = still = detour = 0;
        if (kind == G_DROP) { give_up(90); MB->goal_kind = kind = G_EXIT; }
        MB->status = S_NONE;
        target = kind == G_THING && MB->goal_arg < 16 ? ids[MB->goal_arg] : NULL;
        hold_x = me->x; hold_y = me->y;
        plan_age = 9999;
    }
    if (kind == G_NONE || MB->status == S_GONE || (MB->status == S_THERE && kind != G_HOLD)) { plen = 0; return; }
    goal_cell = -1;
    if (kind == G_THING) {
        if (!target || !exists(target) || ((target->flags & MF_SHOOTABLE) && target->health <= 0) || !(target->flags & (MF_SHOOTABLE | MF_SPECIAL))) {
            MB->status = S_GONE; /* dead, or picked up */
            target = NULL;
            plen = planning = 0;
            return;
        }
        tx = target->x; ty = target->y;
        goal_cell = cell_near(tx, ty);
        /* no nearer to it and no hit on it for a while: something else, please */
        int left = plen && !detour ? plen - ppos : 9999;
        if (target != chased || left + 1 < chase_best || target->health < chase_hp) {
            chase_t = target == chased ? 0 : -35;
            chase_best = target == chased ? left : 9999;
            chased = target; chase_hp = target->health;
        } else if (++chase_t > 35 * (target->type == MT_BARREL ? 7 : 14)) { give_up(target->flags & MF_COUNTKILL ? 12 : 90); return; }
    } else if (kind == G_HOLD) {
        tx = hold_x; ty = hold_y;
        goal_cell = cell_near(tx, ty);
    } else if (kind == G_BACK) {
        goal_cell = start_cell;
    } else if (kind == G_EXIT) goal_cell = exit_cell;

    /* getting nowhere for a while: take a few steps somewhere else and try again from there */
    if (P_AproxDistance(me->x - anchor_x, me->y - anchor_y) > 110 * FRACUNIT || foe[0] || kind == G_HOLD || (!plen && !detour)) {
        anchor_x = me->x; anchor_y = me->y; anchor_t = gametic;
    } else if (!detour && gametic - anchor_t > 35 * 5) {
        unsigned r = gametic * 2654435761u + me->x;
        for (int i = 0; i < 40 && !detour; i++) {
            r = r * 1103515245u + 12345u;
            int dx = (int)(r >> 16) % 13 - 6, dy = (int)(r >> 21) % 13 - 6, c = here + dy * nw + dx;
            if (abs(dx) + abs(dy) > 3 && c > nw && c < nw * (nh - 1) && nkind[c] == WALK && !nhurt[c]) detour = c;
        }
        detour_t = gametic;
        plen = planning = 0; plan_age = 9999;
    }
    if (detour && (gametic - detour_t > 35 * 3 || P_AproxDistance(cell_x(detour) - me->x, cell_y(detour) - me->y) < 40 * FRACUNIT)) {
        detour = plen = planning = 0; plan_age = 9999;
        anchor_x = me->x; anchor_y = me->y; anchor_t = gametic;
    }
    if (detour) goal_cell = detour;

    int moved = P_AproxDistance(me->x - last_x, me->y - last_y) >> FRACBITS;
    ticcmd_t *cmd = &players[consoleplayer].cmd;
    if (moved > 48) { last_x = me->x; last_y = me->y; still = 0; } else if (cmd->forwardmove || cmd->sidemove) still++; /* pushing, going nowhere */
    if (still > 40 && plen && !foe[0] && kind != G_HOLD && !MB->sense[11]) bumped(me);
    int off = plen ? P_AproxDistance(cell_x(path[ppos]) - me->x, cell_y(path[ppos]) - me->y) >> FRACBITS : 9999;
    int strayed = plen && plen > ppos && goal_cell >= 0 && kind == G_THING && !detour && plan_age > 50
        && P_AproxDistance(cell_x(path[plen - 1]) - tx, cell_y(path[plen - 1]) - ty) > 96 * FRACUNIT;
    plan_age++;
    if (!planning && (!plen || off > 160 || strayed || (still > 70 && plan_age > 70)) && (MB->status != S_NOWAY || plan_age > 70)) {
        wading = kind == G_EXPLORE && lab() && soaks(here) && !detour && exitd[here]; /* slipped into the water: out of it the way she would leave, not on to the next raft */
        if (wading || (kind == G_EXIT && !detour && exitd[here])) path_to_exit(here);
        if (wading || (kind == G_EXIT && !detour && plen && path[plen - 1] == exit_cell)) ;
        else if (goal_cell >= 0 || kind == G_EXPLORE) plan_start(here, soaks(here)), plan_age = 0;
        else MB->status = S_NOWAY, plan_age = 0;
    }
    plan_step(400);
    if (wading && !soaks(here)) wading = plen = 0; /* dry again: look around from here */

    /* move along the path: aim for the farthest point one can walk to directly */
    for (int k = 0; k < 3 && plen && ppos + 1 < plen; k++) {
        int j = ppos + 1, at = P_AproxDistance(cell_x(path[ppos]) - me->x, cell_y(path[ppos]) - me->y) < 34 * FRACUNIT;
        if (!at && (P_AproxDistance(cell_x(path[j]) - me->x, cell_y(path[j]) - me->y) > 224 * FRACUNIT || !straight(me->x, me->y, path[j]))) break;
        ppos = j; /* standing on one step of the way, the next one is always all right, wet or not */
        if (at) break;
    }
    if (plen && ppos == plen - 1 && !detour) {
        fixed_t gx = kind == G_THING || kind == G_HOLD ? tx : cell_x(path[ppos]), gy = kind == G_THING || kind == G_HOLD ? ty : cell_y(path[ppos]);
        int d = P_AproxDistance(gx - me->x, gy - me->y) >> FRACBITS;
        if (kind == G_EXPLORE ? known(path[ppos]) || d < 48 : kind == G_THING ? 0 : kind == G_EXIT ? 0 : d < 40) MB->status = S_THERE;
    }
}

/* ------------------------------------------------------------ senses ---- */
#define ONE 256
static int hit_dist, hit_range;
static boolean ray_line(intercept_t *in)
{
    if (!in->isaline) { /* furniture and barrels are in the way too */
        int f = in->d.thing->flags;
        if (!(f & MF_SOLID) || (f & MF_COUNTKILL) || in->d.thing == players[consoleplayer].mo) return true;
    } else {
        line_t *li = in->d.line;
        if ((li->flags & ML_TWOSIDED) && !(li->flags & ML_BLOCKING)) {
            P_LineOpening(li);
            if (openrange >= 56 * FRACUNIT && openbottom - players[consoleplayer].mo->z <= 24 * FRACUNIT) return true;
        }
    }
    hit_dist = FixedMul(hit_range << FRACBITS, in->frac) >> FRACBITS;
    return false;
}
static int use_hint;
static boolean use_line(intercept_t *in) /* what would the use key reach? (as P_UseLines does) */
{
    line_t *li = in->d.line;
    if (!li->special) {
        P_LineOpening(li);
        return openrange > 0;
    }
    if (hand_door(li->special) == 1 && li->backsector) {
        sector_t *s = li->backsector;
        if (!s->specialdata && s->ceilingheight - s->floorheight < 56 * FRACUNIT) use_hint = 1;
    } else if (!hand_door(li->special) && (li->special == 11 || li->special == 103 || li->special == 9 || li->special == 62 || li->special == 63))
        use_hint = 1;
    return false;
}
static int clip(int v, int lim) { return v > lim ? lim : v < -lim ? -lim : v; }

static void polar(mobj_t *me, fixed_t x, fixed_t y, short *o, int far) /* cos, sin, fine bearing, distance */
{
    angle_t a = R_PointToAngle2(me->x, me->y, x, y) - me->angle;
    o[0] = finecosine[a >> ANGLETOFINESHIFT] >> 8;
    o[1] = finesine[a >> ANGLETOFINESHIFT] >> 8;
    o[2] = clip((int)a / 372827, ONE); /* 256 = 8 degrees */
    int d = P_AproxDistance(x - me->x, y - me->y) >> FRACBITS;
    o[3] = d >= far ? ONE : d * ONE / far;
}
static int useful(mobj_t *m, player_t *p)
{
    switch (m->sprite) {
    case SPR_STIM: case SPR_MEDI: return p->health < 100;
    case SPR_BON1: return p->health < 200;
    case SPR_BON2: return p->armorpoints < 200;
    case SPR_ARM1: return p->armorpoints < 100;
    case SPR_ARM2: return p->armorpoints < 200;
    case SPR_CLIP: case SPR_AMMO: return p->ammo[am_clip] < p->maxammo[am_clip];
    case SPR_SHEL: case SPR_SBOX: return p->ammo[am_shell] < p->maxammo[am_shell];
    case SPR_SHOT: return !p->weaponowned[wp_shotgun] || p->ammo[am_shell] < p->maxammo[am_shell];
    case SPR_MGUN: return !p->weaponowned[wp_chaingun] || p->ammo[am_clip] < p->maxammo[am_clip];
    case SPR_SOUL: case SPR_PINV: case SPR_PSTR: case SPR_SUIT: case SPR_BPAK: case SPR_CSAW: case SPR_LAUN:
    case SPR_BKEY: case SPR_RKEY: case SPR_YKEY: return 1;
    default: return 0;
    }
}
int mind_useful(mobj_t *m) { return useful(m, &players[consoleplayer]); }

/* ---- what one keeps in mind: who was there a moment ago, and where one could duck ---- */
#define NMEM 6
static struct { mobj_t *m; fixed_t x, y, z; int at; } mem[NMEM];
static void remember(mobj_t *m)
{
    int o = 0;
    for (int i = 0; i < NMEM; i++) {
        if (mem[i].m == m) { o = i; break; }
        if (mem[o].m && (!mem[i].m || mem[i].at < mem[o].at)) o = i;
    }
    mem[o].m = m; mem[o].x = m->x; mem[o].y = m->y; mem[o].z = m->z; mem[o].at = gametic;
}
static int posture(mobj_t *m) /* 256 = weapon up, about to fire; -256 = reeling from a hit */
{
    int st = m->state - states, a = m->info->missilestate ? m->info->missilestate : m->info->meleestate;
    if (st >= m->info->painstate && st < m->info->deathstate) return -ONE;
    return a && st >= a && st < m->info->painstate ? ONE : 0;
}
static mobj_t probe, ghost[3];
static int hides(mobj_t *me, fixed_t x, fixed_t y, mobj_t **who, int n) /* how many of them could not see me there? */
{
    int k = 0;
    probe.x = x; probe.y = y; probe.height = me->height;
    probe.subsector = R_PointInSubsector(x, y);
    probe.z = probe.subsector->sector->floorheight;
    for (int i = 0; i < n; i++) k += !P_CheckSight(who[i], &probe);
    return k * ONE / n;
}

static void sense(player_t *p)
{
    mobj_t *me = p->mo, *shot[2] = {0}, *item = NULL;
    static short cover[16];
    static int half;
    int room[16], inview = 0;
    short s[NSENSE];
    memset(s, 0, sizeof s);
    int am = weaponinfo[p->readyweapon].ammo, gun = p->readyweapon;
    s[0] = clip(p->health * ONE / 100, 2 * ONE);
    s[1] = clip(p->armorpoints * ONE / 100, 2 * ONE);
    s[2] = am == am_noammo ? ONE : clip(p->ammo[am] * ONE / 40, ONE);
    s[3 + (gun == wp_fist || gun == wp_chainsaw ? 0 : gun == wp_pistol ? 1 : gun == wp_shotgun ? 2 : 3)] = ONE;
    s[7] = p->psprites[ps_weapon].state == &states[weaponinfo[gun].readystate] ? ONE : 0;
    fixed_t c = finecosine[me->angle >> ANGLETOFINESHIFT], sn = finesine[me->angle >> ANGLETOFINESHIFT];
    s[8] = clip((FixedMul(me->momx, c) + FixedMul(me->momy, sn)) >> 12, 2 * ONE);
    s[9] = clip((FixedMul(me->momx, sn) - FixedMul(me->momy, c)) >> 12, 2 * ONE);
    s[10] = clip(p->damagecount * 8, ONE);
    use_hint = 0;
    P_PathTraverse(me->x, me->y, me->x + 60 * c, me->y + 60 * sn, PT_ADDLINES, use_line);
    s[11] = use_hint * ONE;
    s[12] = hurts(me->subsector->sector->special) ? ONE : 0;
    s[13] = clip((me->subsector->sector->ceilingheight - me->z) >> 15, ONE);

    if (plen) {
        int last = ppos == plen - 1, exact = last && (MB->goal_kind == G_THING || MB->goal_kind == G_HOLD);
        fixed_t gx = exact ? tx : cell_x(path[ppos]), gy = exact ? ty : cell_y(path[ppos]);
        if (last && MB->goal_kind == G_EXIT) { /* at the switch: look at the switch, not at the floor */
            for (int i = 0; i < numlines; i++)
                if (lines[i].special == 11) { gx = lines[i].v1->x / 2 + lines[i].v2->x / 2; gy = lines[i].v1->y / 2 + lines[i].v2->y / 2; }
        }
        s[14] = ONE;
        polar(me, gx, gy, s + 15, 256);
        s[19] = clip((plen - ppos) * 4, ONE);
        int j = ppos + 6 < plen ? ppos + 6 : plen - 1;
        short q[4];
        polar(me, cell_x(path[j]), cell_y(path[j]), q, 256);
        s[20] = q[0]; s[21] = q[1];
    }
    s[22] = MB->goal_kind == G_THING && target && (target->flags & MF_SHOOTABLE) ? ONE : 0;
    s[23] = MB->goal_kind == G_THING && !s[22] ? ONE : 0;
    s[24] = MB->goal_kind == G_HOLD ? ONE : 0;
    s[25] = MB->goal_kind == G_EXIT ? ONE : 0;
    if (s[22] && P_CheckSight(me, target)) { s[26] = ONE; polar(me, target->x, target->y, s + 27, 1024); }
    s[31] = MB->stance == 0 ? ONE : 0; /* fight */
    s[32] = MB->stance == 1 ? ONE : 0; /* evade */
    s[33] = MB->stance == 2 ? ONE : 0; /* hold fire */

    int cp = cell_near(me->x, me->y);
    cp = coarse(cp < 0 ? start_cell : cp);
    seen[cp] = 1;
    for (int j = -128; j <= 128; j += 128) for (int i = -1; i <= 1; i++) been[(cp + j + i) & 16383] = 1;
    for (int i = 0; i < 16; i++) {
        angle_t a = (me->angle + (angle_t)i * (ANG45 / 2)) >> ANGLETOFINESHIFT;
        hit_range = hit_dist = 512;
        P_PathTraverse(me->x, me->y, me->x + 512 * finecosine[a], me->y + 512 * finesine[a], PT_ADDLINES | PT_ADDTHINGS, ray_line);
        s[34 + i] = hit_dist / 2;
        room[i] = hit_dist;
        for (int d = 96; d < hit_dist && d <= 320; d += 112) {
            int k = cell_at(me->x + d * finecosine[a], me->y + d * finesine[a]);
            if (k >= 0) seen[coarse(k)] = 1;
        }
    }

    int fd[4], nf = 0, checks = 0, sd[2] = {600, 600}, idist = 320;
    for (thinker_t *t = thinkercap.next; t != &thinkercap; t = t->next) {
        mobj_t *m = (mobj_t *)t;
        if (t->function.acp1 != (actionf_p1)P_MobjThinker || m == me) continue;
        int d = P_AproxDistance(m->x - me->x, m->y - me->y) >> FRACBITS;
        if ((m->flags & MF_COUNTKILL) && m->health > 0) {
            if (d > 1800 || checks >= 16) continue;
            checks++;
            if (!P_CheckSight(me, m)) continue;
            inview++;
            if (nf == 4 && d >= fd[3]) continue;
            int i = nf < 4 ? nf++ : 3;
            for (; i > 0 && fd[i - 1] > d; i--) { foe[i] = foe[i - 1]; fd[i] = fd[i - 1]; }
            foe[i] = m; fd[i] = d;
        } else if ((m->flags & MF_MISSILE) && m->target != me) {
            if (d < sd[0]) { sd[1] = sd[0]; shot[1] = shot[0]; sd[0] = d; shot[0] = m; }
            else if (d < sd[1]) { sd[1] = d; shot[1] = m; }
        } else if ((m->flags & MF_SPECIAL) && d < idist && useful(m, p) && P_CheckSight(me, m)) { idist = d; item = m; }
    }
    for (int i = nf; i < 4; i++) foe[i] = NULL;
    for (int i = 0; i < nf; i++) {
        short *o = s + 50 + 8 * i;
        o[0] = ONE;
        polar(me, foe[i]->x, foe[i]->y, o + 1, 1024);
        o[5] = fd[i] < 256 ? ONE - fd[i] : 0;
        o[6] = foe[i]->type == MT_POSSESSED || foe[i]->type == MT_SHOTGUY ? ONE : 0;
        o[7] = foe[i]->target == me ? ONE : 0;
        s[114 + i] = posture(foe[i]);
        remember(foe[i]);
    }
    s[113] = clip(inview * 32, ONE);

    /* those out of sight now, nearest first */
    mobj_t *threat[4];
    int nt = 0, md[3], nm = 0, mi[3];
    for (int i = 0; i < NMEM; i++) {
        if (!mem[i].m) continue;
        if (mem[i].m->health <= 0 || gametic - mem[i].at > 350) { mem[i].m = NULL; continue; }
        if (mem[i].at == gametic) continue;
        int d = P_AproxDistance(mem[i].x - me->x, mem[i].y - me->y) >> FRACBITS;
        if (nm == 3 && d >= md[2]) continue;
        int k = nm < 3 ? nm++ : 2;
        for (; k > 0 && md[k - 1] > d; k--) { md[k] = md[k - 1]; mi[k] = mi[k - 1]; }
        md[k] = d; mi[k] = i;
    }
    for (int i = 0; i < nm; i++) {
        short *o = s + 98 + 5 * i, q[4];
        polar(me, mem[mi[i]].x, mem[mi[i]].y, q, 1024);
        o[0] = ONE; o[1] = q[0]; o[2] = q[1]; o[3] = q[3];
        o[4] = (gametic - mem[mi[i]].at) * ONE / 350;
    }
    for (int i = 0; i < nf; i++) threat[nt++] = foe[i];
    for (int i = 0; !nf && i < nm; i++) {
        mobj_t *g = &ghost[i];
        g->x = mem[mi[i]].x; g->y = mem[mi[i]].y; g->z = mem[mi[i]].z; g->height = mem[mi[i]].m->height;
        g->subsector = R_PointInSubsector(g->x, g->y);
        threat[nt++] = g;
    }
    /* cover: two steps and five steps away, in eight directions, half of them each tic */
    if (!nt) memset(cover, 0, sizeof cover);
    else for (int i = half; i < 16; i += 2) {
        int d = i < 8 ? 64 : 160;
        angle_t a = (me->angle + (angle_t)(i & 7) * ANG45) >> ANGLETOFINESHIFT;
        cover[i] = room[(i & 7) * 2] < d + 20 ? 0 : hides(me, me->x + d * finecosine[a], me->y + d * finesine[a], threat, nt);
    }
    half ^= 1;
    for (int i = 0; i < 16; i++) s[118 + i] = cover[i];
    if (p->damagecount && p->attacker && p->attacker != me) { short q[4]; polar(me, p->attacker->x, p->attacker->y, q, 1024); s[134] = q[0]; s[135] = q[1]; }
    for (int i = 0; i < 2; i++) {
        if (!shot[i]) continue;
        short *o = s + 82 + 6 * i, q[4];
        polar(me, shot[i]->x, shot[i]->y, q, 512);
        o[0] = ONE; o[1] = q[0]; o[2] = q[1]; o[3] = q[3];
        /* how far to my side will it pass, and is it coming closer */
        fixed_t rx = (me->x - shot[i]->x) >> 8, ry = (me->y - shot[i]->y) >> 8, vx = shot[i]->momx >> 8, vy = shot[i]->momy >> 8;
        int v = P_AproxDistance(vx, vy) + 1;
        o[4] = clip((rx * (vy >> 4) - ry * (vx >> 4)) / v / 4, ONE);
        o[5] = clip((rx * (vx >> 4) + ry * (vy >> 4)) / v / 32, ONE);
    }
    if (item) { short q[4]; polar(me, item->x, item->y, q, 256); s[94] = ONE; s[95] = q[0]; s[96] = q[1]; s[97] = q[3]; }
    for (int i = 0; i < NSENSE; i++) MB->sense[i] = s[i];
}

/* ---------------------------------------------------- what she is told ---- */
#include "lab.c"
static const char *name_of(mobj_t *m)
{
    if (lab()) switch (m->type) {
    case MT_POSSESSED: return "skynet robot";
    case MT_SHOTGUY: return "smiling skynet robot";
    case MT_TROOP: return "Boris";
    case MT_BRUISER: return "big Boris";
    case MT_BARREL: return "toaster";
    default: break;
    }
    switch (m->type) {
    case MT_POSSESSED: return "zombie";
    case MT_SHOTGUY: return "shotgun guy";
    case MT_TROOP: return "imp";
    case MT_SERGEANT: return "demon";
    case MT_SHADOWS: return "spectre";
    case MT_BRUISER: return "baron";
    case MT_BARREL: return "barrel";
    default: break;
    }
    switch (m->sprite) {
    case SPR_CLIP: case SPR_AMMO: return "bullets";
    case SPR_SHEL: case SPR_SBOX: return "shells";
    case SPR_ROCK: case SPR_BROK: return "rockets";
    case SPR_STIM: return "small medkit";
    case SPR_MEDI: return "medkit";
    case SPR_BON1: return "health bonus";
    case SPR_BON2: return "armor bonus";
    case SPR_ARM1: return "green armor";
    case SPR_ARM2: return "blue armor";
    case SPR_SHOT: return "shotgun";
    case SPR_MGUN: return "chaingun";
    case SPR_LAUN: return "rocket launcher";
    case SPR_CSAW: return "chainsaw";
    case SPR_BPAK: return "backpack";
    case SPR_BKEY: return "blue key";
    case SPR_RKEY: return "red key";
    case SPR_YKEY: return "yellow key";
    default: return NULL;
    }
}
static void list_things(mobj_t *me, int group, const char *title, char tag, int base, int max, int range)
{
    int dist[6], n = 0;
    for (thinker_t *t = thinkercap.next; t != &thinkercap; t = t->next) {
        mobj_t *m = (mobj_t *)t;
        if (t->function.acp1 != (actionf_p1)P_MobjThinker || m == me || !name_of(m)) continue;
        int g = (m->flags & MF_COUNTKILL) && m->health > 0 ? 0 : (m->flags & MF_SPECIAL) ? 1 : m->type == MT_BARREL && m->health > 0 ? 2 : 3;
        if (g != group || (g == 1 && !useful(m, &players[consoleplayer]))) continue;
        int d = P_AproxDistance(m->x - me->x, m->y - me->y) >> FRACBITS;
        if (d > range || (n == max && d >= dist[n - 1]) || !P_CheckSight(me, m)) continue;
        int no = 0;
        for (int k = 0; k < 8; k++) no |= nogo[k].m == m && nogo[k].until > gametic;
        if (no) continue;
        int i = n < max ? n++ : max - 1;
        for (; i > 0 && dist[i - 1] > d; i--) { ids[base + i] = ids[base + i - 1]; dist[i] = dist[i - 1]; }
        ids[base + i] = m; dist[i] = d;
    }
    for (int i = n; i < max; i++) ids[base + i] = NULL;
    if (!n) return;
    printf("%s:", title);
    for (int i = 0; i < n; i++) {
        int deg = (int)(R_PointToAngle2(me->x, me->y, ids[base + i]->x, ids[base + i]->y) - me->angle) / 11930465;
        const char *side = deg > 135 || deg < -135 ? "behind" : deg > 20 ? "left" : deg < -20 ? "right" : "ahead";
        printf("%s %c%d %s %s, %d steps", i ? ";" : "", tag, i + 1, name_of(ids[base + i]), side, dist[i] / 32 + 1);
    }
    printf("\n");
}
void mind_report(void)
{
    static const char *guns[] = {"fists", "pistol", "shotgun", "chaingun", "rocket launcher", "plasma", "bfg", "chainsaw", "super shotgun"};
    player_t *p = &players[consoleplayer];
    mobj_t *me = p->mo;
    if (gamestate != GS_LEVEL || !me) { printf("@no level running\n"); return; }
    int am = weaponinfo[p->readyweapon].ammo;
    printf("@E%dM%d health %d armor %d, holding %s", gameepisode, gamemap, p->health, p->armorpoints, guns[p->readyweapon]);
    if (am != am_noammo) printf(" (%d)", p->ammo[am]);
    else if (!p->ammo[am_clip] && !(p->ammo[am_shell] && p->weaponowned[wp_shotgun])) printf(", no ammo left");
    if (p->weaponowned[wp_shotgun] && p->readyweapon != wp_shotgun) printf(", has shotgun (%d)", p->ammo[am_shell]);
    if (p->weaponowned[wp_chaingun] && p->readyweapon != wp_chaingun) printf(", has chaingun");
    printf(", kills %d of %d\n", p->killcount, totalkills);
    if (p->playerstate == PST_DEAD) printf("you are dead\n");
    list_things(me, 0, "enemies", 'E', 0, 5, 1800);
    list_things(me, 1, "items", 'I', 5, 4, 900);
    list_things(me, 2, lab() ? "exploding toasters" : "barrels", 'B', 9, 2, 700);
    if (lab()) lab_report(me);
    printf("#%d,%d,%d,%d\n", MB->status, plen ? plen - ppos : 0, me->x >> FRACBITS, me->y >> FRACBITS);
}

/* Called after every tic. */
void mind_tic(void)
{
    static int level_seen = -1;
    static void *here; /* a scrap of the level's own memory: Doom throws it away with the level, and sets this to NULL */
    player_t *p = &players[consoleplayer];
    MB->tic = gametic;
    lab_between();
    if (!MB->mind_on || gamestate != GS_LEVEL || !p->mo || p->playerstate != PST_LIVE) { MB->status = S_OFF; return; }
    if (MB->status == S_OFF) { MB->status = S_NONE; goal_seq_seen = -1; }
    if (!here || level_seen != gameepisode * 16 + gamemap) {
        level_seen = gameepisode * 16 + gamemap;
        if (!here) Z_Malloc(4, PU_LEVEL, &here);
        memset(ids, 0, sizeof ids);
        target = NULL;
        memset(seen, 0, sizeof seen);
        memset(been, 0, sizeof been);
        again = 0;
        foe[0] = NULL;
        planning = plen = detour = 0;
        memset(mem, 0, sizeof mem);
        memset(nogo, 0, sizeof nogo);
        chased = NULL;
        goal_seq_seen = -1;
#ifdef NATIVE
        if (nav_map != level_seen || nav_cards != have_cards())
#endif
        nav_build();
        if (lab()) lab_level();
    }
    if (!nav_ok) return;
    if (nav_cards != have_cards()) nav_build();
    follow(p->mo);
    sense(p);
    if (lab()) lab_tic(p);
    MB->path_left = plen && !detour ? plen - ppos : 0;
    for (int i = 0; i < 24; i++) { /* the way ahead, for the on-screen map */
        int j = ppos + i * 2 < plen ? ppos + i * 2 : plen - 1;
        MB->way[i][0] = plen ? cell_x(path[j]) >> FRACBITS : 0;
        MB->way[i][1] = plen ? cell_y(path[j]) >> FRACBITS : 0;
    }
}

#ifdef NATIVE /* only the practice arena uses these */
int mind_random_cell(unsigned r, fixed_t *x, fixed_t *y)
{
    for (int i = 0; i < 4000; i++) {
        int c = (r = r * 1103515245u + 12345u) >> 8 & 0xffffff;
        c %= nw * nh;
        if (nkind[c] == WALK && exitd[c] && !nhurt[c]) { *x = cell_x(c); *y = cell_y(c); return 1; }
    }
    return 0;
}
void mind_set_id(int i, mobj_t *m) { ids[i] = m; }
int mind_exit_dist(mobj_t *me) { int c = cell_near(me->x, me->y); return c < 0 ? 0 : exitd[c]; }
int mind_nav_info(int *w, int *h, int *walk, int *reach)
{
    *w = nw; *h = nh; *walk = *reach = 0;
    for (int i = 0; i < nw * nh; i++) { *walk += nkind[i] == WALK; *reach += exitd[i] > 0; }
    return exit_cell >= 0 ? exitd[start_cell] : -1;
}
#endif
