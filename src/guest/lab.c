/* What goes on in the lab's Doom besides Doom. Part of mind.c, because it all happens on the same map.

   AutomatedJanitor makes his rounds along the level's main way, finds what was left lying about, and mops it up.
   Nothing can hit him and he is in nobody's way. When Elya is close he stops and waits.
   What is left of a robot is fluff and a puppy: the fluff goes, the puppy follows him.
   Where he has mopped it is slippery.
   Boris declares whatever lies near him to be everybody's. Switch him off, and it lies there again.
   The little agents have left their toys about. They squeak, and they hurt. */
#include "s_sound.h"
#include "sounds.h"
#include "w_wad.h"
#include "z_zone.h"

#define JSPEED 3
#define PUPS 10
#define SIGNS 5
#define TRAIL 256 /* where he has been, for the puppies */

#define LOOT 14
#define TOYS 9
#define WETR 64

static struct { mobj_t *flag, *by; int type, had; } loot[LOOT]; /* what Boris has taken */
static struct { mobj_t *m; fixed_t vx, vy; int cell, until; } toy[TOYS];
static struct { mobj_t *pool; int cell, until; } wet[SIGNS];
static int slipping, stepped_on, stepped_at, ntaken;
static mobj_t *jan, *mess, *pup[PUPS], *sign[SIGNS];
static fixed_t trail[TRAIL][2];
static int npup, nsign, thead, jhurry, jdir, jstate, jclock, jsaid, jgoal, jrng, jlast;
enum { ROUNDS, MOPPING, WAITING };

static int lab(void) /* is this the lab's Doom (its own pictures are in the data) or the plain one? */
{
    static int is = -1;
    if (is < 0) is = W_CheckNumForName("ELYAN") >= 0;
    return is;
}
/* The first few levels are Wickmere. After the last of them it all starts again at the front door, a little harder. */
extern wbstartstruct_t wminfo;
static void lab_between(void)
{
    static int tour = -1, seen_it;
    if (tour < 0) {
        const char *t = lab() ? W_CacheLumpName("ELYAN", PU_STATIC) : "";
        tour = strncmp(t, "tour ", 5) ? 0 : t[5] - '0';
    }
    if (gamestate != GS_INTERMISSION) { seen_it = 0; return; }
    if (!seen_it && tour && wminfo.last + 1 == tour) { wminfo.next = 0; if (gameskill < sk_hard) gameskill++; }
    seen_it = 1;
}
static int jrand(int n) { jrng = jrng * 1103515245 + 12345; return (int)((unsigned)jrng >> 16) % n; }

/* A picture standing in the world: no thinking, no bumping into. */
static mobj_t *prop(fixed_t x, fixed_t y, int sprite, int frame)
{
    mobj_t *m = P_SpawnMobj(x, y, ONFLOORZ, MT_PUFF);
    m->sprite = sprite; m->frame = frame; m->tics = -1;
    m->momx = m->momy = m->momz = 0;
    return m;
}
static void put(mobj_t *m, fixed_t x, fixed_t y)
{
    P_UnsetThingPosition(m);
    m->x = x; m->y = y;
    P_SetThingPosition(m);
    fixed_t f = m->subsector->sector->floorheight;
    m->z = abs(f - m->z) > 24 * FRACUNIT ? f : m->z + (f - m->z) / 3; /* stairs, not jumps */
    if (abs(f - m->z) < FRACUNIT) m->z = f;
    m->floorz = m->z;
}
static int toward(mobj_t *m, fixed_t x, fixed_t y, int speed) /* one tic of walking; 1 = there */
{
    fixed_t dx = x - m->x, dy = y - m->y;
    int d = P_AproxDistance(dx, dy) >> FRACBITS;
    if (d <= speed) { put(m, x, y); return 1; }
    put(m, m->x + dx / d * speed, m->y + dy / d * speed);
    return 0;
}
static void forget(mobj_t *gone) /* nobody may hold on to something that is being taken away */
{
    for (thinker_t *t = thinkercap.next; t != &thinkercap; t = t->next) {
        mobj_t *m = (mobj_t *)t;
        if (t->function.acp1 != (actionf_p1)P_MobjThinker) continue;
        if (m->target == gone) m->target = NULL;
        if (m->tracer == gone) m->tracer = NULL;
    }
    for (int i = 0; i < 16; i++) if (ids[i] == gone) ids[i] = NULL;
    for (int i = 0; i < NMEM; i++) if (mem[i].m == gone) mem[i].m = NULL;
    for (int i = 0; i < 4; i++) if (foe[i] == gone) foe[i] = NULL;
    for (int i = 0; i < LOOT; i++) if (loot[i].by == gone) loot[i].by = NULL;
    if (target == gone) { target = NULL; MB->status = S_GONE; plen = planning = 0; }
    if (players[consoleplayer].attacker == gone) players[consoleplayer].attacker = NULL;
}

/* The next stretch of his rounds: some steps up or down the way to the exit, mostly the way Elya went. */
static int stroll(mobj_t *me)
{
    int c = cell_near(jan->x, jan->y), e = cell_near(me->x, me->y);
    if (c < 0 || !exitd[c]) return -1;
    jhurry = 0;
    if (e >= 0 && exitd[e]) {
        int behind = exitd[c] - exitd[e];
        if (abs(behind) > 8 && jrand(5)) jdir = behind > 0 ? -1 : 1;
        jhurry = abs(behind) > 22;
    }
    for (int k = 0; k < 5; k++) {
        int best = -1, bd = exitd[c], first = jrand(8);
        for (int i = 0; i < 8; i++) {
            int n = step(c, (first + i) & 7, jdir > 0);
            if (n >= 0 && exitd[n] && !nhurt[n] && (jdir < 0 ? exitd[n] < bd : exitd[n] > bd)) { bd = exitd[n]; best = n; }
        }
        if (best < 0 || (jdir < 0 && bd < 8)) { jdir = -jdir; break; }
        c = best;
    }
    return c;
}
static void look_for_mess(void)
{
    int bd = 900;
    mess = NULL;
    for (thinker_t *t = thinkercap.next; t != &thinkercap; t = t->next) {
        mobj_t *m = (mobj_t *)t;
        if (t->function.acp1 != (actionf_p1)P_MobjThinker || !(m->flags & MF_CORPSE) || m->tics != -1 || m->player) continue;
        int d = P_AproxDistance(m->x - jan->x, m->y - jan->y) >> FRACBITS;
        if (d < bd && cell_at(m->x, m->y) >= 0 && straight(jan->x, jan->y, cell_near(m->x, m->y))) { bd = d; mess = m; }
    }
}

/* A spot on the floor one had better walk around (or may walk over again). */
static void spot(int c, int bad)
{
    for (int j = -1; c >= 0 && j <= 1; j++)
        for (int i = -1; i <= 1; i++) {
            int n = c + j * nw + i;
            if (nkind[n] == WALK && !(exitd[n] && exitd[n] < 8) && (nhurt[n] == 0 || nhurt[n] == 2)) nhurt[n] = bad ? 2 : 0;
        }
}

/* ---- toys ---- */
static void toys_out(void)
{
    int far = exitd[start_cell], n = 0;
    for (int i = 0; i < 30000 && n < TOYS; i++) {
        int c = (jrand(32768) * 2 + jrand(2)) % (nw * nh), ok = nkind[c] == WALK && !nhurt[c] && exitd[c] > 12 && exitd[c] < far - 8;
        for (int d = 0; ok && d < 8; d++) ok = step(c, d, 0) >= 0 && step(c + DY[d] * nw + DX[d], d, 0) >= 0; /* room to walk around it */
        for (int k = 0; ok && k < n; k++) ok = P_AproxDistance(cell_x(toy[k].cell) - cell_x(c), cell_y(toy[k].cell) - cell_y(c)) > 260 * FRACUNIT;
        if (!ok) continue;
        toy[n].m = prop(cell_x(c), cell_y(c), SPR_VILE, 1 + n % 3);
        toy[n].cell = c; toy[n].until = 0; toy[n].vx = toy[n].vy = 0;
        n++;
    }
    for (int k = 0; k < n; k++) spot(toy[k].cell, 1);
}
static void toys_tic(player_t *p, int dt)
{
    static char *ouch[3] = {"OUCH! A LITTLE AGENT'S UNICORN.", "OUCH! A LITTLE AGENT'S TOY BOT.", "OUCH! A LITTLE AGENT'S BLOCKS."};
    mobj_t *me = p->mo;
    for (int i = 0; i < TOYS; i++) {
        mobj_t *m = toy[i].m;
        if (!m) continue;
        if (toy[i].vx || toy[i].vy) { /* it was kicked: roll a little */
            int c = cell_at(m->x + toy[i].vx * dt, m->y + toy[i].vy * dt);
            if (c >= 0 && walkable(c)) put(m, m->x + toy[i].vx * dt, m->y + toy[i].vy * dt);
            toy[i].vx = toy[i].vx * 7 / 8; toy[i].vy = toy[i].vy * 7 / 8;
            if (abs(toy[i].vx) + abs(toy[i].vy) < FRACUNIT / 2) toy[i].vx = toy[i].vy = 0;
        }
        if (leveltime < toy[i].until || abs(me->z - m->z) > 24 * FRACUNIT || P_AproxDistance(me->x - m->x, me->y - m->y) > 27 * FRACUNIT) continue;
        toy[i].until = leveltime + 70;
        toy[i].vx = me->momx + (jrand(5) - 2) * FRACUNIT; toy[i].vy = me->momy + (jrand(5) - 2) * FRACUNIT;
        S_StartSound(m, sfx_skepch);
        p->message = ouch[(m->frame - 1) % 3];
        stepped_on = m->frame; stepped_at = leveltime;
        if (p->health > 3) P_DamageMobj(me, NULL, NULL, 1);
    }
}

/* ---- the people's things ---- */
static int takes(mobj_t *m) /* keys he leaves: the door has to open for everybody */
{
    return (m->flags & MF_SPECIAL) && m->sprite != SPR_BKEY && m->sprite != SPR_RKEY && m->sprite != SPR_YKEY && mind_useful(m);
}
static void boris_tic(player_t *p, int reach)
{
    for (int i = 0; i < LOOT; i++) {
        if (!loot[i].had || (loot[i].by && loot[i].by->health > 0)) continue;
        P_SpawnMobj(loot[i].flag->x, loot[i].flag->y, ONFLOORZ, loot[i].type); /* it is hers again */
        P_RemoveMobj(loot[i].flag);
        loot[i].had = 0;
        p->message = "BORIS IS OFF THE AIR. HIS LOOT IS LOOSE.";
    }
    for (thinker_t *t = thinkercap.next; t != &thinkercap; t = t->next) {
        mobj_t *b = (mobj_t *)t;
        if (t->function.acp1 != (actionf_p1)P_MobjThinker || b->type != MT_TROOP || b->health <= 0) continue;
        for (thinker_t *u = thinkercap.next; u != &thinkercap; u = u->next) {
            mobj_t *m = (mobj_t *)u;
            if (u->function.acp1 != (actionf_p1)P_MobjThinker || !takes(m) || P_AproxDistance(m->x - b->x, m->y - b->y) > reach * FRACUNIT || !P_CheckSight(b, m)) continue;
            int i = 0;
            while (i < LOOT && loot[i].had) i++;
            if (i == LOOT) return;
            loot[i].had = 1; loot[i].by = b; loot[i].type = m->type;
            fixed_t x = m->x, y = m->y;
            forget(m);
            P_RemoveMobj(m);
            loot[i].flag = prop(x, y, SPR_VILE, 0);
            ntaken++;
            if (leveltime > 70) S_StartSound(b, sfx_bgsit1);
            break; /* one at a time, comrade */
        }
    }
}

/* ---- mopped floors ---- */
static void mopped(fixed_t x, fixed_t y, int n)
{
    int i = n % SIGNS;
    if (wet[i].pool) { P_RemoveMobj(wet[i].pool); spot(wet[i].cell, 0); }
    wet[i].pool = prop(x, y, SPR_VILE, 4);
    wet[i].cell = cell_near(x, y);
    wet[i].until = leveltime + 35 * 45;
    spot(wet[i].cell, 1);
    exit_map_start();
}
static void wet_tic(player_t *p)
{
    mobj_t *me = p->mo;
    int on = 0, dried = 0;
    for (int i = 0; i < SIGNS; i++) {
        if (!wet[i].pool) continue;
        if (leveltime > wet[i].until) { P_RemoveMobj(wet[i].pool); wet[i].pool = NULL; spot(wet[i].cell, 0); dried = 1; continue; }
        on |= P_AproxDistance(me->x - wet[i].pool->x, me->y - wet[i].pool->y) < WETR * FRACUNIT && me->z <= me->floorz;
    }
    if (dried) exit_map_start();
    if (on && abs(me->momx) + abs(me->momy) > 3 * FRACUNIT) { /* the floor gives back what friction took */
        if (!slipping) { p->message = "WHOA! FRESH PINE-SOL!"; S_StartSound(me, sfx_skeswg); }
        slipping = 35;
        if (abs(me->momx) < 20 * FRACUNIT && abs(me->momy) < 20 * FRACUNIT) { me->momx = FixedMul(me->momx, 0x11000); me->momy = FixedMul(me->momy, 0x11000); }
    } else if (slipping) slipping--;
}

static void janitor_level(void) /* a new level: he is somewhere along the way already */
{
    jan = mess = NULL;
    memset(sign, 0, sizeof sign);
    npup = nsign = thead = 0;
    jstate = ROUNDS; jdir = 1; jgoal = -1; jsaid = -999; jlast = leveltime;
    jrng = MB->time_ms + gametic * 77 + 1;
    if (!nav_ok || exit_cell < 0 || !exitd[start_cell]) return;
    int want = exitd[start_cell] * (62 + jrand(30)) / 100;
    for (int i = 0; i < 20000; i++) {
        int c = jrand(32768) * 2 + jrand(2);
        c %= nw * nh;
        if (nkind[c] == WALK && !nhurt[c] && abs(exitd[c] - want) < 6) {
            jan = prop(cell_x(c), cell_y(c), SPR_KEEN, 0);
            for (int k = 0; k < TRAIL; k++) { trail[k][0] = jan->x; trail[k][1] = jan->y; }
            return;
        }
    }
}
static void say(int what, int every)
{
    if (leveltime - jsaid < every) return;
    jsaid = leveltime;
    S_StartSound(jan, what);
}
static void janitor_tic(mobj_t *me)
{
    if (!jan) return;
    int dt = leveltime - jlast;
    if (dt <= 0) return;
    if (dt > 3) dt = 3;
    jlast = leveltime;
    jclock += dt;
    int near = P_AproxDistance(me->x - jan->x, me->y - jan->y) >> FRACBITS, walked = 0;

    if (jstate == MOPPING) {
        static const byte swing[4] = {4, 5, 6, 5};
        jan->frame = swing[jclock / 5 & 3];
        if (jclock / 29 != (jclock - dt) / 29) S_StartSound(jan, sfx_keendt);
        if (jclock > 88 && mess) {
            fixed_t x = mess->x, y = mess->y;
            int robot = mess->sprite == SPR_POSS || mess->sprite == SPR_SPOS;
            forget(mess);
            P_RemoveMobj(mess);
            mess = NULL;
            if (robot && npup < PUPS) pup[npup++] = prop(x, y, SPR_SSWV, 1);
            if (sign[nsign % SIGNS]) P_RemoveMobj(sign[nsign % SIGNS]);
            sign[nsign % SIGNS] = prop(x + 20 * FRACUNIT, y, SPR_SSWV, 0);
            mopped(x, y, nsign);
            nsign++;
            say(sfx_ssdth, 35 * 9);
        }
        if (jclock > 100) { jstate = ROUNDS; jclock = 0; jgoal = -1; }
    } else if (near < 84 && (jstate == WAITING ? jclock < 35 * 5 : jclock > 35 * 4)) { /* he was asked to wait, and he waits */
        if (jstate != WAITING) { jstate = WAITING; jclock = 0; say(sfx_sssit, 35 * 14); }
        jan->frame = 5;
    } else {
        if (jstate == WAITING) { jstate = ROUNDS; jclock = 0; }
        if (!mess && jclock % 24 < dt) {
            look_for_mess();
            if (mess) say(sfx_keenpn, 35 * 8);
        }
        if (mess) {
            walked = 1;
            if (P_AproxDistance(mess->x - jan->x, mess->y - jan->y) < 40 * FRACUNIT || toward(jan, mess->x, mess->y, JSPEED * dt)) { jstate = MOPPING; jclock = 0; walked = 0; }
        } else {
            if (jgoal < 0) jgoal = stroll(me);
            if (jgoal >= 0) { walked = 1; if (toward(jan, cell_x(jgoal), cell_y(jgoal), (JSPEED + 4 * jhurry) * dt)) jgoal = -1; }
        }
        jan->frame = walked ? jclock / 6 & 3 : 5;
    }
    if (walked)
        for (; dt--;) { thead = (thead + 1) & (TRAIL - 1); trail[thead][0] = jan->x; trail[thead][1] = jan->y; }
    for (int i = 0; i < npup; i++) { /* the parade */
        int k = (thead - 14 - 11 * i) & (TRAIL - 1), there = toward(pup[i], trail[k][0], trail[k][1], 10);
        pup[i]->frame = there && !walked ? (leveltime / 9 + i & 1 ? 1 : 2) : 3 + ((leveltime / 4 + i) & 1);
    }
}

/* ---- all of it ---- */
static void lab_level(void)
{
    memset(loot, 0, sizeof loot);
    memset(toy, 0, sizeof toy);
    memset(wet, 0, sizeof wet);
    slipping = stepped_on = ntaken = 0;
    janitor_level();
    for (int i = 0; i < 12; i++) boris_tic(&players[consoleplayer], 200); /* he was here first */
    if (jan) { toys_out(); exit_map(); }
}
static void lab_tic(player_t *p)
{
    static int last;
    int dt = leveltime - last;
    last = leveltime;
    if (dt < 1 || p->playerstate != PST_LIVE) return;
    if (dt > 3) dt = 3;
    exit_map_step(90 * dt);
    toys_tic(p, dt);
    wet_tic(p);
    if (leveltime % 9 < dt) boris_tic(p, 90);
    janitor_tic(p->mo);
}
static void lab_report(mobj_t *me)
{
    static char *toys[] = {"", "toy unicorn", "toy bot", "building blocks"};
    if (hurts(me->subsector->sector->special) && me->z <= me->floorz) printf("standing in the pond, it burns\n");
    else if (slipping) printf("floor: wet with Pine-Sol, slippery\n");
    if (stepped_on && leveltime - stepped_at < 100) printf("just stepped on a little agent's %s\n", toys[stepped_on & 3]);
    int n = 0, taken = 0;
    for (int i = 0; i < LOOT; i++) {
        if (!loot[i].had) continue;
        taken++;
        n += P_AproxDistance(loot[i].flag->x - me->x, loot[i].flag->y - me->y) < 1100 * FRACUNIT && P_CheckSight(me, loot[i].flag);
    }
    if (n) printf("Boris has commandeered %d %s here, switch him off to get %s back\n", n, n > 1 ? "things" : "thing", n > 1 ? "them" : "it");
    if (!jan || P_AproxDistance(jan->x - me->x, jan->y - me->y) > 1100 * FRACUNIT || !P_CheckSight(me, jan)) return;
    int deg = (int)(R_PointToAngle2(me->x, me->y, jan->x, jan->y) - me->angle) / 11930465;
    printf("friend: the janitor %s, %s", deg > 135 || deg < -135 ? "behind" : deg > 20 ? "left" : deg < -20 ? "right" : "ahead",
           jstate == MOPPING ? "mopping up" : jstate == WAITING ? "waiting politely" : "on his rounds");
    if (npup) printf(", %d %s following him", npup, npup > 1 ? "puppies" : "puppy");
    printf("\n");
}
