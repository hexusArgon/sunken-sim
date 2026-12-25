"""Exact float64 OpenCL kernel for Priest fights (Shadow, Discipline, Holy).

One work-item scores one fight: unrank the six items of a chunk (or take explicit pieces), fold the sheet the way
the removed ``sunken_sim.shadow.character`` did for the Priest (talents, glyphs, ESC points and the baked Frenzy /
on-crit attack-speed uptimes included), run the removed ``shadow._fight_events`` for the job's spec (every
Diamond Ring binding) and score the event stream two ways:

* mode 0 - what ``shadow.simulate(...).dps`` returned (item-only scan, talent and glyph choice);
* mode 1 - ``compile_events`` + ``score_compiled``, what ``farm.score._priest`` used to rank ESC points.

Report mode (-DREPORT=1, kernel priest_report) keeps the best binding's sources (after armour) in Ledger order, the
casts, mana left, the sheet and the bound spell. Exactness: float64, ``FP_CONTRACT OFF``, the operation order of
the Python model. ``math.exp`` (the Silent Messenger on-crit haste uptime) is looked up in a table the host fills
with Python's own ``math.exp``; a missing argument is computed on the host and the row runs again.

The ESC search replays the removed model's timeline cache within a sextuple: a trial whose key (its points
outside KEY_FREE) was seen before runs its fight on the first such trial's points (``refine``). The Python model
was removed 2026-12-08: frozen fights in farm/hybrid/fixtures/priest.json.
"""

from __future__ import annotations

import itertools
import math
import os

import re

import numpy as np

from farm.hybrid import class_cl as C, incoming_cl as INC, together
from sunken_sim.esc import hero_level
from farm.hybrid.class_cl import MOST_TARGETS, level_items, level_opts, scenario_opts, target_opts

KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

#ifndef TALENTS
#define TALENTS 1
#endif
/* REPORT 1: the report kernel also keeps the best binding's final state (sources, casts, mana) */
#ifndef REPORT
#define REPORT 0
#endif
#define MAXA 160
#define NNEG 32  /* shadow.armor_taken(-k), k = 1..NNEG, filled by the host */
/* spec: 0 shadow, 1 discipline, 2 holy (one program per spec) */
#ifndef SPEC
#define SPEC 0
#endif
#define SP_SHADOW (SPEC == 0)
#define SP_DISC (SPEC == 1)
#define SP_HOLY (SPEC == 2)

#define FIGHT 30.0
#define CAST_POINT 0.15
#define CAST_BACKSWING 0.30
#ifndef MAXT
#define MAXT 10  /* class_cl.target_opts: 8 unless the fight has more targets */
#endif
#define SWK 8  /* shadow.SWP_SLOTS */
#define MAXQ 64
#define MAXW 80
#define MAXE 6
#define NF 15
#define NU 49
#define NP 11
#define NS 6
#define NSRC 39
#define NMB 7
#define EB 48
#ifndef LEVEL
#define LEVEL 15.0  /* the build option of farm.hybrid.class_cl.level_opts */
#endif
#define CLS_INT_HERO 1
#define CLS_AGI_HERO 0
#define CLS_SUMMONS 1  /* the Naaru (100 HP) joins Summons_Group: Dinokeeper's Warmace, Shugi's Swimsuit (direct path) */
#define CLS_SUMMON_SRC (1UL<<4 | 1UL<<30 | 1UL<<31)  /* the summons' ledger ids (Dinokeeper's Rod) */
/* INC_OFF 1 (tests only): the kernel before the incoming layer (score_events for every build), as before 2026-12-08 */
#ifndef INC_OFF
#define INC_OFF 0
#endif
@INC_HEAD@
#define CLS_DCS_ROW ad
#define CLS_ITEM_DMG(r) ((r)->b_dcs - 10.0 - 0.75 * (r)->intel)

/* item specials (piece mask) */
#define S_RING (1UL<<0)
#define S_SULF (1UL<<1)
#define S_ORB  (1UL<<2)
#define S_GALA (1UL<<3)
#define S_SULG (1UL<<4)
#define S_FLSK (1UL<<5)
#define S_I03C (1UL<<6)
#define S_I00L (1UL<<7)
#define S_I00Y (1UL<<8)
#define S_HARN (1UL<<9)
#define S_ATIE (1UL<<10)
#define S_SOUL (1UL<<11)
#define S_TLUM (1UL<<12)
#define S_CORE (1UL<<13)
#define S_VOID (1UL<<14)  /* Voidseeker Hood I07Y: Magical Type damage, second armour correction 2 */
#define S_ICLV (1UL<<15)  /* Iron Cleaver I055: Physical Type damage, second armour correction 3 */
#define S_SPAU (1UL<<16)  /* Unsealed Maiden's Spaulders I0SF: Renew ticks heal x (1 + 0.35 x missing health) */

/* talents */
#define T_TORM (1u<<0)
#define T_LINK (1u<<1)
#define T_INSA (1u<<2)
#define T_CATH (1u<<3)
#define T_COSM (1u<<4)
#define T_CLAI (1u<<5)
#define T_PRAY (1u<<6)
#define T_NAAR (1u<<7)
#define T_RENW (1u<<8)
#define T_RADI (1u<<9)
#define T_SPAN (1u<<10)
#define T_DEVA (1u<<11)  /* Dark Evangelism I0PT */

/* glyphs */
#define CLS_NO_AP 1  /* Battle Frenzy is an uptime in the sheet */
#define G_FORT  (1u<<0)
#define G_UNSL  (1u<<1)
#define G_SUPR  (1u<<2)
#define G_FREN  (1u<<3)
#define G_HELL  (1u<<4)
#define G_THUN  (1u<<5)
#define G_BLOOD (1u<<6)
#define G_ANIM  (1u<<7)
#define G_GLASS (1u<<8)
#define G_MIND  (1u<<9)
#define G_REPL  (1u<<10)
#define G_FORTUNE (1u<<11)

#ifdef NOINLINE
#define NI __attribute__((noinline))
#else
#define NI
#endif

#define TM(r, x) (TALENTS && ((r)->tmask & (x)))
#define GM(r, x) (TALENTS && ((r)->gmask & (x)))

/* spells */
#define SW_SWP 0
#define SW_MS  1
#define SW_VR  2
#define SW_DI  3
#define SW_RAD 4
#define SW_REN 5

/* recorded event kinds */
#define K_AUTO 0
#define K_MIND 1
#define K_VOID 2
#define K_NAARU 3
#define K_SWP 4
#define K_SWPI 5
#define K_THUNDER 6
#define K_RAD 7
#define K_BLAZE 8
#define K_SMITE 9
#define K_SPLASH 10
#define K_SULF 11
#define K_ECHO 12
#define K_HELL 13

/* score_events sources, in no particular order (the sum follows first-insertion order) */
#define SRC_AUTO 0
#define SRC_STAB 1
#define SRC_MIND 2
#define SRC_VOID 3
#define SRC_NAARU 4
#define SRC_SWP 5
#define SRC_SWPI 6
#define SRC_THUNDER 7
#define SRC_RAD 8
#define SRC_BLAZE 9
#define SRC_SMITE 10
#define SRC_SPLASH 11
#define SRC_SULF 12
#define SRC_ECHO 13
#define SRC_HELL 14
#define SRC_BLOOD 15
/* the incoming layer and the direct path's item procs (direct path only) */
#define N_BV 15     /* Glyph of Blood Violence: the old explosion model's source, the layer's procs on the direct path */
#define N_REFL 16
#define N_SUNS 17
#define N_SOD 18
#define N_EVADE 19
#define N_BLOOD 20  /* Bloodlord's Regalia */
#define N_ICE 21
#define N_LBOW 22
#define N_SABER 23
#define N_SIGIL 24
#define N_RAVEN 25
#define N_SWARM 26
#define N_SWARMD 27
#define N_SCOURGE 28
#define N_DBLADE 29
#define N_DINO 30   /* Dinokeeper's Warmace I0P2 */
#define N_SWIM 31   /* Shugi's Swimsuit I0FF */

/* compile_events magic_base kinds */
#define MB_MIND 0
#define MB_VOID 1
#define MB_NAARU 2
#define MB_THUNDER 3
#define MB_SWPI 4
#define MB_BLAZE 5
#define MB_SMITE 6

/* pending events */
#define E_SWING 0
#define E_FIN0 1
#define E_SWP 7
#define E_VOID 8
#define E_NAARU 9
#define E_HELL 10
#define E_BLAZE 11
#define E_INSA 12   /* Insanity's 1 s periodic (direct path) */
#define E_RENEW 13  /* Renew_Timer: Renew heal ticks on the priest (direct path with health) */

typedef struct {
  double intel, str, potency, mastery, ad, mana_max, crit, rating, haste, aspd;
  double spell_mult, flat_cdr, cd_temp, stun_ps, cast_lock;
  double attack_potency, auto_pct, armor_pen, soul_rate, stab_chance, stab_ratio, luck;
  double attack_base, swing, swp_period, mana_regen, cast_refund, cast_refund_flat, cast_refund_mastery;
  double attack_mana, attack_mana_pct, attack_mana_crit, damage_mana_pct;
  double mag_sum, phys_sum;
  double ex_thr[MAXE], ex_pct[MAXE];
  int spell_crit, nexec, targets;
  uint tmask, gmask;
  ulong mask;
  __global const double* negt;
  double agi, healing_power, pet_damage;  /* report only */
  double hp, flat_health; int direct;  /* direct: the per-hit path with the incoming layer and the map fixes (2026-12-08) */
@INC_ROW_FIELDS@
} Row;

/* score_events constants of the scored sheet, plus the per-source sums */
typedef struct {
  double spell_c, attack_c, tick_base, instant_raw, mind_raw, void_raw, naaru_raw, nuke_raw, stored;
  double blaze_raw, smite_raw, thunder_raw, splash_raw, echo_k, soul_k, stab_raw, stab_ch;
  double explosion, glass, hell_raw, amp_val;
  double src[NSRC];
  int ord[NSRC];
  int nord;
  uint seen;
} Sco;

/* compile_events accumulators */
typedef struct {
  double auto_w, soul_w, splash, sulf_b, sulf_s, echo, rad_b, rad_s, rad_pb, rad_ps;
  double mb[NMB], ms[NMB];
  double swp_b, swp_s, swp_pb, swp_ps, hell_exec, hell_raw, blood;
} Comp;

typedef struct {
  double hq_w[MAXQ]; uint hq_s[MAXQ]; int hq_k[MAXQ];
  double ready[NS], spell_cd[NS];
  double swp_e[MAXT][SWK + 1], swp_m[MAXT][SWK + 1]; int swp_n[MAXT];
  double ws[MAXW], we[MAXW];
  double mana, mana_time, naaru_until, blaze_until, renew_until, hero_ready, busy_until, duration;
  double eb_w[EB], eb_h[EB], eb_x[EB]; int eb_k[EB], eb_t[EB];
  uint seq;
  int hn, nw, armed, status, nb;
  int has[NS];
  /* the direct path */
  int direct, renew_tick; double deva;
  double lm, ins_acc;
  double dsrc[NSRC]; int dord[NSRC]; int dnord; ulong dseen;
  double chill_exp[MAXT], cold_acc[MAXT];
@INC_ST_FIELDS@
#if REPORT
  double act_t[MAXA]; int act_id[MAXA]; int nact;
#endif
} St;

inline double target_hp(double t) {
  double v = 1.0 - t / FIGHT;
  return (0.0 >= v) ? 0.0 : v;
}

inline double crit_factor(double chance, double mult) {
  double c = (100.0 <= chance) ? 100.0 : chance;
  c = (0.0 >= c) ? 0.0 : c;
  c = c / 100.0;
  return 1.0 + c * (mult - 1.0);
}

/* shadow.armor_taken: the host's table for whole negative armour, the formula otherwise */
inline double armor_taken(const Row* r, double a) {
  if (a > 0.0) return 1.0 - (a * 0.04) / (1.0 + 0.04 * a);
  if (a == 0.0) return 1.0;
  if (a == (double)(long)a && -a <= (double)NNEG) return r->negt[(int)(-a) - 1];
  return 2.0 - pow(1.0 - 0.04, -a);
}

inline double exec_factor(const Row* r, double t) {
  if (!INC_OFF) return 1.0;  /* Aruzal I052 is an Attack_Increase entry: atk_inc */
  double hp = target_hp(t);
  double f = 1.0;
  for (int i = 0; i < r->nexec; i++)
    if (hp <= r->ex_thr[i]) f *= 1.0 + r->ex_pct[i];
  return f;
}

inline double chance01(double v) { return (1.0 <= v) ? 1.0 : ((0.0 >= v) ? 0.0 : v); }
void recover_mana(St* s, const Row* tl, double now);
#define recover(r, s, now) recover_mana((s), (r), (now))

@INC_C1@

void push(St* s, double when, int kind) {
  if (!(when < FIGHT)) return;
  s->seq += 1;
  if (s->hn >= MAXQ) { s->status = 2; return; }
  int i = s->hn++;
  uint sq = s->seq;
  while (i > 0) {
    int p = (i - 1) >> 1;
    if (when < s->hq_w[p] || (when == s->hq_w[p] && sq < s->hq_s[p])) {
      s->hq_w[i] = s->hq_w[p]; s->hq_s[i] = s->hq_s[p]; s->hq_k[i] = s->hq_k[p];
      i = p;
    } else break;
  }
  s->hq_w[i] = when; s->hq_s[i] = sq; s->hq_k[i] = kind;
}

void pop(St* s, double* when, int* kind) {
  *when = s->hq_w[0];
  *kind = s->hq_k[0];
  int n = --s->hn;
  if (n == 0) return;
  double w = s->hq_w[n]; uint sq = s->hq_s[n]; int k = s->hq_k[n];
  int i = 0;
  while (1) {
    int l = 2 * i + 1;
    if (l >= n) break;
    int rr = l + 1;
    int m = l;
    if (rr < n && (s->hq_w[rr] < s->hq_w[l] || (s->hq_w[rr] == s->hq_w[l] && s->hq_s[rr] < s->hq_s[l]))) m = rr;
    if (s->hq_w[m] < w || (s->hq_w[m] == w && s->hq_s[m] < sq)) {
      s->hq_w[i] = s->hq_w[m]; s->hq_s[i] = s->hq_s[m]; s->hq_k[i] = s->hq_k[m];
      i = m;
    } else break;
  }
  s->hq_w[i] = w; s->hq_s[i] = sq; s->hq_k[i] = k;
}

inline void add_src(Sco* q, int id, double amount) {
  uint bit = 1u << id;
  if (q->seen & bit) {
    q->src[id] = q->src[id] + amount;
  } else {
    q->seen |= bit;
    q->ord[q->nord++] = id;
    q->src[id] = 0.0 + amount;
  }
}

/* shadow.score_events constants for the scored sheet (potency/crit/mastery/luck of that sheet) */
NI void sco_init(const Row* sc, Sco* q) {
  double intel = sc->intel;
  q->spell_c = sc->spell_crit ? crit_factor(sc->crit, sc->spell_mult + sc->rating) : 1.0;
  q->attack_c = crit_factor(sc->crit, 2.0 + sc->rating);
  double mastery = SP_SHADOW ? (1.10 + 0.006 * sc->mastery) : 1.0;
  q->tick_base = (15.0 + 0.30 * intel) * mastery;
  q->instant_raw = (75.0 + 1.50 * intel) * mastery;
  q->mind_raw = (80.0 + 1.50 * intel) * (1.0 + 0.01 * sc->ad);
  q->void_raw = (85.0 + 0.15 * sc->mana_max) * (1.0 + 0.007 * intel);
  q->naaru_raw = (25.0 + 0.40 * intel) * (SP_DISC ? 0.75 : 1.0);
  double rbase = 120.0 + 1.20 * intel + 0.10 * sc->mana_max;
  if (SP_DISC) {
    double scaled = rbase * (1.10 + 0.008 * sc->mastery);
    q->nuke_raw = scaled * 0.80;
    q->stored = scaled * 0.60;
  } else {
    q->nuke_raw = 0.0;
    q->stored = rbase;
  }
  q->blaze_raw = (SP_HOLY ? 0.04 : 0.08) * q->stored;
  q->smite_raw = 50.0 + 0.80 * intel + 0.80 * sc->str;
  q->thunder_raw = 35.0 + 2.0 * intel;
  q->splash_raw = 20.0 + 0.35 * intel;
  q->echo_k = sc->ad * (0.10 * (1.0 + sc->luck));
  q->soul_k = sc->soul_rate * 5300.0;
  q->stab_ch = sc->stab_chance * (1.0 + sc->luck);
  q->stab_raw = sc->stab_ratio * sc->ad;
  q->glass = GM(sc, G_GLASS) ? 1.15 : 1.0;
  double ex = 0.03 * (20.0 + 1.6 * intel + sc->potency);
  if (GM(sc, G_GLASS)) ex *= 1.15;
  q->explosion = ex;
  int t = sc->targets;
  q->hell_raw = (t == 1) ? 96.0 : ((t >= 4) ? 24.0 : 48.0);
  q->amp_val = 1.05 + 0.0008 * sc->str;
  q->nord = 0;
  q->seen = 0u;
}

/* score_events and compile_events terms of one recorded event on the scored sheet */
NI void score_ev(const St* s, const Row* sc, Sco* q, Comp* c, int comp, double when, int kind, double hits) {
  double execute = exec_factor(sc, when);
  double amp = 1.0;
  if (s->nw > 0 && TM(sc, T_RADI)) {
    for (int i = 0; i < s->nw; i++)
      if (s->ws[i] < when && when <= s->we[i]) { amp = q->amp_val; break; }
  }
  double hp = target_hp(when);
  double ta = sc->mag_sum;
  if (sc->mask & S_SULG) ta += 0.13 + 0.25 * hp;
  double bonus = 1.0 + ta;
  double slope = 0.0;
  if (sc->mask & S_TLUM) { bonus += 0.05; slope = 0.005; }
  if (TM(sc, T_INSA)) { bonus *= 1.15; slope *= 1.15; }
  if (TM(sc, T_CATH)) bonus += 0.30 * hp;
  if (GM(sc, G_GLASS)) { bonus *= 1.15; slope *= 1.15; }
  double pa = sc->phys_sum;
  if (sc->mask & S_SULG) pa += 0.13 + 0.25 * hp;
  double pbonus = 1.0 + pa;
  if (GM(sc, G_GLASS)) pbonus *= 1.15;

  double magical = (bonus + slope * sc->mastery) * amp;
  double physical = (INC_OFF ? pbonus : GM(sc, G_GLASS) ? 1.15 : 1.0) * amp;  /* the auto attack has no damage type */
  double pot = sc->potency;
  int blood = 1;
  switch (kind) {
    case K_AUTO: {
      double soul = q->soul_k * hp;
      double amount = (sc->ad + pot * sc->attack_potency + soul) * physical * execute * sc->auto_pct * q->attack_c * hits;
      add_src(q, SRC_AUTO, amount);
      if (sc->stab_chance != 0.0) {
        double stab = (q->stab_raw + pot * sc->attack_potency) * physical * execute * sc->auto_pct * q->attack_c
                      * 1.25 * q->stab_ch * hits;
        add_src(q, SRC_STAB, stab);
      }
    } break;
    case K_MIND: add_src(q, SRC_MIND, (q->mind_raw + pot) * magical * q->spell_c * hits * execute); break;
    case K_VOID: add_src(q, SRC_VOID, (q->void_raw + pot) * magical * q->spell_c * hits * execute); break;
    case K_NAARU: add_src(q, SRC_NAARU, (q->naaru_raw + pot) * magical * q->spell_c * hits * execute); break;
    case K_SWP: {
      double lf = TM(sc, T_LINK) ? (1.15 + 0.10 * hits) : 1.0;
      add_src(q, SRC_SWP, (q->tick_base + pot) * lf * magical * q->spell_c * hits * execute);
    } break;
    case K_SWPI: add_src(q, SRC_SWPI, (q->instant_raw + pot) * magical * q->spell_c * hits * execute); break;
    case K_THUNDER: add_src(q, SRC_THUNDER, (q->thunder_raw + pot) * magical * q->spell_c * hits * execute); break;
    case K_RAD: add_src(q, SRC_RAD, (q->nuke_raw + pot * hits) * magical * q->spell_c * execute); break;
    case K_BLAZE: add_src(q, SRC_BLAZE, (q->blaze_raw + pot) * magical * q->spell_c * hits * execute); break;
    case K_SMITE: add_src(q, SRC_SMITE, (q->smite_raw + pot) * magical * q->spell_c * hits * execute); break;
    case K_SPLASH: add_src(q, SRC_SPLASH, q->splash_raw * hits * amp * execute); blood = 0; break;
    case K_SULF: add_src(q, SRC_SULF, sc->intel * magical * q->spell_c * hits * execute); break;
    case K_ECHO: add_src(q, SRC_ECHO, q->echo_k * hits * execute); blood = 0; break;
    case K_HELL: add_src(q, SRC_HELL, (q->hell_raw + pot) * hits * q->glass * amp * execute); break;
  }
  if (blood && GM(sc, G_BLOOD)) add_src(q, SRC_BLOOD, q->explosion * amp * execute);

#if TALENTS
  if (comp) {
    double cb = bonus * amp;
    double cs = slope * amp;
    switch (kind) {
      case K_AUTO: {
        double w = execute * (INC_OFF ? pbonus : GM(sc, G_GLASS) ? 1.15 : 1.0) * amp * hits;
        c->auto_w += w;
        c->soul_w += w * hp;
      } break;
      case K_SPLASH: c->splash += hits * amp * execute; break;
      case K_SULF: c->sulf_b += cb * hits * execute; c->sulf_s += cs * hits * execute; break;
      case K_ECHO: c->echo += hits * execute; break;
      case K_RAD:
        c->rad_b += cb * execute; c->rad_s += cs * execute;
        c->rad_pb += cb * hits * execute; c->rad_ps += cs * hits * execute;
        break;
      case K_MIND: c->mb[MB_MIND] += cb * hits * execute; c->ms[MB_MIND] += cs * hits * execute; break;
      case K_VOID: c->mb[MB_VOID] += cb * hits * execute; c->ms[MB_VOID] += cs * hits * execute; break;
      case K_NAARU: c->mb[MB_NAARU] += cb * hits * execute; c->ms[MB_NAARU] += cs * hits * execute; break;
      case K_THUNDER: c->mb[MB_THUNDER] += cb * hits * execute; c->ms[MB_THUNDER] += cs * hits * execute; break;
      case K_SWPI: c->mb[MB_SWPI] += cb * hits * execute; c->ms[MB_SWPI] += cs * hits * execute; break;
      case K_BLAZE: c->mb[MB_BLAZE] += cb * hits * execute; c->ms[MB_BLAZE] += cs * hits * execute; break;
      case K_SMITE: c->mb[MB_SMITE] += cb * hits * execute; c->ms[MB_SMITE] += cs * hits * execute; break;
      case K_SWP: {
        double lf = TM(sc, T_LINK) ? (1.15 + 0.10 * hits) : 1.0;
        c->swp_b += lf * hits * cb * execute;
        c->swp_s += lf * hits * cs * execute;
        c->swp_pb += lf * hits * cb * execute;
        c->swp_ps += lf * hits * cs * execute;
      } break;
      case K_HELL: c->hell_raw = q->hell_raw; c->hell_exec += hits * amp * execute; break;
    }
    if (GM(sc, G_BLOOD) && kind != K_ECHO) c->blood += amp * execute;
  }
#endif
}

/* _fight_events.record: the event is kept for scoring at the end of this step (every event of a
   step has the step's time, and a Radiance window opened in the step starts at that time, so it
   cannot cover them); the Belt of Ulduar mana is applied at once on the timeline sheet. */
void pdeal(St* s, const Row* r, double when, int kind, double hits, int tsp, double aux);
/* tsp: the dummy (>= 0), -1 every dummy evenly, -9 the kind's default (the auto attack, Mind Spike and the Sulfuras
 * echo hit the main dummy); aux: the Psychic Link factor of a per-dummy SW:P tick. The direct path deals at once. */
void record_t(St* s, const Row* tl, const Row* sc, Sco* q, Comp* c, int comp,
              double when, int kind, double hits, int tsp, double aux) {
  if (s->direct) {
    pdeal(s, sc, when, kind, hits, tsp, aux);
  } else {
    if (s->nb >= EB) { s->status = 8; return; }
    s->eb_w[s->nb] = when; s->eb_k[s->nb] = kind; s->eb_h[s->nb] = hits; s->eb_t[s->nb] = tsp; s->eb_x[s->nb] = aux; s->nb++;
  }
  if (tl->damage_mana_pct != 0.0) {
    double v = s->mana + tl->damage_mana_pct * tl->mana_max;
    s->mana = (v < tl->mana_max) ? v : tl->mana_max;
  }
}
void record(St* s, const Row* tl, const Row* sc, Sco* q, Comp* c, int comp, double when, int kind, double hits) {
  record_t(s, tl, sc, q, c, comp, when, kind, hits, -9, 1.0);
}

void flush(St* s, const Row* sc, Sco* q, Comp* c, int comp) {
  for (int i = 0; i < s->nb; i++) score_ev(s, sc, q, c, comp, s->eb_w[i], s->eb_k[i], s->eb_h[i]);
  s->nb = 0;
}

/* shadow.score_compiled / FIGHT is applied by the caller */
NI double score_compiled(const Row* sc, const Comp* c, int* status) {
  double crit = sc->crit, potency = sc->potency, mastery_stat = sc->mastery, luck = sc->luck, intel = sc->intel;
  double spell_c = sc->spell_crit ? crit_factor(crit, sc->spell_mult + sc->rating) : 1.0;
  double attack_c = crit_factor(crit, 2.0 + sc->rating);
  double mastery = SP_SHADOW ? (1.10 + 0.006 * mastery_stat) : 1.0;
  double tick_base = (15.0 + 0.30 * intel) * mastery;
  double instant_raw = (75.0 + 1.50 * intel) * mastery;
  double total = (sc->ad + potency * sc->attack_potency) * sc->auto_pct * attack_c * c->auto_w;
  total += sc->soul_rate * 5300.0 * sc->auto_pct * attack_c * c->soul_w;
  total += (20.0 + 0.35 * intel) * c->splash;
  double sulf_mag = c->sulf_b + c->sulf_s * mastery_stat;
  total += intel * spell_c * sulf_mag;
  total += sc->ad * (0.10 * (1.0 + luck)) * c->echo;
  double mind_raw = (80.0 + 1.50 * intel) * (1.0 + 0.01 * sc->ad);
  double void_raw = (85.0 + 0.15 * sc->mana_max) * (1.0 + 0.007 * intel);
  total += (mind_raw + potency) * spell_c * (c->mb[MB_MIND] + c->ms[MB_MIND] * mastery_stat);
  total += (void_raw + potency) * spell_c * (c->mb[MB_VOID] + c->ms[MB_VOID] * mastery_stat);
  double naaru_raw = (25.0 + 0.40 * intel) * (SP_DISC ? 0.75 : 1.0);
  total += (naaru_raw + potency) * spell_c * (c->mb[MB_NAARU] + c->ms[MB_NAARU] * mastery_stat);
  total += (35.0 + 2.0 * intel + potency) * spell_c * (c->mb[MB_THUNDER] + c->ms[MB_THUNDER] * mastery_stat);
  double rbase = 120.0 + 1.20 * intel + 0.10 * sc->mana_max;
  double nuke_raw, stored;
  if (SP_DISC) {
    double scaled = rbase * (1.10 + 0.008 * mastery_stat);
    nuke_raw = scaled * 0.80;
    stored = scaled * 0.60;
  } else {
    nuke_raw = 0.0;
    stored = rbase;
  }
  double rad_mag = c->rad_b + c->rad_s * mastery_stat;
  double rad_pot = c->rad_pb + c->rad_ps * mastery_stat;
  total += spell_c * (nuke_raw * rad_mag + potency * rad_pot);
  double blaze_raw = (SP_HOLY ? 0.04 : 0.08) * stored;
  total += (blaze_raw + potency) * spell_c * (c->mb[MB_BLAZE] + c->ms[MB_BLAZE] * mastery_stat);
  double smite_raw = 50.0 + 0.80 * intel + 0.80 * sc->str;
  total += (smite_raw + potency) * spell_c * (c->mb[MB_SMITE] + c->ms[MB_SMITE] * mastery_stat);
  total += (instant_raw + potency) * spell_c * (c->mb[MB_SWPI] + c->ms[MB_SWPI] * mastery_stat);
  double swp_link = c->swp_b + c->swp_s * mastery_stat;
  double swp_pot = c->swp_pb + c->swp_ps * mastery_stat;
  total += spell_c * (tick_base * swp_link + potency * swp_pot);
  double glass = GM(sc, G_GLASS) ? 1.15 : 1.0;
  if (c->hell_exec != 0.0) total += (c->hell_raw + potency) * glass * c->hell_exec;
  if (c->blood != 0.0) total += 0.03 * (20.0 + 1.6 * intel + potency) * glass * c->blood;
  total *= armor_taken(sc, 15.0 - sc->armor_pen);
  if (sc->stab_chance != 0.0 && c->auto_w != 0.0) {
    double chance = sc->stab_chance * (1.0 + luck);
    double raw = sc->stab_ratio * sc->ad;
    double stab = (raw + potency * sc->attack_potency) * sc->auto_pct * attack_c * 1.25 * chance * c->auto_w;
    total += stab * armor_taken(sc, 15.0);
  }
  return total;
}

/* _cast_spells(build, spec): the Diamond Ring loop order */
int cast_spells(const Row* r, int* out) {
  int n = 0;
  if (SP_SHADOW) { out[n++] = SW_SWP; out[n++] = SW_MS; out[n++] = SW_VR; out[n++] = SW_DI; return n; }
  if (SP_DISC) { out[n++] = SW_SWP; out[n++] = SW_MS; out[n++] = SW_RAD; out[n++] = SW_DI; }
  else { out[n++] = SW_MS; if (TM(r, T_RADI)) out[n++] = SW_RAD; }
  if (TM(r, T_RENW)) out[n++] = SW_REN;
  return n;
}

inline void recover_mana(St* s, const Row* tl, double now) {
  if (now > s->mana_time && s->mana < tl->mana_max) {
    double v = s->mana + tl->mana_regen * (now - s->mana_time);
    s->mana = (v < tl->mana_max) ? v : tl->mana_max;
  }
  s->mana_time = now;
}

/* SW:P per target: expiry points with probabilities (shadow.simulate swp_e / swp_m) */
double swp_on(const St* s, int i, double now) {
  double total = 0.0;
  for (int k = 0; k < s->swp_n[i]; k++) if (now < s->swp_e[i][k]) total += s->swp_m[i][k];
  return total;
}

double swp_kept(const St* s, int i, double at) {
  double total = 0.0;
  for (int k = 0; k < s->swp_n[i]; k++) if (s->swp_e[i][k] >= at) total += s->swp_m[i][k];
  return total;
}

double swp_last(const St* s, int i) {
  if (s->swp_n[i] == 0) return 0.0;
  double v = s->swp_e[i][0];
  for (int k = 1; k < s->swp_n[i]; k++) if (s->swp_e[i][k] > v) v = s->swp_e[i][k];
  return v;
}

int swp_any(const St* s, int targets, double now) {
  for (int i = 0; i < targets; i++)
    for (int k = 0; k < s->swp_n[i]; k++) if (now < s->swp_e[i][k]) return 1;
  return 0;
}

int weakest_swp(const St* s, int targets, double now) {
  int best = 0;
  double bk = swp_kept(s, 0, now + 1.0), bl = swp_last(s, 0);
  for (int i = 1; i < targets; i++) {
    double k = swp_kept(s, i, now + 1.0), l = swp_last(s, i);
    if (k < bk || (k == bk && l < bl)) { best = i; bk = k; bl = l; }
  }
  return best;
}

void swp_maybe(St* s, int i, double now, double p) {
  int c = 0;
  for (int k = 0; k < s->swp_n[i]; k++) {
    if (now < s->swp_e[i][k]) { s->swp_e[i][c] = s->swp_e[i][k]; s->swp_m[i][c] = s->swp_m[i][k] * (1.0 - p); c++; }
  }
  double until = now + s->duration;
  if (c > 0 && s->swp_e[i][c - 1] == until) s->swp_m[i][c - 1] = s->swp_m[i][c - 1] + p;
  else { s->swp_e[i][c] = until; s->swp_m[i][c] = p; c++; }
  while (c > SWK) {
    int k = 0;
    for (int j = 1; j < c - 1; j++) if (s->swp_m[i][j] < s->swp_m[i][k]) k = j;
    s->swp_m[i][k + 1] = s->swp_m[i][k + 1] + s->swp_m[i][k];
    for (int j = k; j < c - 1; j++) { s->swp_e[i][j] = s->swp_e[i][j + 1]; s->swp_m[i][j] = s->swp_m[i][j + 1]; }
    c--;
  }
  s->swp_n[i] = c;
}

/* ---- the direct path (2026-12-08, docs/priest.md): every damage event is dealt when it happens, per dummy, with the
 * incoming layer (hero health, the DamageIncrease pool per dummy, Apocalypse, per-damage procs) and the map fixes:
 * penetration only on the auto attack (+ Iron Cleaver), Voidseeker on Magical Type, Fire Orb / Sulfuras splash with
 * Potency and the pool, the Sulfuras echo ENHANCED, Hellfire without penetration, Empyreal Blaze as a DamageIncrease
 * entry; Insanity x 1.30 below 40% health and its self-damage; the priest's heals on himself (Renew, Radiance,
 * the Discipline Naaru). Builds without any of it keep score_events: the Part A fights, bit for bit. ---- */

/* the dummy's armour factor: kind 0 plain, 1 the auto attack (item penetration + Iron Cleaver), 2 Magical Type
 * (Voidseeker), 3 Physical Type (Iron Cleaver); Apocalypse's faerie fires mix -2 / -4 in */
double p_pen(const Row* r, double a, int kind) {
  double p1 = (kind == 1) ? r->armor_pen : 0.0;
  double p2 = (kind == 3 || (INC_OFF && kind == 1)) ? ((r->mask & S_ICLV) ? 3.0 : 0.0) : (kind == 2) ? ((r->mask & S_VOID) ? 2.0 : 0.0) : 0.0;
  double m0 = armor_taken(r, a);
  double v = armor_taken(r, a - p1);
  if (p2 != 0.0) v = v * armor_taken(r, a - p2) / m0;
  return v;
}
double p_armor_a(const Row* r, St* s, int t, double now, int kind) {
  if (!(r->imask & I_APOC)) return p_pen(r, 15.0, kind);
  double w2, w4;
  inc_apoc_w(r, s, t, now, &w2, &w4);
  return (1.0 - w2 - w4) * p_pen(r, 15.0, kind) + w2 * p_pen(r, 13.0, kind) + w4 * p_pen(r, 11.0, kind);
}
double p_armor(const Row* r, St* s, int t, double now, int kind) { return inc_arm(r, t, p_armor_a(r, s, t, now, kind)); }

/* Empyreal Blaze (B007 on the dummies: the Radiance windows): DamageIncrease + 0.05 + 0.08% STR */
int p_blaze_on(const Row* r, const St* s, double when) {
  if (!TM(r, T_RADI)) return 0;
  for (int i = 0; i < s->nw; i++) if (s->ws[i] < when && when <= s->we[i]) return 1;
  return 0;
}
double p_pool(const Row* r, St* s, int t, double when) {
  double d = pool_of(r, s, t, when, 15.0);
  if (p_blaze_on(r, s, when)) d += 0.05 + (0.08 * r->str) / 100.0;
  return d;
}

/* Magical / Physical Type bonus now: Insanity x 1.15, x 1.30 below 40% health (PreDamage_Increase Func020Func008) */
void p_types(const Row* r, St* s, double when, double* mag, double* phy) {
  double hp = target_hp(when);
  double ta = r->mag_sum;
  if (r->mask & S_SULG) ta += 0.13 + 0.25 * hp;
  double bonus = 1.0 + ta;
  double slope = 0.0;
  if (r->mask & S_TLUM) { bonus += 0.05; slope = 0.005; }
  if (TM(r, T_INSA)) { double k = (100.0 * hero_ratio(s, when) < 40.0) ? 1.30 : 1.15; bonus *= k; slope *= k; }
  if (TM(r, T_CATH)) bonus += 0.30 * hp;
  if (GM(r, G_GLASS)) { bonus *= 1.15; slope *= 1.15; }
  *mag = bonus + slope * MAST(r, s);
  double pa = r->phys_sum;
  if (r->mask & S_SULG) pa += 0.13 + 0.25 * hp;
  double pbonus = 1.0 + pa;
  if (GM(r, G_GLASS)) pbonus *= 1.15;
  *phy = pbonus;
}

void dadd(St* s, int id, double amount) {
  ulong bit = 1UL << id;
  if (s->dseen & bit) s->dsrc[id] = s->dsrc[id] + amount;
  else { s->dseen |= bit; s->dord[s->dnord++] = id; s->dsrc[id] = 0.0 + amount; }
}

/* Insanity (OnDamage_Heroes): 15% of the priest's Magical Type damage dealt is stored for the 1 s self-damage */
inline void p_insanity(const Row* r, St* s, double amount) {
  if (TM(r, T_INSA) && amount > 0.0) s->ins_acc += 0.15 * amount;
}

/* item_dmg of the incoming layer: a damage instance of the priest per count on dummy t (Potency per instance;
 * magical 1: the Magical Type bonus, spell crit, Voidseeker; 2: Physical Type, Iron Cleaver; else untyped: Glass
 * Cannon), the pool, Progenitor Mallet */
void item_dmg(const Row* r, St* s, int name, double raw, int t, double when, int magical, double count) {
  const int na = s->noarm;  /* DAMAGE_TYPE_MAGIC: no armour */
  s->noarm = 0;
  if (count <= 0.0 || when >= FIGHT) return;
  double amount = raw / count + r->potency;
  double mag, phy;
  p_types(r, s, when, &mag, &phy);
  if (magical == 1) amount *= mag;
  else if (magical == 2) amount *= phy;
  else if (GM(r, G_GLASS)) amount *= 1.15;
  if (magical && r->spell_crit) amount *= crit_factor(r->crit, r->spell_mult + r->rating);
  amount *= (na ? 1.0 : p_armor(r, s, t, when, (magical == 1) ? 2 : (magical == 2) ? 3 : 0)) * p_pool(r, s, t, when)
            * INC_MALLET(r, magical == 0 && INC_HERO_PLAIN(name)) * count;
  if (amount != 0.0) dadd(s, name, amount);
  if (INC_PROC_DMG(name)) inc_bv(s, t, when, count);
  if (magical == 1) p_insanity(r, s, amount);
  if (s->hp_on) inc_dealt(r, s, when, amount / count, count);
}

void cls_taken(const Row* r, St* s, double now, double m, double axe) { (void)r; (void)s; (void)now; (void)m; (void)axe; }
double cls_hit(const Row* r, St* s, double now) { (void)r; (void)s; (void)now; return 1.0; }
double cls_heal_mod(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
double cls_heal_flat(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
/* Dark Evangelism (trigger Healing): a heal of the Priest on a hero, 8% x Luck: a charge, at most 10; Mind Spike takes
 * them all, + 10% damage each */
void cls_own_heal(const Row* r, St* s, double total) {
  if (TM(r, T_DEVA) && total > 0.0) { double v = s->deva + chance01(0.08 * s->lm); s->deva = (v < 10.0) ? v : 10.0; }
}
/* lifesteal: attack_heal already restores it (heal_plain); no class effect reads it (2026-12-17: was healed twice) */
void cls_lifesteal(const Row* r, St* s, double amount) { (void)r; (void)s; (void)amount; }
void cls_attacked(const Row* r, St* s, int j, double now, double m) { (void)r; (void)s; (void)j; (void)now; (void)m; }
void cls_evade(const Row* r, St* s, int j, double now, double evaded) { (void)r; (void)s; (void)j; (void)now; (void)evaded; }
/* hooks of the code attacks' item effects (inc_code_flush) */
double cls_dcs(const Row* r, const St* s, double when) { (void)s; (void)when; return r->ad; }
double cls_enh(const Row* r, St* s, int t, double when) { return INC_ENH(p_armor(r, s, t, when, 0)); }
#define CLS_ADD_SRC(s, id, v) dadd(s, id, v)
#define CLS_SRC(s, id) (((s)->dseen & (1UL << (id))) ? (s)->dsrc[id] : 0.0)
#define CLS_SEEN(s) ((s)->dseen)
#define N_AUTO SRC_AUTO
#define N_SPLASH SRC_SPLASH
#define N_SULF SRC_SULF
#define N_ECHO SRC_ECHO
double cls_primary(const Row* r) { return r->intel; }
double swp_on(const St* s, int i, double now);
/* Ancient Voodoo Doll: the priest's debuffs on dummy t (SW:P, Empyreal Blaze B007, Chill); the Mind Spike stun is not
 * modelled (the dummies' attack stream ignores class stuns) */
double cls_buffs(const Row* r, St* s, int t, double now) {
  double w = swp_on(s, t, now);
  w = (w < 1.0) ? w : 1.0;
  return w + (p_blaze_on(r, s, now) ? 1.0 : 0.0) + ((s->chill_exp[t] > now) ? 1.0 : 0.0);
}
/* Chill 4 s (Frost Orb, Coldspine, Ice Cleaver's Ice Nova): the expected applications are carried over and a whole one
 * chills; Ice Cleaver deals its damage per expected chill */
void cls_chill(const Row* r, St* s, int t, double when, double p) {
  inc_ice(r, s, t, when, p, 0);
  s->cold_acc[t] += p;
  if (s->cold_acc[t] >= 1.0 - 1e-9) {
    s->cold_acc[t] -= 1.0;
    double v = when + 4.0;
    s->chill_exp[t] = (s->chill_exp[t] >= v) ? s->chill_exp[t] : v;
  }
}
/* Summon items through the Naaru (o01O / o01P, 100 HP: in Summons_Group while it lives): Glass Cannon, untyped armour,
 * PreDamage_Increase of a summon (inc_summon_dmg), the Mallet's x 0.5. Dinokeeper's Warmace: the Naaru attacks for 1.6 x the priest's DCS (a summon
 * attack: it can proc the Swimsuit); Shugi's Swimsuit: it deals 75 more (not an attack). */
void p_summon_hit(const Row* r, St* s, int id, double raw, int t, double when, double w, int attack) {
  double glass = GM(r, G_GLASS) ? 1.15 : 1.0;
  raw = inc_summon_dmg(r, s, raw, r->potency, attack, 0.0, 15.0, 0.0, 0);
  double amt = raw * glass * p_armor(r, s, t, when, 0) * INC_MALLET(r, 0);
  inc_skyfeather(r, s, amt * w);
  if (amt * w != 0.0) dadd(s, id, amt * w);
  inc_bv_summon(s, t, when, w);
  if (s->hp_on) inc_dealt(r, s, when, amt, w);
  if (attack) inc_swim(r, s, t, when, w);
}
void cls_dino(const Row* r, St* s, int t, double when, double w) {
  if (s->naaru_until > when) p_summon_hit(r, s, N_DINO, 1.6 * r->ad, t, when, w, 1);
}
void cls_swim(const Row* r, St* s, int t, double when, double w) {
  p_summon_hit(r, s, N_SWIM, 75.0, t, when, w, 0);
}

@INC_C2@

/* One damage event of the direct path: the score_events amount evaluated now, per dummy (tsp, see record_t). */
void pdeal(St* s, const Row* r, double when, int kind, double hits, int tsp, double aux) {
  if (when >= FIGHT || hits <= 0.0) return;
  int tg = r->targets;
  if (tsp == -9) tsp = (kind == K_AUTO || kind == K_MIND || kind == K_ECHO) ? 0 : -1;
  int t0 = (tsp >= 0) ? tsp : 0, t1 = (tsp >= 0) ? tsp + 1 : tg;
  double f = (tsp >= 0) ? hits : hits / (double)tg;
  double M = MAST(r, s), intel = r->intel, pot = r->potency;
  double execute = exec_factor(r, when);
  double mag, phy;
  p_types(r, s, when, &mag, &phy);
  double spell_c = r->spell_crit ? crit_factor(r->crit, r->spell_mult + r->rating) : 1.0;
  double attack_c = crit_factor(r->crit, 2.0 + r->rating);
  double glass = GM(r, G_GLASS) ? 1.15 : 1.0;
  double sm = SP_SHADOW ? (1.10 + 0.006 * M) : 1.0;
  double rbase = 120.0 + 1.20 * intel + 0.10 * r->mana_max;
  double scaled = rbase * (1.10 + 0.008 * M);
  double stored = SP_DISC ? scaled * 0.60 : rbase;
  double raw = 0.0, base;
  int id, ak = 2, typedk = 1, pooled = 1, mallet = 1, plain = 0, magic = 1;
  switch (kind) {
    case K_MIND: raw = (80.0 + 1.50 * intel) * (1.0 + 0.01 * r->ad) * (X4(r, X4_I0SI) ? 1.25 : 1.0); id = SRC_MIND;
      if (TM(r, T_DEVA)) { raw *= 1.0 + 0.10 * s->deva; s->deva = 0.0; }
      break;
    case K_VOID: raw = (85.0 + 0.15 * r->mana_max) * (1.0 + 0.007 * intel); id = SRC_VOID; break;
    case K_NAARU: raw = (25.0 + 0.40 * intel) * (SP_DISC ? 0.75 : 1.0); id = SRC_NAARU; break;
    case K_SWP: raw = (15.0 + 0.30 * intel) * sm; id = SRC_SWP; break;
    case K_SWPI: raw = (75.0 + 1.50 * intel) * sm; id = SRC_SWPI; break;
    case K_THUNDER: raw = 35.0 + 2.0 * intel; id = SRC_THUNDER; break;
    case K_RAD: raw = (scaled * 0.80) / (double)tg; id = SRC_RAD; break;  /* Radiance_Damage / the dummies hit */
    case K_BLAZE: raw = (SP_HOLY ? 0.04 : 0.08) * stored; id = SRC_BLAZE; break;
    case K_SMITE: raw = 50.0 + 0.80 * intel + 0.80 * r->str; id = SRC_SMITE; break;
    case K_SULF: raw = intel; id = SRC_SULF; break;  /* Sulfuras splash (map fix): INT + Potency, Magical Type */
    default: id = SRC_AUTO; magic = 0; break;
  }
  if (magic) {
    base = (raw + pot) * mag * spell_c * execute;
    if (kind == K_SWP) base *= aux;  /* Psychic Link */
  } else if (kind == K_AUTO) {
    base = (r->ad + pot * r->attack_potency + r->soul_rate * 5300.0 * target_hp(when))
           * (INC_OFF ? phy : glass) * execute
           * (INC_OFF ? r->auto_pct : 1.0 + atk_inc(r, s, when)) * attack_c;
    id = SRC_AUTO; ak = 1; typedk = INC_OFF ? 0 : -1;
  } else if (kind == K_SPLASH) {
    /* Fire Orb splash (map fix): 20 + 0.35 INT + Potency per dummy, Glass Cannon, the pool, no penetration */
    base = (20.0 + 0.35 * intel + pot) * glass * execute;
    id = SRC_SPLASH; ak = 0; typedk = -1; plain = 1;
  } else if (kind == K_ECHO) {
    /* the Sulfuras echo: DAMAGE_TYPE_ENHANCED, no Potency, no penetration, no pool, no Mallet */
    base = r->ad * (0.10 * (1.0 + r->luck)) * execute;
    id = SRC_ECHO; ak = 0; typedk = -1; pooled = 0; mallet = 0;
  } else {  /* K_HELL: no penetration */
    double hraw = (tg == 1) ? 96.0 : ((tg >= 4) ? 24.0 : 48.0);
    base = (hraw + pot) * glass * execute;
    id = SRC_HELL; ak = 0; typedk = -1; plain = 1;
  }
  double dealt = 0.0;
  for (int t = t0; t < t1; t++) {
    double amt = base * f * ((kind == K_ECHO) ? INC_ENH(p_armor(r, s, t, when, ak)) : p_armor(r, s, t, when, ak));
    if (pooled) amt *= p_pool(r, s, t, when);
    if (mallet) amt *= INC_MALLET(r, plain);
    if (amt != 0.0) dadd(s, id, amt);
    dealt += amt;
    if (typedk >= 0) inc_apoc(r, s, t, when, typedk, f);
    inc_bv(s, t, when, f);
    if (magic) p_insanity(r, s, amt);
    if (s->hp_on && f > 0.0) inc_dealt(r, s, when, amt / f, f);
  }
  if (kind == K_ECHO) inc_echo(r, s, when, r->crit, 2.0 + r->rating, dealt);
  if (kind == K_AUTO) {
    if (s->naaru_until > when) inc_dino(r, s, 0, when, hits);  /* Summons_Group not empty: the Naaru */
    inc_on_attack(r, s, 0, when, 1.0, r->crit, 2.0 + r->rating, intel, r->ad);
    if (s->hp_on) attack_heal(r, s, when, dealt);
  }
}

/* the priest's own heals (Healing Type, healer = target = the priest), rank 1 */
void p_heal(const Row* r, St* s, double now, double amount) {
  if (!s->hp_on) return;
  s->tnow = now;
  heal_ht(r, s, amount, 1);
  dinc_update(r, s);
}

/* the auto attack's swing now: Bloodhowl and Warlord's Battlemask through the layer */
double p_swing(const Row* r, St* s, double now) {
  double base = r->attack_base;
  if (r->imask & I_BHOWL) base *= 1.0 - 0.30 * (1.0 - hero_ratio(s, now));
  double v = r->aspd;
  if (r->imask & I_BMASK) v += 0.28 * bm_active(s, now);
  v = (4.0 <= v) ? 4.0 : v;
  v = (-0.8 >= v) ? -0.8 : v;
  return base / (1.0 + v);
}

void swp_apply(St* s, const Row* tl, const Row* sc, Sco* q, Comp* c, int comp, double now, int index) {
  double on = swp_on(s, index, now);
  if (on > 0.0) record_t(s, tl, sc, q, c, comp, now, K_SWPI, on, index, 1.0);
  if (!swp_any(s, tl->targets, now)) push(s, now + tl->swp_period, E_SWP);
  s->swp_e[index][0] = now + s->duration;
  s->swp_m[index][0] = 1.0;
  s->swp_n[index] = 1;
}

void naaru_hit(St* s, const Row* tl, const Row* sc, Sco* q, Comp* c, int comp, double now) {
  record(s, tl, sc, q, c, comp, now, K_NAARU, 1.0);
  /* the Discipline Naaru (o01O) heals the lowest ally hero within 600: the priest, (15 + 25 x rank + 0.5 INT) x 0.75 */
  if (s->direct && SP_DISC) p_heal(sc, s, now, (15.0 + 25.0 + 0.50 * sc->intel) * 0.75);
  if (TM(tl, T_NAAR)) {
    double v = s->ready[SW_MS] - (SP_DISC ? 0.20 : 0.40);
    s->ready[SW_MS] = (v > now) ? v : now;
  }
}

/* Renew_Timer: Holy 1 / (1.10 + 0.7% mastery), otherwise 1 s */
double p_renew_period(const Row* r, St* s) { return SP_HOLY ? 1.0 / (1.10 + (0.07 / 10.0) * MAST(r, s)) : 1.0; }

NI void resolve(St* s, const Row* tl, const Row* sc, Sco* q, Comp* c, int comp, int name, double now) {
  double thunder = 0.18 * (double)tl->targets;
  if (name == SW_MS) {
    record(s, tl, sc, q, c, comp, now, K_MIND, 1.0);
    if (TM(tl, T_TORM) && s->has[SW_SWP]) swp_apply(s, tl, sc, q, c, comp, now, 0);
    if (GM(tl, G_THUN) && !s->direct) record(s, tl, sc, q, c, comp, now, K_THUNDER, thunder);
  } else if (name == SW_VR) {
    push(s, now + (TM(tl, T_COSM) ? 1.5 : 2.0), E_VOID);
    if (GM(tl, G_THUN) && !s->direct) record(s, tl, sc, q, c, comp, now, K_THUNDER, thunder);
  } else if (name == SW_SWP) {
    int w = weakest_swp(s, tl->targets, now);
    swp_apply(s, tl, sc, q, c, comp, now, w);
    if (GM(tl, G_THUN) && !s->direct) record(s, tl, sc, q, c, comp, now, K_THUNDER, thunder);
  } else if (name == SW_DI) {
    s->naaru_until = now + (X4(sc, X4_I0SG) ? 14.0 : 10.0);
    push(s, now + 1.0, E_NAARU);
  } else if (name == SW_RAD) {
    if (SP_DISC) record(s, tl, sc, q, c, comp, now, K_RAD, (double)tl->targets);
    if (s->direct) {
      /* Radiance heals every ally within 250 of the point: the priest stands by the dummies */
      double rbase = 120.0 + 1.20 * sc->intel + 0.10 * sc->mana_max;
      p_heal(sc, s, now, SP_DISC ? rbase * (1.10 + 0.008 * MAST(sc, s)) * 0.60 : rbase);
    }
    if (TM(tl, T_RADI)) {
      double span = TM(tl, T_SPAN) ? 6.0 : 4.0;
      if (s->blaze_until <= now) push(s, now + 1.0, E_BLAZE);
      s->blaze_until = now + span;
      if (s->nw >= MAXW) { s->status = 5; return; }
      s->ws[s->nw] = now; s->we[s->nw] = s->blaze_until; s->nw++;
    }
    if (GM(tl, G_THUN) && !s->direct) record(s, tl, sc, q, c, comp, now, K_THUNDER, thunder);
  } else if (name == SW_REN) {
    if (s->renew_until > now) {
      record(s, tl, sc, q, c, comp, now, K_SMITE, (double)tl->targets);
      /* Renew_Instant on the priest: 100 + 50 x rank + 0.6 INT + 5% max HP */
      if (s->direct && s->hp_on) p_heal(sc, s, now, 150.0 + 0.60 * sc->intel + 0.05 * s->hp_max);
    }
    s->renew_until = now + 9.0;
    /* Renew_Timer (direct path with health): the first tick one period after the first Renew */
    if (s->direct && s->hp_on && !s->renew_tick) { s->renew_tick = 1; push(s, now + p_renew_period(sc, s), E_RENEW); }
    if (GM(tl, G_THUN) && !s->direct) record(s, tl, sc, q, c, comp, now, K_THUNDER, thunder);
  }
  if (name != SW_DI && TM(tl, T_PRAY) && now < s->naaru_until) naaru_hit(s, tl, sc, q, c, comp, now);
}

int choose(St* s, const Row* tl, double now) {
  int order[NS + 1];
  int n = 0;
  int any = 0;
  if (s->has[SW_SWP]) {
    for (int i = 0; i < tl->targets; i++) if (swp_kept(s, i, now + 1.0) < 0.5) { any = 1; break; }
  }
  if (any) order[n++] = SW_SWP;
  if (SP_SHADOW) { order[n++] = SW_DI; order[n++] = SW_MS; order[n++] = SW_VR; }
  else {
    if (s->has[SW_DI]) order[n++] = SW_DI;
    if (s->has[SW_RAD]) order[n++] = SW_RAD;
    if (s->has[SW_MS]) order[n++] = SW_MS;
    if (s->has[SW_REN]) order[n++] = SW_REN;
  }
  const double costs[NS] = {15.0, 25.0, 40.0, 30.0, 35.0, 20.0};
  for (int i = 0; i < n; i++) {
    int name = order[i];
    if (s->ready[name] <= now && s->mana >= costs[name]) {
      if (name == SW_DI && s->naaru_until > now) continue;
      return name;
    }
  }
  return -1;
}

void begin_cast(St* s, const Row* tl, int name, double now) {
  const double costs[NS] = {15.0, 25.0, 40.0, 30.0, 35.0, 20.0};
  recover_mana(s, tl, now);
  double spent = costs[name];
  s->mana -= spent;
  double back = spent * tl->cast_refund + tl->cast_refund_flat + tl->cast_refund_mastery * tl->mastery;
  double v = s->mana + back;
  s->mana = (v < tl->mana_max) ? v : tl->mana_max;
  s->ready[name] = now + s->spell_cd[name] * inc_hratio(tl);
#if REPORT
  if (s->nact < MAXA) { s->act_t[s->nact] = now; s->act_id[s->nact] = name; }
  s->nact++;
#endif
  if (tl->mask & S_SULF) s->armed = 1;
  s->busy_until = now + CAST_POINT + CAST_BACKSWING + tl->cast_lock;
  s->hero_ready = s->busy_until;
  push(s, now + CAST_POINT, E_FIN0 + name);
  if (s->direct) inc_cast(tl, s, now, name);
  if (s->direct && name == SW_MS) inc_stunned(tl, s, 0, now, 1.0, 0.0);  /* the stun of Mind Spike */
  if (s->direct && s->hp_on) { s->tnow = now; cast_heal(tl, s, now, spent); dinc_update(tl, s); }
}

/* shadow._fight_events on the timeline sheet; returns score_events total / FIGHT on the scored sheet */
#if REPORT
NI double fight(const Row* tl, const Row* sc, int bound, Comp* c, int comp, int* status_out, St* ks, Sco* kq) {
#else
NI double fight(const Row* tl, const Row* sc, int bound, Comp* c, int comp, int* status_out) {
#endif
  St s; Sco q;
  if (sc->x_any) tl = sc;  /* the timed item buffs change the row: one row */
#if REPORT
  s.nact = 0;
#endif
  sco_init(sc, &q);
#if TALENTS
  if (comp) {
    c->auto_w = 0.0; c->soul_w = 0.0; c->splash = 0.0; c->sulf_b = 0.0; c->sulf_s = 0.0; c->echo = 0.0;
    c->rad_b = 0.0; c->rad_s = 0.0; c->rad_pb = 0.0; c->rad_ps = 0.0;
    for (int k = 0; k < NMB; k++) { c->mb[k] = 0.0; c->ms[k] = 0.0; }
    c->swp_b = 0.0; c->swp_s = 0.0; c->swp_pb = 0.0; c->swp_ps = 0.0;
    c->hell_exec = 0.0; c->hell_raw = 0.0; c->blood = 0.0;
  }
#endif
  int spells[NS];
  int ns = cast_spells(tl, spells);
  for (int i = 0; i < NS; i++) { s.has[i] = 0; s.ready[i] = 0.0; s.spell_cd[i] = 0.0; }
  double di_cd = 16.0 - (TM(tl, T_PRAY) ? 1.0 : 0.0) - (TM(tl, T_NAAR) ? 1.0 : 0.0);
  const double base_cd[NS] = {6.0, 8.0, 10.0, di_cd, 8.0, 6.0};
  for (int i = 0; i < ns; i++) {
    int name = spells[i];
    double temp = tl->cd_temp * ((bound == name) ? 0.70 : 1.0);
    double v = (base_cd[name] * temp - (tl->flat_cdr + inc_flat(tl, base_cd[name]) + ((name == SW_RAD && X4(tl, X4_I0SH)) ? 2.0 : 0.0))) / (1.0 + tl->haste);
    s.spell_cd[name] = (v > 0.5) ? v : 0.5;
    s.has[name] = 1;
  }
  s.mana = tl->mana_max;
  s.mana_time = 0.0;
  for (int i = 0; i < MAXT; i++) s.swp_n[i] = 0;
  s.naaru_until = 0.0; s.blaze_until = 0.0; s.renew_until = 0.0;
  s.hero_ready = 0.0; s.busy_until = 0.0;
  s.duration = TM(tl, T_LINK) ? 12.0 : 10.0;
  s.seq = 0u; s.hn = 0; s.nw = 0; s.armed = 0; s.status = 0; s.nb = 0;
  /* the direct path: tl == sc (value_of) */
  s.direct = sc->direct; s.lm = 1.0 + sc->luck; s.tnow = 0.0; s.dnord = 0; s.dseen = 0UL; s.ins_acc = 0.0; s.renew_tick = 0; s.deva = 0.0;
  for (int t = 0; t < MAXT; t++) { s.chill_exp[t] = 0.0; s.cold_acc[t] = 0.0; }
  if (s.direct) {
    inc_init(sc, &s, sc->targets, TM(sc, T_INSA | T_DEVA) ? 1 : 0, 0);
    s.bv_g = GM(sc, G_BLOOD) ? 1 : 0;
    s.bv_on = INC_BV_ON(sc, s.bv_g);
    if (TM(sc, T_INSA)) push(&s, 1.0, E_INSA);
  }
  push(&s, 0.0, E_SWING);
  if (GM(tl, G_HELL)) push(&s, 0.0, E_HELL);
  int targets = tl->targets;

  int guard = 0;
  int hit_j = -1, hit_k = -1;
  if (s.direct) inc_start(sc, &s);
  while (s.hn > 0) {
    if (s.status) break;
    if (++guard > 200000) { s.status = 6; break; }
    double event_time = s.hq_w[0];
    double next_inc = 1.0e9;
    if (s.direct) {
      inc_bv_flush(sc, &s, sc->intel, 0);
      s.ready[SW_REN] = inc_hourglass(sc, &s, s.last_w, s.ready[SW_REN], s.spell_cd[SW_REN]);  /* Q: Renew A0NC */
      if (s.hits_on || s.hp_on) next_inc = inc_next(&s, targets, &hit_j, &hit_k);
      if (next_inc < event_time && next_inc < FIGHT) event_time = next_inc;
    }
    while (s.hero_ready <= event_time && s.hero_ready < FIGHT) {
      recover_mana(&s, tl, s.hero_ready);
      int name = choose(&s, tl, s.hero_ready);
      if (name < 0) break;
      begin_cast(&s, tl, name, s.hero_ready);
    }
    if (s.direct && next_inc == event_time && next_inc < s.hq_w[0]) {
      s.tnow = next_inc;
      if (s.hp_on) regen_adv(sc, &s, next_inc);
      inc_event(sc, &s, next_inc, hit_j, hit_k, targets);
      continue;
    }
    double when; int kind;
    pop(&s, &when, &kind);
    if (when >= FIGHT) break;
    if (s.direct) { s.tnow = when; if (s.hp_on) regen_adv(sc, &s, when); }
    if (kind == E_SWING) {
      if (when < s.busy_until) {
        push(&s, s.busy_until, E_SWING);
      } else {
        record(&s, tl, sc, &q, c, comp, when, K_AUTO, 1.0);
        double gain = tl->attack_mana + tl->attack_mana_pct * tl->mana_max;
        if (tl->attack_mana_crit != 0.0) {
          double cc = (100.0 < tl->crit) ? 100.0 : tl->crit;
          gain *= 1.0 + cc / 100.0;
        }
        double v = s.mana + gain;
        s.mana = (v < tl->mana_max) ? v : tl->mana_max;
        if (tl->mask & S_SULF) {
          if (s.armed) {
            s.armed = 0;
            record(&s, tl, sc, &q, c, comp, when, K_SULF, (double)targets);
          }
          record(&s, tl, sc, &q, c, comp, when, K_ECHO, 1.0);
        }
        if (tl->mask & S_ORB) record(&s, tl, sc, &q, c, comp, when, K_SPLASH, (double)targets);
        if (s.direct) {
          /* Frost Orb I0NS chills the attacked dummy 4 s; Ice Cleaver's Ice Nova 18% x Luck every dummy; Blade of the
           * Fallen Seraph: the attack costs 1% max HP */
          if (sc->imask & I_FORB) cls_chill(sc, &s, 0, when, 1.0);
          if (sc->imask & I_ICLE) for (int t = 0; t < targets; t++) cls_chill(sc, &s, t, when, chance01(0.18 * s.lm));
          if (sc->imask & I_SERA) {
            if (s.hp_on) hp_add(&s, -0.01 * s.hp_max);
            taken_event(sc, &s, when, 1.0, 0.0);
            if (s.hp_on) dinc_update(sc, &s);
          }
        }
        double st = when + tl->stun_ps;
        if (st > s.hero_ready) s.hero_ready = st;
        push(&s, when + (s.direct ? p_swing(sc, &s, when) : tl->swing) + tl->stun_ps, E_SWING);
      }
    } else if (kind >= E_FIN0 && kind < E_FIN0 + NS) {
      resolve(&s, tl, sc, &q, c, comp, kind - E_FIN0, when);
    } else if (kind == E_SWP) {
      double active = 0.0;
      for (int i = 0; i < targets; i++) active = active + swp_on(&s, i, when);
      if (active > 1e-9) {
        if (s.direct) {
          double lf = TM(sc, T_LINK) ? (1.15 + 0.10 * active) : 1.0;
          for (int i = 0; i < targets; i++) {
            double on = swp_on(&s, i, when);
            if (on > 0.0) record_t(&s, tl, sc, &q, c, comp, when, K_SWP, on, i, lf);
            if (on > 0.0 && X4(sc, X4_I0SE)) {  /* Sealed Maiden's Spaulders: the tick applies the spell again */
              double p = on * chance01(0.12 * s.lm);
              record_t(&s, tl, sc, &q, c, comp, when, K_SWPI, p, i, 1.0);
              swp_maybe(&s, i, when, p);
            }
          }
        } else record(&s, tl, sc, &q, c, comp, when, K_SWP, active);
        push(&s, when + tl->swp_period, E_SWP);
      }
    } else if (kind == E_VOID) {
      record(&s, tl, sc, &q, c, comp, when, K_VOID, (double)targets);
      if (TM(tl, T_COSM)) {
        double pv = 0.25 * (1.0 + tl->luck);
        double p = (pv < 1.0) ? pv : 1.0;
        for (int i = 0; i < targets; i++) {
          double on = swp_on(&s, i, when);
          if (on > 0.0) record_t(&s, tl, sc, &q, c, comp, when, K_SWPI, p * on, i, 1.0);
          if (!swp_any(&s, targets, when) && p > 0.0) push(&s, when + tl->swp_period, E_SWP);
          swp_maybe(&s, i, when, p);
        }
      }
    } else if (kind == E_NAARU) {
      if (when <= s.naaru_until) {
        naaru_hit(&s, tl, sc, &q, c, comp, when);
        if (when + 1.0 <= s.naaru_until) push(&s, when + 1.0, E_NAARU);
      }
    } else if (kind == E_HELL) {
      record(&s, tl, sc, &q, c, comp, when, K_HELL, (double)targets);
      push(&s, when + 1.25, E_HELL);
    } else if (kind == E_BLAZE) {
      if (when <= s.blaze_until) {
        record(&s, tl, sc, &q, c, comp, when, K_BLAZE, (double)targets);
        if (when + 1.0 <= s.blaze_until) push(&s, when + 1.0, E_BLAZE);
      }
    } else if (kind == E_INSA) {
      /* Insanity (every 1 s while Insanity_Amount > 0): the priest takes it, at most 75% max HP (negm_0344, magic) */
      if (s.ins_acc > 0.0) {
        double d = s.ins_acc;
        if (d > 0.75 * s.hp_max) d = 0.75 * s.hp_max;
        s.ins_acc = 0.0;
        if (s.hp_on) hp_add(&s, -d);
        taken_event(sc, &s, when, 1.0, 0.0);
        if (s.hp_on) dinc_update(sc, &s);
      }
      push(&s, when + 1.0, E_INSA);
    } else if (kind == E_RENEW) {
      /* Renew_Periodic on the priest while B004 lasts: 20 + 10 x rank + 0.25 INT + 1.5% max HP (I0SF: x (1 + 0.35 x
       * missing health)) */
      if (s.renew_until > when) {
        double h = 30.0 + 0.25 * sc->intel + (0.03 / 2.0) * s.hp_max;
        if (sc->mask & S_SPAU) h *= 1.0 + 0.35 * (1.0 - hero_ratio(&s, when));
        p_heal(sc, &s, when, h);
      }
      push(&s, when + p_renew_period(sc, &s), E_RENEW);
    }
    if (s.nb) flush(&s, sc, &q, c, comp);
  }
  if (s.status) { *status_out = s.status; return 0.0; }
  if (s.direct) {
    inc_bv_flush(sc, &s, sc->intel, 1);
    if (s.status) { *status_out = s.status; return 0.0; }
    double dt = 0.0;
    for (int i = 0; i < s.dnord; i++) dt += s.dsrc[s.dord[i]];
#if REPORT
    recover_mana(&s, tl, FIGHT);
    for (int i = 0; i < s.dnord; i++) { q.src[s.dord[i]] = s.dsrc[s.dord[i]]; q.ord[i] = s.dord[i]; }
    q.nord = s.dnord;
    *ks = s; *kq = q;
#endif
    return dt / FIGHT;
  }
  double taken = armor_taken(sc, 15.0 - sc->armor_pen);
  double taken_stab = armor_taken(sc, 15.0);
  double total = 0.0;
  for (int i = 0; i < q.nord; i++) {
    int id = q.ord[i];
    total += q.src[id] * ((id == SRC_STAB) ? taken_stab : taken);
  }
#if REPORT
  recover_mana(&s, tl, FIGHT);
  for (int i = 0; i < q.nord; i++) { int id = q.ord[i]; q.src[id] = q.src[id] * ((id == SRC_STAB) ? taken_stab : taken); }
  *ks = s; *kq = q;
#endif
  return total / FIGHT;
}

#define IDX(item, slots, leg, orb, amp) (((((long)(item) * 7 + (slots)) * 2 + (leg)) * 2 + (orb)) * 2 + (amp))

typedef struct {
  __global const long* dp0; __global const long* dp1; long count_without; long total;
  int npieces; __global const int* pkind; __global const int* pamp;
  __global const double* fold; __global const double* uniq; __global const ulong* pmask; __global const int* psrc;
  int nmag; __global const int* mag_kind; __global const int* mag_id; __global const double* mag_amt;
  int nphy; __global const int* phy_kind; __global const int* phy_id; __global const double* phy_amt;
  __global const double* base; __global const ulong* ek; __global const double* ev; int ne;
  __global const double* negt;
  __global const ulong* pimask; __global const double* pinc;
} Tab;

/* farm chunk -> six piece ids; 0 on success */
NI int unrank(Tab* T, long index, int* chosen) {
  if (index < 0 || index >= T->total) return 1;
  __global const long* table = T->dp0;
  long rank = index;
  if (index >= T->count_without) { table = T->dp1; rank = index - T->count_without; }
  int item = 0, slots = 6, leg = 0, orb = 0, amp = 0, guard = 0, k = 0;
  while (slots > 0) {
    if (++guard > 100000 || item >= T->npieces || k > 6) return 1;
    long skip = table[IDX(item + 1, slots, leg, orb, amp)];
    if (rank < skip) { item++; continue; }
    rank -= skip;
    int kind = T->pkind[item];
    if (T->pamp[item]) {
      chosen[k++] = item; item++; slots--; amp = 1;
      continue;
    }
    if (kind == 1) {
      int taken = 0;
      for (int count = 1; count <= slots; count++) {
        long branch = table[IDX(item + 1, slots - count, leg, orb, amp)];
        if (rank < branch) {
          for (int cc = 0; cc < count; cc++) chosen[k++] = item;
          item++; slots -= count; taken = 1;
          break;
        }
        rank -= branch;
      }
      if (!taken) return 1;
      continue;
    }
    if (kind == 2) { if (leg) return 1; leg = 1; }
    else if (kind == 3) { if (orb) return 1; orb = 1; }
    chosen[k++] = item; item++; slots--;
  }
  return (rank != 0 || k != 6) ? 1 : 0;
}

int present(Tab* T, int kind, int id, const int* chosen, uint tmask, uint gmask) {
  if (kind == 0) { for (int si = 0; si < 6; si++) if (chosen[si] == id) return 1; return 0; }
  if (kind == 1) return (gmask >> id) & 1u;
  return (tmask >> id) & 1u;
}

/* math.exp of the host Python, looked up by the exact argument bits */
double exp_lookup(Tab* T, double x, int* status, ulong* miss) {
  ulong key = as_ulong(x);
  int lo = 0, hi = T->ne;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (T->ek[mid] < key) lo = mid + 1; else hi = mid;
  }
  if (lo < T->ne && T->ek[lo] == key) return T->ev[lo];
  *status = 7;
  *miss = key;
  return 0.0;
}

/* shadow.character(build) with bake_timed_buffs=True; 0 or a status */
NI int sheet(Tab* T, Row* r, const int* chosen, uint tmask, uint gmask, const int* pts, int targets, int* group, ulong* miss) {
  int first[6];
  inc_sheet_init(r); r->heal_power += INC_ESC_HEAL(pts); r->pet_sum = INC_ESC_PET(pts);
  double intel = T->base[0], strength = T->base[1], agility = T->base[2];
  /* ESC: health, mana, healing, haste, attack_speed, damage, crit, potency, mastery, luck, pet */
  double potency = 0.5 * (double)pts[7];
  double mastery = (double)pts[8];
  double damage = 2.0 * (double)pts[5] + LVL_DAMAGE;
  double mana = 20.0 * (double)pts[1] + LVL_MANA;
  double crit = (double)pts[6];
  double rating = 0.0;
  double haste = 0.01 * (double)pts[3];
  double aspd = 0.02 * (double)pts[4];
  ulong mask = 0;
  int n_core = 0, n_sulg = 0, sc = 0, sc65 = 0, has_shop = 0, has_drop = 0;
  for (int si = 0; si < 6; si++) {
    int p = chosen[si];
    if (p < 0) { first[si] = 0; continue; }  /* explicit pieces: empty slot */
    int f1 = 1;
    for (int j = 0; j < si; j++) if (chosen[j] == p) { f1 = 0; break; }
    first[si] = f1;
    __global const double* f = T->fold + ((long)p * 2 + (f1 ? 0 : 1)) * NF;
    intel = intel + f[0];
    intel = intel + f[1];
    strength = strength + f[2];
    strength = strength + f[3];
    agility = agility + f[4];
    agility = agility + f[5];
    intel = intel + f[6];
    potency += f[7];
    mastery += f[8];
    damage += f[9];
    mana += f[10];
    crit += f[11];
    rating += f[12];
    haste += f[13];
    aspd += f[14];
    ulong m = T->pmask[p];
    mask |= m;
    INC_COPY(r, T, p);
    if (f1) INC_FOLD(r, T->pinc + (long)p * NINC);
    if (m & S_CORE) n_core++;
    if (m & S_SULG) n_sulg++;
    __global const double* u = T->uniq + (long)p * NU;
    if (u[11] != 0.0) sc = 1;
    if (u[12] != 0.0) sc65 = 1;
    if (T->psrc[p] == 1) has_shop = 1;
    else if (T->psrc[p] == 2) has_drop = 1;
  }
  r->tmask = tmask; r->gmask = gmask; r->mask = mask; r->negt = T->negt;
  r->agi = agility; r->healing_power = (double)pts[2]; r->pet_damage = 0.015 * (double)pts[10];
  *group = (has_shop && has_drop) ? 3 : has_shop ? 1 : has_drop ? 2 : 0;
  if (GM(r, G_FORT)) intel += 4.0 + 2.0 * LEVEL;
  if (GM(r, G_SUPR)) mastery += 20.0;
  damage = 10.0 + 0.75 * intel + damage;
  mana = 175.0 + 7.0 * intel + mana;
  if (TM(r, T_CLAI)) crit += 8.0;
  if (GM(r, G_ANIM)) { crit += 12.0; rating += 0.15; }
  if (GM(r, G_MIND)) haste += 0.07;
  double agility_speed = 0.004 * agility;
  agility_speed = (1.0 <= agility_speed) ? 1.0 : agility_speed;
  double asum = aspd + agility_speed;
  asum = (4.0 <= asum) ? 4.0 : asum;
  aspd = (-0.8 >= asum) ? -0.8 : asum;
  double attack_base = 2.0 * ((mask & S_GALA) ? 1.20 : 1.0);
  double luck = 0.01 * (double)pts[9];
  for (int si = 0; si < 6; si++) if (first[si]) luck += T->uniq[(long)chosen[si] * NU + 13];
  if (GM(r, G_FORTUNE)) luck += 0.15;
  if (GM(r, G_FREN)) {
    double unbuffed = attack_base / (1.0 + aspd);
    double fc = 0.18 * (1.0 + luck);
    fc = (fc < 1.0) ? fc : 1.0;
    double uptime = 5.0 / (5.0 + unbuffed / fc);
    double a = aspd + 0.32 * uptime;
    a = (4.0 <= a) ? 4.0 : a;
    aspd = (-0.8 >= a) ? -0.8 : a;
  }
  double flat_cdr = 0.0;
  if (GM(r, G_MIND)) flat_cdr += 0.20;
  if (mask & S_FLSK) flat_cdr += 0.50;
  if (mask & S_I03C) flat_cdr += 0.50;
  if (mask & S_I00L) flat_cdr += 1.50;
  if (mask & S_I00Y) flat_cdr -= 1.00;
  double cd_temp = 1.0;
  if (mask & S_HARN) cd_temp *= 0.92;
  if (mask & S_ATIE) cd_temp *= 0.87;
  double cd_inc = 1.0;
  cd_inc += 0.12 * (double)n_core;
  cd_inc += 0.10 * (double)n_sulg;
  cd_temp *= cd_inc;

  double stun_ps = 0.0, cast_lock = 0.0, armor_pen = 0.0, crit_as = 0.0, crit_as_dur = 0.0;
  double stab_ch = 0.0, stab_ra = 0.0, auto_pct = 1.0, regen_rate = 0.0, mp5 = 0.0, flat_h = INC_ESC_HP(pts);
  double keep = 1.0, rflat = 0.0, rmast = 0.0, persec = 0.0, aflat = 0.0, apct = 0.0, dpct = 0.0;
  int dap = 0, acrit = 0, nexec = 0;
  for (int si = 0; si < 6; si++) {
    if (!first[si]) continue;
    __global const double* u = T->uniq + (long)chosen[si] * NU;
    stun_ps += u[0];
    cast_lock += u[1];
    if (u[2] != 0.0) dap = 1;
    armor_pen += u[3];
    crit_as += u[4];
    crit_as_dur = (crit_as_dur >= u[5]) ? crit_as_dur : u[5];
    stab_ch += u[6];
    stab_ra = (stab_ra >= u[7]) ? stab_ra : u[7];
    auto_pct += u[8];
    if (u[10] > 0.0) { r->ex_thr[nexec] = u[9]; r->ex_pct[nexec] = u[10]; nexec++; }
    regen_rate += u[14];
    for (int j = 0; j < 4; j++) mp5 += u[15 + j];
    for (int j = 0; j < 4; j++) keep *= u[19 + j];
    for (int j = 0; j < 4; j++) rflat += u[23 + j];
    for (int j = 0; j < 4; j++) rmast += u[27 + j];
    for (int j = 0; j < 4; j++) persec += u[31 + j];
    for (int j = 0; j < 4; j++) aflat += u[35 + j];
    for (int j = 0; j < 4; j++) apct += u[39 + j];
    if (u[43] != 0.0) acrit = 1;
    for (int j = 0; j < 4; j++) dpct += u[44 + j];
    flat_h += u[48];
  }
  if (crit_as > 0.0 && crit > 0.0 && crit_as_dur > 0.0) {
    double base_speed = aspd;
    for (int it = 0; it < 2; it++) {
      double swing = attack_base / (1.0 + aspd);
      double cc = (100.0 < crit) ? 100.0 : crit;
      double rate = cc / 100.0 / swing;
      int st = 0;
      double e = exp_lookup(T, (-rate) * crit_as_dur, &st, miss);
      if (st) return st;
      double uptime = 1.0 - e;
      double a = base_speed + crit_as * uptime;
      a = (4.0 <= a) ? 4.0 : a;
      aspd = (-0.8 >= a) ? -0.8 : a;
    }
  }
  double mag_sum = 0.0, phys_sum = 0.0;
  for (int e = 0; e < T->nmag; e++)
    if (present(T, T->mag_kind[e], T->mag_id[e], chosen, tmask, gmask)) mag_sum += T->mag_amt[e];
  for (int e = 0; e < T->nphy; e++)
    if (present(T, T->phy_kind[e], T->phy_id[e], chosen, tmask, gmask)) phys_sum += T->phy_amt[e];
  double stat = (1.20 + 0.10 * intel) * (1.0 + regen_rate);
  stat += mp5 / 5.0;
  stat += persec * mana;
  if (GM(r, G_REPL)) stat += 1.50 + 0.0075 * mana;

  r->intel = intel; r->str = strength; r->potency = potency; r->mastery = mastery; r->ad = damage;
  r->mana_max = mana; r->crit = (100.0 <= crit) ? 100.0 : crit; r->rating = rating; r->haste = haste; r->aspd = aspd;
  r->spell_mult = sc65 ? 1.65 : 1.50;
  r->flat_cdr = flat_cdr; r->cd_temp = cd_temp; r->stun_ps = stun_ps; r->cast_lock = cast_lock;
  r->attack_potency = dap ? 2.0 : 1.0; r->auto_pct = auto_pct; r->armor_pen = armor_pen;
  r->soul_rate = (mask & S_SOUL) ? 0.003 : 0.0; r->stab_chance = stab_ch; r->stab_ratio = stab_ra;
  r->luck = luck;
  r->attack_base = attack_base;
  r->swing = attack_base / (1.0 + aspd);
  r->swp_period = 1.0 / (1.0 + haste);
  r->mana_regen = stat * 0.80;
  r->cast_refund = 1.0 - keep; r->cast_refund_flat = rflat; r->cast_refund_mastery = rmast;
  r->attack_mana = aflat; r->attack_mana_pct = apct; r->attack_mana_crit = acrit ? 1.0 : 0.0; r->damage_mana_pct = dpct;
  r->mag_sum = mag_sum; r->phys_sum = phys_sum;
  r->spell_crit = sc; r->nexec = nexec; r->targets = targets;
  /* incoming layer: health 230 + 15 STR + item health lines (O009), armour 0.1 AGI + items */
  r->flat_health = flat_h;
  r->hp = (230.0 + 15.0 * strength) + flat_h;
  r->armor_hero = 0.1 * agility + r->item_armor;
  (void)inc_sheet_finish(r, r->hp);
  /* the direct path: anything of the incoming layer, a map fix or Insanity in the build (docs/priest.md) */
  r->direct = !INC_OFF && (r->x_any || r->imask != 0UL || r->im2 != 0.0 || r->pool_flat != 0.0 || r->voodoo != 0.0
              || r->armor_pen != 0.0 || (mask & (S_ORB | S_SULF | S_VOID | S_ICLV)) != 0UL || GM(r, G_BLOOD)
              || TM(r, T_INSA | T_DEVA));
  return 0;
}

/* mode 0: shadow.simulate(...).dps; mode 1: farm.score._priest ESC score (compile + score_compiled).
 * REPORT: keeps the best Diamond Ring binding's state (bound: its spell, -1 without the ring) */
#if REPORT
double value_of(Tab* T, const int* chosen, uint tmask, uint gmask, const int* pts, const int* tlpts, int mode, int targets,
                int* status, int* group, ulong* miss, Row* rsc, St* ks, Sco* kq, int* bound_out) {
#else
double value_of(Tab* T, const int* chosen, uint tmask, uint gmask, const int* pts, const int* tlpts, int mode, int targets,
                int* status, int* group, ulong* miss) {
#endif
  Row sc;
  int st = sheet(T, &sc, chosen, tmask, gmask, pts, targets, group, miss);
  if (st) { *status = st; return 0.0; }
#if REPORT
  *rsc = sc;
#endif
  int same = 1;
  for (int j = 0; j < NP; j++) if (pts[j] != tlpts[j]) { same = 0; break; }
  Row tl;
  if (same || sc.direct) {  /* the direct path runs its own points (no timeline cache) */
    tl = sc;
  } else {
    int g2 = 0;
    st = sheet(T, &tl, chosen, tmask, gmask, tlpts, targets, &g2, miss);
    if (st) { *status = st; return 0.0; }
  }
#if TALENTS
  int comp = mode == 1 && !sc.direct;  /* the direct path: mode 1 is the fight itself */
#else
  int comp = 0;
#endif
  Comp best_c, c;
  double best = 0.0;
  int spells[NS];
  int ring = (sc.mask & S_RING) != 0;
  int nv = ring ? cast_spells(&sc, spells) : 1;
#if REPORT
  St ts; Sco tq;
#endif
  for (int i = 0; i < nv; i++) {
#if REPORT
    double d = fight(&tl, &sc, ring ? spells[i] : -1, &c, comp, status, &ts, &tq);
#else
    double d = fight(&tl, &sc, ring ? spells[i] : -1, &c, comp, status);
#endif
    if (*status) return 0.0;
    if (i == 0 || d > best) {
      best = d;
      if (comp) best_c = c;
#if REPORT
      *ks = ts; *kq = tq; *bound_out = ring ? spells[i] : -1;
#endif
    }
  }
  if (!comp) return best;
  double total = score_compiled(&sc, &best_c, status);
  return total / FIGHT;
}

#if !REPORT
double row_value(Tab* T, long index, uint tmask, uint gmask, const int* pts, const int* tlpts, int mode, int targets,
                 int* status, int* group, ulong* miss) {
  int chosen[6];
  if (unrank(T, index, chosen)) { *status = 1; *group = 0; return 0.0; }
  return value_of(T, chosen, tmask, gmask, pts, tlpts, mode, targets, status, group, miss);
}
#endif

#define TAB_ARGS \
    __global const long* dp0, __global const long* dp1, const long count_without, const long total, \
    const int npieces, __global const int* pkind, __global const int* pamp, \
    __global const double* fold, __global const double* uniq, __global const ulong* pmask, __global const int* psrc, \
    const int nmag, __global const int* mag_kind, __global const int* mag_id, __global const double* mag_amt, \
    const int nphy, __global const int* phy_kind, __global const int* phy_id, __global const double* phy_amt, \
    __global const double* base, __global const double* negt, __global const ulong* pimask, __global const double* pinc, \
    __global const ulong* ek, __global const double* ev, const int ne

#define TAB_INIT \
  Tab T; T.dp0 = dp0; T.dp1 = dp1; T.count_without = count_without; T.total = total; \
  T.npieces = npieces; T.pkind = pkind; T.pamp = pamp; T.fold = fold; T.uniq = uniq; T.pmask = pmask; T.psrc = psrc; \
  T.nmag = nmag; T.mag_kind = mag_kind; T.mag_id = mag_id; T.mag_amt = mag_amt; \
  T.nphy = nphy; T.phy_kind = phy_kind; T.phy_id = phy_id; T.phy_amt = phy_amt; \
  T.base = base; T.ek = ek; T.ev = ev; T.ne = ne; T.negt = negt; T.pimask = pimask; T.pinc = pinc;

#if !REPORT
__kernel void priest_bare(const long start, const int n, const int targets, TAB_ARGS,
    __global double* out_dps, __global uchar* out_group, __global uchar* out_status, __global ulong* out_miss)
{
  int gid = get_global_id(0);
  if (gid >= n) return;
  TAB_INIT
  int pts[NP];
  for (int j = 0; j < NP; j++) pts[j] = 0;
  int status = 0, group = 0;
  ulong miss = 0;
  double d = row_value(&T, start + gid, 0u, 0u, pts, pts, 0, targets, &status, &group, &miss);
  out_dps[gid] = d;
  out_group[gid] = (uchar)group;
  out_status[gid] = (uchar)status;
  out_miss[gid] = miss;
}

__kernel void priest_rows(const int n, const int targets, const int mode, __global const long* chunks,
    __global const uint* tmasks, __global const uint* gmasks, __global const int* points, __global const int* tlpoints,
    TAB_ARGS, __global double* out_dps, __global uchar* out_group, __global uchar* out_status, __global ulong* out_miss)
{
  int gid = get_global_id(0);
  if (gid >= n) return;
  TAB_INIT
  int pts[NP], tlp[NP];
  for (int j = 0; j < NP; j++) { pts[j] = points[(long)gid * NP + j]; tlp[j] = tlpoints[(long)gid * NP + j]; }
  int status = 0, group = 0;
  ulong miss = 0;
  double d = row_value(&T, chunks[gid], tmasks[gid], gmasks[gid], pts, tlp, mode, targets, &status, &group, &miss);
  out_dps[gid] = d;
  out_group[gid] = (uchar)group;
  out_status[gid] = (uchar)status;
  out_miss[gid] = miss;
}
#endif

/* Explicit pieces (-1 = empty slot): the one-slot screen, fixtures and any build outside the pool's 6-item ranks */
int picks_ok(Tab* T, __global const int* picks, long gid, int* chosen) {
  for (int j = 0; j < 6; j++) {
    int p = picks[gid * 6 + j];
    if (p >= T->npieces) return 0;
    chosen[j] = (p < 0) ? -1 : p;
  }
  return 1;
}

#if !REPORT
__kernel void priest_pick(const int n, const int targets, const int mode, __global const int* picks,
    __global const uint* tmasks, __global const uint* gmasks, __global const int* points, TAB_ARGS,
    __global double* out_dps, __global uchar* out_group, __global uchar* out_status, __global ulong* out_miss)
{
  int gid = get_global_id(0);
  if (gid >= n) return;
  TAB_INIT
  int pts[NP];
  for (int j = 0; j < NP; j++) pts[j] = points[(long)gid * NP + j];
  int status = 0, group = 0, chosen[6];
  ulong miss = 0;
  double d = 0.0;
  if (!picks_ok(&T, picks, gid, chosen)) status = 1;
  else d = value_of(&T, chosen, tmasks[gid], gmasks[gid], pts, pts, mode, targets, &status, &group, &miss);
  out_dps[gid] = d;
  out_group[gid] = (uchar)group;
  out_status[gid] = (uchar)status;
  out_miss[gid] = miss;
}
#else
#define NSTAT 25
__kernel void priest_report(const int n, const int targets, __global const int* picks,
    __global const uint* tmasks, __global const uint* gmasks, __global const int* points, TAB_ARGS,
    __global double* out_dps, __global uchar* out_group, __global uchar* out_status, __global ulong* out_miss,
    __global double* out_src, __global int* out_ord, __global int* out_nord, __global double* out_mana,
    __global double* out_act_t, __global int* out_act_id, __global int* out_nact, __global double* out_stats,
    __global int* out_bound)
{
  int gid = get_global_id(0);
  if (gid >= n) return;
  TAB_INIT
  int pts[NP];
  for (int j = 0; j < NP; j++) pts[j] = points[(long)gid * NP + j];
  int status = 0, group = 0, chosen[6], bound = -1;
  ulong miss = 0;
  double d = 0.0;
  St ks; Sco kq; Row r;
  ks.nact = 0; ks.mana = 0.0; kq.nord = 0; r.mana_max = 0.0;
  if (!picks_ok(&T, picks, gid, chosen)) status = 1;
  else d = value_of(&T, chosen, tmasks[gid], gmasks[gid], pts, pts, 0, targets, &status, &group, &miss, &r, &ks, &kq, &bound);
  out_dps[gid] = d; out_group[gid] = (uchar)group; out_status[gid] = (uchar)status; out_miss[gid] = miss;
  out_bound[gid] = bound;
  out_nord[gid] = kq.nord;
  for (int i = 0; i < NSRC; i++) {
    out_ord[(long)gid * NSRC + i] = (i < kq.nord) ? kq.ord[i] : -1;
    out_src[(long)gid * NSRC + i] = (i < kq.nord) ? kq.src[kq.ord[i]] : 0.0;
  }
  out_mana[gid] = (status == 0 && r.mana_max > 0.0) ? 100.0 * ks.mana / r.mana_max : 0.0;
  out_nact[gid] = ks.nact;
  for (int i = 0; i < MAXA; i++) {
    out_act_t[(long)gid * MAXA + i] = (i < ks.nact) ? ks.act_t[i] : 0.0;
    out_act_id[(long)gid * MAXA + i] = (i < ks.nact) ? ks.act_id[i] : -1;
  }
  __global double* o = out_stats + (long)gid * NSTAT;
  if (status == 0) {
    o[0] = r.intel; o[1] = r.str; o[2] = r.agi; o[3] = r.ad; o[4] = r.potency; o[5] = r.mastery; o[6] = r.crit;
    o[7] = r.rating; o[8] = r.haste; o[9] = r.aspd; o[10] = r.luck; o[11] = r.healing_power; o[12] = r.pet_damage;
    o[13] = r.mana_max; o[14] = r.mana_regen; o[15] = r.swing; o[16] = r.swp_period; o[17] = r.cd_temp;
    o[18] = r.flat_cdr; o[19] = r.armor_pen; o[20] = r.spell_mult; o[21] = r.spell_crit ? 1.0 : 0.0;
    o[22] = r.attack_potency; o[23] = r.auto_pct; o[24] = r.cast_lock;
  }
}
#endif
"""

KERNEL = (KERNEL.replace("@INC_HEAD@", INC.INC_HEAD + "#define NINC %d\n" % INC.NINC + INC.spell_code("priest") + "#define CLS_MAG mag_sum\n#define CLS_PHY phys_sum\n")
          .replace("@INC_ROW_FIELDS@", INC.INC_ROW_FIELDS).replace("@INC_ST_FIELDS@", INC.INC_ST_FIELDS)
          .replace("@INC_C1@", INC.INC_C1).replace("@INC_C2@", INC.INC_C2))

SPECIAL_BITS = {
    "I00D": 0, "I0BR": 1, "I07O": 2, "I0JO": 3, "I0QT": 4, "I096": 5, "I03C": 6, "I00L": 7,
    "I00Y": 8, "I07P": 9, "I048": 10, "I03L": 11, "tlum": 12, "I0FW": 13, "I07Y": 14, "I055": 15, "I0SF": 16,
}
TALENT_BITS = {
    "I0KF": 0, "I0HL": 1, "I0PU": 2, "I0PS": 3, "I0HP": 4, "I0SA": 5, "I0SB": 6, "I0SC": 7,
    "I0KG": 8, "I0MJ": 9, "I0KH": 10, "I0PT": 11,
}
GLYPH_BITS = {
    "I0EN": 17, "I0H4": 18, "I0HB": 19,
    "I07B": 0, "I0AV": 1, "I0EK": 2, "I0GZ": 3, "I0H3": 4, "I0H5": 5, "I0H6": 6, "I0HC": 7,
    "I0JA": 8, "I0OF": 9, "I0H0": 10, "I0EJ": 11,
}
# Codes the priest oracle never reads: picking them changes nothing in the fight.
# Part B (2026-12-08): the incoming layer runs on the direct (per event, per dummy) path, which every build with an
# incoming-layer item, a pool / Voodoo item, armour penetration, Fire Orb, Sulfuras, Voidseeker, Iron Cleaver, the Blood
# Violence glyph or Insanity takes (no timeline cache there: the fight runs its own points); every other build keeps
# score_events (bit-exact). Insanity depends on the hero's health (x 1.30 below 40%, its self-damage).
INCOMING_TALENTS = frozenset({"I0PU"})
INCOMING_ITEMS = INC.INCOMING_ITEMS
# Map fixes of the direct path and item effects the old model lacked (fixtures re-frozen as model_fix):
# penetration only on attacks (I0NT, I0QN), Sulfuras I0BR, Fire Orb I07O, Voidseeker I07Y, Iron Cleaver I055 and the
# item / glyph effects of the layer.
MODEL_FIX_ITEMS = frozenset({"I07W", "I08P", "I06O", "I041", "I0DC", "ram1", "I0P2", "I0FF", "I0HH", "I09E", "I0HR",
                             "I06K", "I07U", "I0BR", "I07O", "I07Y", "I055", "I0NT", "I0QN", "lgdh", "I08J"})
MODEL_FIX_GLYPHS = frozenset({"I0H6"})
_FLAT_HEALTH = re.compile(r"^\+\s*(\d+)\s+Health\s*$", re.I | re.M)
NO_EFFECT = frozenset()
SPECS = {"shadow": 0, "discipline": 1, "holy": 2}
TALENT_NAMES = {"I0KF": "Dark Torment", "I0HL": "Psychic Link", "I0PU": "Insanity", "I0PS": "Catharsis",
                "I0HP": "Cosmic Horrors", "I0SA": "Clairvoyance", "I0SB": "Answered Prayers", "I0SC": "Touch of the Naaru",
                "I0KG": "Smite", "I0MJ": "Empyreal Blaze", "I0KH": "Blinding Light", "I0PT": "Dark Evangelism"}
NF = 15
NU = 49
NP = 11
MULTI = 4
EXP_MISS = 7
# ESC points that never reach shadow._timeline_key (the replayed fight of an ESC trial may come from other values)
KEY_FREE = ("damage", "mastery", "pet_damage")
NSRC_HOST = 39  # #define NSRC
MAX_EXP_ROUNDS = 8


def _pad(values, fill, what, code):
    values = list(values)
    if len(values) > MULTI:
        raise ValueError(f"{code}: more than {MULTI} {what} entries in the tooltip")
    return values + [fill] * (MULTI - len(values))


def level_stats(level: int) -> list:
    """[INT, STR, AGI] of the hero's sheet without items at a level (O009)."""
    return [float(int(27 + (level - 1) * 2.7)), float(int(3 + (level - 1) * 1.5)), float(int(8 + (level - 1) * 0.8))]


def tables(space, items: dict, sources: dict) -> dict:
    """Per-piece arrays in the exact form the kernel folds. Pure function of the catalog."""
    from sunken_sim import shadow
    from sunken_sim.stacking import stack_fields

    pieces = space.pieces
    codes = [p.code for p in pieces]
    if len(set(codes)) != len(codes):
        raise ValueError("duplicate rawcodes in the chunk space")
    if space.slots != 6:
        raise ValueError("kernel expects six slots")
    if shadow.LEVEL != 15 or shadow.FIGHT != 30.0 or shadow.MEDIAN_MONSTER_HP != 5300.0:
        raise ValueError("kernel constants assume shadow.LEVEL 15, a 30 s fight and 5300 monster HP")
    if shadow.DUMMY_ARMOR != 15.0 or shadow.ARMOR_FACTOR != 0.04 or shadow.CHAOS_UNARMORED != 1.25:
        raise ValueError("kernel constants assume 15 armour, factor 0.04 and chaos 1.25")
    clash = set(codes) & (set(TALENT_BITS) | set(GLYPH_BITS))
    if clash:
        raise ValueError(f"item rawcodes collide with talent/glyph codes: {sorted(clash)}")
    n = len(pieces)
    fold = np.zeros((n, 2, NF), dtype=np.float64)
    uniq = np.zeros((n, NU), dtype=np.float64)
    pmask = np.zeros(n, dtype=np.uint64)
    pkind = np.zeros(n, dtype=np.int32)
    pamp = np.zeros(n, dtype=np.int32)
    psrc = np.zeros(n, dtype=np.int32)
    kinds = {"one": 0, "stack": 1, "leg": 2, "orb": 3}
    cv = shadow._copy_value
    tn = shadow._tip_number
    for i, piece in enumerate(pieces):
        item = items[piece.code]
        code = item.rawcode
        if code != piece.code:
            raise ValueError(f"piece {piece.code} maps to item {code}")
        bonus = stack_fields(code)
        pkind[i] = kinds[piece.kind]
        pamp[i] = 1 if piece.amp else 0
        src = sources.get(code, "drop")
        psrc[i] = {"legendary": 0, "shop": 1, "drop": 2}[src]
        if code in SPECIAL_BITS:
            pmask[i] = np.uint64(1 << SPECIAL_BITS[code])
        for state, first in ((0, True), (1, False)):
            if first:
                prim = bonus["primary"] if (bonus.get("primary") and not item.intel and not item.all_stats) else 0.0
            else:
                prim = bonus.get("primary", 0)
            if code == "I06M":
                haste = 0.075 if first else 0.0
            else:
                haste = cv(code, "haste", item.haste, first) / 100
            fold[i, state] = [
                cv(code, "intel", item.intel, first),
                cv(code, "all_stats", item.all_stats, first),
                cv(code, "strength", item.strength, first),
                cv(code, "all_stats", item.all_stats, first),
                cv(code, "agility", item.agility, first),
                cv(code, "all_stats", item.all_stats, first),
                prim,
                cv(code, "potency", item.potency, first),
                cv(code, "mastery", item.mastery, first),
                cv(code, "damage", item.damage, first),
                item.mana if first else 0,
                cv(code, "crit", item.crit, first),
                cv(code, "crit_rating", item.crit_rating, first),
                haste,
                cv(code, "attack_speed", item.attack_speed, first) / 100,
            ]
        tip = item.tip
        cast = item.cast_stun_chance * item.cast_stun_duration if (item.cast_stun_chance and item.cast_stun_duration > 0) else 0.0
        keep = [1.0 - tn(raw) / 100.0 for raw in shadow._REFUND_PCT.findall(tip)]
        keep += [1.0 - (tn(c) / 100.0) * (tn(p) / 100.0) for c, p in shadow._REFUND_CHANCE.findall(tip)]
        if shadow._MAX_MANA_SEC.search(tip):
            per_second = [tn(raw) / 100.0 for raw in shadow._MAX_MANA_SEC.findall(tip)]
        elif code in shadow._MANA_MAX_FRACTION:
            per_second = [shadow._MANA_MAX_FRACTION[code]]
        else:
            per_second = []
        attack_flat = [tn(f) for f, _p in shadow._ATTACK_MANA.findall(tip)] + [tn(f) for f in shadow._ATTACK_MANA_FLAT.findall(tip)]
        attack_pct = [tn(p) / 100.0 for _f, p in shadow._ATTACK_MANA.findall(tip)]
        row = [
            item.stun_chance * item.stun_duration,
            cast,
            1.0 if item.double_attack_potency else 0.0,
            0.0 if code in ("I07O", "I0NS") else item.armor_pen,
            item.crit_as,
            item.crit_as_duration if item.crit_as else 0.0,
            item.stab_chance,
            item.stab_ratio,
            item.auto_pct,
            item.execute_below,
            item.execute_pct if item.execute_pct > 0 else 0.0,
            1.0 if item.spell_crit else 0.0,
            1.0 if (item.spell_crit and "65%" in tip) else 0.0,
            shadow.item_luck(item),
            shadow._MANA_REGEN_RATE.get(code, 0.0),
        ]
        row += _pad([float(m.replace(",", ".")) for m in shadow._MP5.findall(tip)], 0.0, "mp5", code)
        row += _pad(keep, 1.0, "refund", code)
        row += _pad([tn(raw) for raw in shadow._REFUND_FLAT.findall(tip)], 0.0, "flat refund", code)
        row += _pad([tn(raw) / 100.0 for raw in shadow._REFUND_MASTERY.findall(tip)], 0.0, "mastery refund", code)
        row += _pad(per_second, 0.0, "mana per second", code)
        row += _pad(attack_flat, 0.0, "attack mana", code)
        row += _pad(attack_pct, 0.0, "attack mana pct", code)
        row += [1.0 if ("doubled for Critical Strikes" in tip and shadow._ATTACK_MANA.search(tip)) else 0.0]
        row += _pad([tn(raw) / 100.0 for raw in shadow._DAMAGE_MANA.findall(tip)], 0.0, "damage mana", code)
        row += [sum(float(match) for match in _FLAT_HEALTH.findall(tip))]
        if len(row) != NU:
            raise AssertionError(len(row))
        uniq[i] = row
    index = {code: i for i, code in enumerate(codes)}

    def entries(table):
        out = []
        for c, a in table.items():
            if c in index:
                out.append((0, index[c], a))
            elif c in GLYPH_BITS:
                out.append((1, GLYPH_BITS[c], a))
            elif c in TALENT_BITS:
                out.append((2, TALENT_BITS[c], a))
        return out

    mag = entries(shadow.MAGICAL_ADDS)
    phy = entries(shadow.PHYSICAL_ADDS)
    for c in list(space.talents) + list(space.glyphs):
        if c not in TALENT_BITS and c not in GLYPH_BITS and c not in NO_EFFECT:
            raise ValueError(f"talent/glyph {c} is not modelled by the Priest kernel")
    return {
        "dp0": np.asarray(space.dp_without, dtype=np.int64),
        "dp1": np.asarray(space.dp_with, dtype=np.int64),
        "count_without": int(space.count_without),
        "total": int(space.total),
        "npieces": n,
        "pkind": pkind,
        "pamp": pamp,
        "fold": np.ascontiguousarray(fold.reshape(-1)),
        "uniq": np.ascontiguousarray(uniq.reshape(-1)),
        "pmask": pmask,
        "psrc": psrc,
        "nmag": len(mag),
        "mag_kind": np.asarray([m[0] for m in mag] or [0], dtype=np.int32),
        "mag_id": np.asarray([m[1] for m in mag] or [-1], dtype=np.int32),
        "mag_amt": np.asarray([m[2] for m in mag] or [0.0], dtype=np.float64),
        "nphy": len(phy),
        "phy_kind": np.asarray([m[0] for m in phy] or [0], dtype=np.int32),
        "phy_id": np.asarray([m[1] for m in phy] or [-1], dtype=np.int32),
        "phy_amt": np.asarray([m[2] for m in phy] or [0.0], dtype=np.float64),
        "base": np.asarray(level_stats(hero_level()), dtype=np.float64),
        # negative armour (armour penetration above the dummy's 15): the Python value itself
        "negt": np.asarray([shadow.armor_taken(float(-k)) for k in range(1, 33)], dtype=np.float64),
        **INC.inc_tables(space, items),
    }


TABLE_KEYS = ("dp0", "dp1", "count_without", "total", "npieces", "pkind", "pamp", "fold", "uniq", "pmask", "psrc",
              "nmag", "mag_kind", "mag_id", "mag_amt", "nphy", "phy_kind", "phy_id", "phy_amt", "base", "negt",
              "pimask", "pinc")
SCALARS = {"count_without": np.int64, "total": np.int64, "npieces": np.int32, "nmag": np.int32, "nphy": np.int32}


def talent_mask(codes) -> int:
    mask = 0
    for c in codes:
        if c in NO_EFFECT:
            continue
        mask |= 1 << TALENT_BITS[c]
    return mask


def glyph_mask(codes) -> int:
    mask = 0
    for c in codes:
        if c in NO_EFFECT:
            continue
        mask |= 1 << GLYPH_BITS[c]
    return mask


# ---------------------------------------------------------------- device engine
class PriestCL:
    """Compiled kernels plus device-resident catalog tables for one Priest spec and chunk space."""

    hero = "priest"
    KERNEL = KERNEL
    cpu = None  # farm.hybrid.cpu.Helper
    wide, wide_engine = False, None  # class_cl.wide_of

    def __init__(self, space, items: dict, sources: dict, targets: int, device=None, spec: str = "shadow") -> None:
        from farm.hybrid.mage_cl import _import_cl, pick_device

        if spec not in SPECS:
            raise ValueError(f"priest spec {spec!r} is not modelled by the kernel")
        cl = _import_cl()
        self.cl = cl
        self.made = (space, items, sources, targets, device, spec)
        self.spec = spec
        self.space = space
        self.items = items = level_items(items)
        self.device = device or pick_device(cl)
        self.ctx = cl.Context([self.device])
        self.queue = cl.CommandQueue(self.ctx)
        self.targets = int(targets)
        if not 1 <= self.targets <= MOST_TARGETS:
            raise ValueError(f"kernel supports 1..{MOST_TARGETS} targets")
        opts = ["-cl-std=CL1.2", f"-DSPEC={SPECS[spec]}"] + level_opts("priest") + scenario_opts() + target_opts(self.targets)
        # Same arithmetic either way; real calls only shorten compile times.
        if os.environ.get("FARM_CL_NOINLINE", "").strip() == "1":
            opts.append("-DNOINLINE=1")
        self.p_bare = cl.Program(self.ctx, self.KERNEL).build(options=opts + ["-DTALENTS=0"])
        self.p_full = cl.Program(self.ctx, self.KERNEL).build(options=opts + ["-DTALENTS=1"])
        self.k_bare = cl.Kernel(self.p_bare, "priest_bare")
        self.k_bare_rows = cl.Kernel(self.p_bare, "priest_rows")
        self.k_rows = cl.Kernel(self.p_full, "priest_rows")
        self.t = self.tables(space, items, sources)
        mf = cl.mem_flags
        self.host_tabs = [SCALARS[k](self.t[k]) if k in SCALARS else np.ascontiguousarray(self.t[k]) for k in TABLE_KEYS]
        self.tab_args = [cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=v) if isinstance(v, np.ndarray) else v
                         for v in self.host_tabs]
        self.bare_source, self.bare_options = self.KERNEL, opts + ["-DTALENTS=0"]  # for the processor's share (farm.hybrid.cpu)
        self.exp_keys = np.zeros(0, dtype=np.uint64)
        self.exp_vals = np.zeros(0, dtype=np.float64)
        self._exp_upload()
        self._cap = 0
        self.name = f"{self.device.name.strip()} ({self.device.platform.name.strip()})"
        self.counts = {"bare_rows": 0, "rows": 0, "oracle_rows": 0, "refined": 0, "exp_values": 0, "exp_reruns": 0}

    def tables(self, space, items, sources):
        return tables(space, items, sources)

    # -- math.exp table -------------------------------------------------
    def _exp_upload(self) -> None:
        cl = self.cl
        mf = cl.mem_flags
        keys = self.exp_keys if len(self.exp_keys) else np.zeros(1, dtype=np.uint64)
        vals = self.exp_vals if len(self.exp_vals) else np.zeros(1, dtype=np.float64)
        self._exp_host = [np.ascontiguousarray(keys), np.ascontiguousarray(vals)]
        self.ek, self.ev = (cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a) for a in self._exp_host)

    def _host(self) -> list:
        return [*self.host_tabs, *self._exp_host, np.int32(len(self.exp_keys))]

    def _exp_args(self):
        return [self.ek, self.ev, np.int32(len(self.exp_keys))]

    def exp_add(self, keys) -> int:
        """Add math.exp of the float64 arguments with these bit patterns (the host Python's libm)."""
        keys = np.unique(np.asarray(keys, dtype=np.uint64))
        if len(self.exp_keys):
            keys = keys[~np.isin(keys, self.exp_keys)]
        if not len(keys):
            return 0
        args = keys.view(np.float64)
        vals = np.array([math.exp(float(x)) for x in args], dtype=np.float64)
        at = np.searchsorted(self.exp_keys, keys)
        self.exp_keys = np.insert(self.exp_keys, at, keys)
        self.exp_vals = np.insert(self.exp_vals, at, vals)
        if len(self.exp_keys) >= (1 << 31) - 1:
            raise RuntimeError("exp table too large")
        self._exp_upload()
        self.counts["exp_values"] = len(self.exp_keys)
        return len(keys)

    # -- launches -------------------------------------------------------
    def _ensure(self, n: int) -> None:
        if n <= self._cap:
            return
        cl = self.cl
        mf = cl.mem_flags
        self._cap = max(n, 1 << 16)
        self.out_dps = cl.Buffer(self.ctx, mf.WRITE_ONLY, 8 * self._cap)
        self.out_group = cl.Buffer(self.ctx, mf.WRITE_ONLY, self._cap)
        self.out_status = cl.Buffer(self.ctx, mf.WRITE_ONLY, self._cap)
        self.out_miss = cl.Buffer(self.ctx, mf.WRITE_ONLY, 8 * self._cap)

    def _read(self, n):
        dps = np.empty(n, dtype=np.float64)
        group = np.empty(n, dtype=np.uint8)
        status = np.empty(n, dtype=np.uint8)
        miss = np.empty(n, dtype=np.uint64)
        cl = self.cl
        cl.enqueue_copy(self.queue, dps, self.out_dps)
        cl.enqueue_copy(self.queue, group, self.out_group)
        cl.enqueue_copy(self.queue, status, self.out_status)
        cl.enqueue_copy(self.queue, miss, self.out_miss)
        self.queue.finish()
        return dps, group, status, miss

    def _launch_rows(self, kernel, mode, chunks, tmasks, gmasks, points, tlpoints):
        cl = self.cl
        n = len(chunks)
        self._ensure(n)
        mf = cl.mem_flags

        def buf(a):
            return cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))

        # The buffers must outlive the launch: a kernel argument does not keep its buffer alive.
        args = [buf(np.asarray(chunks, dtype=np.int64)), buf(np.asarray(tmasks, dtype=np.uint32)),
                buf(np.asarray(gmasks, dtype=np.uint32)), buf(np.asarray(points, dtype=np.int32).reshape(n, NP)),
                buf(np.asarray(tlpoints, dtype=np.int32).reshape(n, NP))]
        kernel.set_args(np.int32(n), np.int32(self.targets), np.int32(mode), *args,
                        *self.tab_args, *self._exp_args(), self.out_dps, self.out_group, self.out_status, self.out_miss)
        cl.enqueue_nd_range_kernel(self.queue, kernel, *C.launch_size(self.cl, self.device, kernel, n))
        out = self._read(n)
        del args
        return out

    def _share(self, name: str, mode: int, rows: list, card):
        """A launch of explicit fights; card(*rows) is the graphics card's."""
        rows, n = [np.ascontiguousarray(a) for a in rows], len(rows[0])
        out = C.shared(self, name, n, [np.int32(n), np.int32(self.targets), np.int32(mode), *rows, *self._host()], (*C.KINDS, np.uint64),
                       lambda m: card(*[a[:m] for a in rows]))
        return out

    def _settle(self, dps, group, status, miss, rerun) -> None:
        """Fill the exp table for rows that missed and run them again until none miss."""
        for _ in range(MAX_EXP_ROUNDS):
            idx = np.nonzero(status == EXP_MISS)[0]
            if not len(idx):
                return
            self.exp_add(miss[idx])
            d, g, s, m = rerun(idx)
            dps[idx] = d
            group[idx] = g
            status[idx] = s
            miss[idx] = m
            self.counts["exp_reruns"] += len(idx)

    def _bare_card(self, start: int, n: int):
        cl = self.cl
        self._ensure(n)
        self.k_bare.set_args(np.int64(start), np.int32(n), np.int32(self.targets), *self.tab_args, *self._exp_args(),
                             self.out_dps, self.out_group, self.out_status, self.out_miss)
        cl.enqueue_nd_range_kernel(self.queue, self.k_bare, *C.launch_size(self.cl, self.device, self.k_bare, n))
        return self._read(n)

    @C.with_room
    def bare(self, start: int, n: int):
        """(dps float64[n], group uint8[n], status uint8[n]) for item-only chunks [start, start+n)."""
        dps, group, status, miss = C.shared(self, "priest_bare", n, [np.int64(start), np.int32(n), np.int32(self.targets), *self._host()],
                                            (*C.KINDS, np.uint64), lambda m: self._bare_card(start, m))
        self.counts["bare_rows"] += n
        zeros = np.zeros((1, NP), dtype=np.int32)

        def rerun(idx):
            k = len(idx)
            pts = np.repeat(zeros, k, axis=0)
            return self._launch_rows(self.k_bare_rows, 0, start + idx.astype(np.int64), np.zeros(k, np.uint32),
                                     np.zeros(k, np.uint32), pts, pts)

        self._settle(dps, group, status, miss, rerun)
        return dps, group, status

    @C.with_room
    def rows(self, chunks, tmasks, gmasks, points, tlpoints=None, mode: int = 0):
        """Explicit fights: chunk, talent mask, glyph mask, ESC points (ESC_ATTRS order), timeline points."""
        n = len(chunks)
        if n == 0:
            return np.empty(0), np.empty(0, np.uint8), np.empty(0, np.uint8)
        chunks = np.asarray(chunks, dtype=np.int64)
        tmasks = np.asarray(tmasks, dtype=np.uint32)
        gmasks = np.asarray(gmasks, dtype=np.uint32)
        points = np.asarray(points, dtype=np.int32).reshape(n, NP)
        tlpoints = points if tlpoints is None else np.asarray(tlpoints, dtype=np.int32).reshape(n, NP)
        dps, group, status, miss = self._share(
            "priest_rows", mode, [chunks, tmasks, gmasks, points, tlpoints], lambda *part: self._launch_rows(self.k_rows, mode, *part))
        self.counts["rows"] += n

        def rerun(idx):
            return self._share("priest_rows", mode, [chunks[idx], tmasks[idx], gmasks[idx], points[idx], tlpoints[idx]],
                               lambda *part: self._launch_rows(self.k_rows, mode, *part))

        self._settle(dps, group, status, miss, rerun)
        return dps, group, status

    # -- Python reference for declined rows -----------------------------
    # -- explicit pieces and the report (kernels priest_pick / priest_report) --
    SOURCE_NAMES = ("Автоатака", "Удар тьмы", "Mind Spike", "Void Rift", "Naaru", "Shadow Word: Pain",
                    "Shadow Word: Pain (удар при обновлении)", "Thunder", "Radiance", "Empyreal Blaze", "Smite",
                    "Всплеск огня", "Sulfuras", "Sulfuras (удар)", "Hellfire", "Blood Violence",
                    "Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard",
                    "Bloodlord's Regalia", "Ice Cleaver", "Dark Ranger's Longbow", "Saberclaws", "Sigil of Al'ar",
                    "Black Raven", "Signet of the Swarm", "Signet of the Swarm (DISEASE)", "Crown of the Scourgelord",
                    "Sinister Deathblade", "Dinokeeper's Warmace", "Shugi's Swimsuit") + INC.EX_SOURCES
    ACTION_NAMES = ("Shadow Word: Pain", "Mind Spike", "Void Rift", "Divine Image", "Radiance", "Renew")
    STAT_KEYS = ("int", "str", "agi", "ad", "potency", "mastery", "crit", "rating", "haste", "attack_speed", "luck",
                 "healing_power", "pet_damage", "mana_max", "mana_regen", "swing", "swp_period", "cd_temp", "flat_cdr",
                 "armor_pen", "spell_mult", "spell_crit", "attack_potency", "auto_pct", "cast_stun_lock")
    MAXA = 160

    def picks_of(self, codes) -> list[int]:
        """Piece indices of the codes, padded with -1 (empty slots) to six."""
        index = {p.code: i for i, p in enumerate(self.space.pieces)}
        out = [index[c] for c in codes]
        if len(out) > 6:
            raise ValueError("more than six items")
        return out + [-1] * (6 - len(out))

    def talent_mask(self, codes) -> int:
        return talent_mask(codes)

    def glyph_mask(self, codes) -> int:
        return glyph_mask(codes)

    def _launch_pick(self, mode, picks, tmasks, gmasks, points):
        cl = self.cl
        n = len(picks)
        self._ensure(n)
        mf = cl.mem_flags

        def buf(a):
            return cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))

        if not hasattr(self, "k_pick"):
            self.k_pick = cl.Kernel(self.p_full, "priest_pick")
        args = [buf(np.asarray(picks, dtype=np.int32).reshape(n, 6)), buf(np.asarray(tmasks, dtype=np.uint32)),
                buf(np.asarray(gmasks, dtype=np.uint32)), buf(np.asarray(points, dtype=np.int32).reshape(n, NP))]
        self.k_pick.set_args(np.int32(n), np.int32(self.targets), np.int32(mode), *args, *self.tab_args,
                             *self._exp_args(), self.out_dps, self.out_group, self.out_status, self.out_miss)
        cl.enqueue_nd_range_kernel(self.queue, self.k_pick, *C.launch_size(self.cl, self.device, self.k_pick, n))
        out = self._read(n)
        del args
        return out

    @C.with_room
    def pick(self, picks, tmasks, gmasks, points, mode: int = 0):
        """Explicit pieces (piece indices, -1 = empty): (dps, group, status); mode 0 = simulate().dps."""
        n = len(picks)
        if n == 0:
            return np.empty(0), np.empty(0, np.uint8), np.empty(0, np.uint8)
        picks = np.asarray(picks, dtype=np.int32).reshape(n, 6)
        tmasks = np.asarray(tmasks, dtype=np.uint32)
        gmasks = np.asarray(gmasks, dtype=np.uint32)
        points = np.asarray(points, dtype=np.int32).reshape(n, NP)
        dps, group, status, miss = self._share("priest_pick", mode, [picks, tmasks, gmasks, points], lambda *part: self._launch_pick(mode, *part))

        def rerun(idx):
            return self._share("priest_pick", mode, [picks[idx], tmasks[idx], gmasks[idx], points[idx]],
                               lambda *part: self._launch_pick(mode, *part))

        self._settle(dps, group, status, miss, rerun)
        return dps, group, status

    @C.report_with_room
    def report(self, codes, talents=(), glyphs=(), points: dict | None = None) -> dict:
        """One fight (the best Diamond Ring binding): dps, sources in Ledger order (after armour), casts, mana left,
        the sheet, the bound spell and the Elemental Orb mode - what shadow.simulate's Report carried."""
        from sunken_sim.esc import ESC_ATTRS
        from sunken_sim.shadow import ORB_MODE

        cl = self.cl
        mf = cl.mem_flags
        if not hasattr(self, "k_report"):
            opts = ["-cl-std=CL1.2", f"-DSPEC={SPECS[self.spec]}", "-DTALENTS=1", "-DREPORT=1"] + level_opts("priest") + scenario_opts() + target_opts(self.targets)
            self._p_report = cl.Program(self.ctx, self.KERNEL).build(options=opts)
            self.k_report = cl.Kernel(self._p_report, "priest_report")
        pts = [int((points or {}).get(a, 0)) for a in ESC_ATTRS]
        for _ in range(MAX_EXP_ROUNDS + 1):
            ins = [np.asarray([self.picks_of(codes)], dtype=np.int32), np.asarray([talent_mask(talents)], dtype=np.uint32),
                   np.asarray([glyph_mask(glyphs)], dtype=np.uint32), np.asarray([pts], dtype=np.int32)]
            bufs = [cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a)) for a in ins]
            outs = {"dps": np.zeros(1, np.float64), "group": np.zeros(1, np.uint8), "status": np.zeros(1, np.uint8),
                    "miss": np.zeros(1, np.uint64), "src": np.zeros(NSRC_HOST, np.float64), "ord": np.zeros(NSRC_HOST, np.int32),
                    "nord": np.zeros(1, np.int32), "mana": np.zeros(1, np.float64), "act_t": np.zeros(self.MAXA, np.float64),
                    "act_id": np.zeros(self.MAXA, np.int32), "nact": np.zeros(1, np.int32),
                    "stats": np.zeros(len(self.STAT_KEYS), np.float64), "bound": np.zeros(1, np.int32)}
            obufs = {k: cl.Buffer(self.ctx, mf.WRITE_ONLY, v.nbytes) for k, v in outs.items()}
            self.k_report.set_args(np.int32(1), np.int32(self.targets), *bufs, *self.tab_args, *self._exp_args(),
                                   *[obufs[k] for k in outs])
            cl.enqueue_nd_range_kernel(self.queue, self.k_report, *C.launch_size(self.cl, self.device, self.k_report, 1))
            for k, v in outs.items():
                cl.enqueue_copy(self.queue, v, obufs[k])
            self.queue.finish()
            if int(outs["status"][0]) == EXP_MISS:
                self.exp_add(outs["miss"])
                continue
            break
        if int(outs["status"][0]):
            raise C.Declined(f"priest report: kernel status {int(outs['status'][0])}")
        nact = int(outs["nact"][0])
        if nact > self.MAXA:
            raise RuntimeError("priest report: more casts than the kernel keeps")
        names = self.SOURCE_NAMES
        sources = {names[int(outs["ord"][i])]: float(outs["src"][i]) for i in range(int(outs["nord"][0]))}
        bound = int(outs["bound"][0])
        stats = dict(zip(self.STAT_KEYS, (float(x) for x in outs["stats"])))
        mode = next((name for code, name in ORB_MODE.items() if code in set(codes)), None)
        total = 0
        for v in sources.values():
            total = total + v
        return {"dps": float(outs["dps"][0]), "total": float(total), "sources": sources,
                "actions": [(float(outs["act_t"][i]), self.ACTION_NAMES[int(outs["act_id"][i])]) for i in range(nact)],
                "mana_left": float(outs["mana"][0]), "stats": stats,
                "bound_spell": self.ACTION_NAMES[bound] if bound >= 0 else None, "orb_mode": mode}

    def oracle_bare(self, chunk: int) -> float:
        raise RuntimeError("priest: the Python fight model was removed (2026-12-08)")

    def oracle_fight(self, chunk: int, talents, glyphs, points: dict, tl_points: dict | None = None, mode: int = 0) -> float:
        raise RuntimeError("priest: the Python fight model was removed (2026-12-08)")

    def scores(self, chunk: int, builds: list, mode: int = 0) -> list[float]:
        """Exact values for (talents, glyphs, points dict[, timeline points dict]) of one chunk."""
        share = together.ask()  # among other searches the fights join a common launch (farm.hybrid.together)
        return share((chunk, builds, mode)) if share else self.score_rows([chunk] * len(builds), builds, mode)

    def score_rows(self, chunks: list, builds: list, mode: int = 0) -> list[float]:
        from sunken_sim.esc import ESC_ATTRS

        tm = [talent_mask(b[0]) for b in builds]
        gm = [glyph_mask(b[1]) for b in builds]
        pts = [[int(b[2].get(a, 0)) for a in ESC_ATTRS] for b in builds]
        tlp = [[int((b[3] if len(b) > 3 and b[3] is not None else b[2]).get(a, 0)) for a in ESC_ATTRS] for b in builds]
        dps, _group, status = self.rows(chunks, tm, gm, pts, tlp, mode)
        out = [float(v) for v in dps]
        for j in np.nonzero((status != 0) | ~np.isfinite(dps))[0]:
            b = builds[int(j)]
            out[int(j)] = self.oracle_fight(chunks[int(j)], b[0], b[1], b[2], b[3] if len(b) > 3 else None, mode)
            self.counts["oracle_rows"] += 1
        return out

    def refine(self, chunk: int, equipped: tuple, talent_codes, glyph_codes, picks_without, picks_with, glyph_picks):
        """farm.score.finish_sextuple for this Priest spec, every fight on the device.

        The ESC trials replay simulate()'s timeline cache within the sextuple: a
        trial whose key was seen before runs on the first such trial's points.
        """
        from sunken_sim.esc import ESC_ATTRS, ESC_CAP, empty_points, esc_open, esc_total, points_payload
        from sunken_sim.shadow import TALENT_SLOT_ITEMS

        picks = picks_with if any(item.rawcode in TALENT_SLOT_ITEMS for item in equipped) else picks_without
        combos = list(itertools.combinations(talent_codes, picks))
        values = self.scores(chunk, [(c, (), {}) for c in combos])
        best_dps = -1.0
        best_talents: tuple = ()
        for combo, dps in zip(combos, values):
            if dps > best_dps:
                best_dps = dps
                best_talents = combo
        gcombos = list(itertools.combinations(glyph_codes, glyph_picks))
        values = self.scores(chunk, [(best_talents, g, {}) for g in gcombos])
        best_glyphs: tuple = ()
        for combo, dps in zip(gcombos, values):
            if dps > best_dps:
                best_dps = dps
                best_glyphs = combo
        seen: dict = {}

        def timeline(points: dict) -> dict:
            # the removed shadow._timeline_key within one sextuple: the same items, talents and glyphs, so two ESC
            # trials share a key exactly when their points outside KEY_FREE are equal (mana, haste, attack speed,
            # crit, potency and luck reach the key through the sheet or directly; damage, mastery, health, healing
            # and pet damage never do)
            key = tuple(int(points.get(a, 0)) for a in ESC_ATTRS if a not in KEY_FREE)
            return seen.setdefault(key, dict(points))

        # sunken_sim.esc.greedy_points, one device launch per step
        counts = empty_points()
        pointed = self.scores(chunk, [(best_talents, best_glyphs, counts, timeline(counts))], mode=1)[0]
        for _ in range(esc_total()):
            names = [a for a in esc_open() if counts[a] < ESC_CAP]
            trials = []
            for name in names:
                trial = dict(counts)
                trial[name] += 1
                trials.append((best_talents, best_glyphs, trial, timeline(trial)))
            values = self.scores(chunk, trials, mode=1)
            pick = None
            pick_dps = -1.0
            for name, dps in zip(names, values):
                if dps > pick_dps:
                    pick_dps = dps
                    pick = name
            if pick is None:
                break
            counts[pick] += 1
            pointed = pick_dps
        self.counts["refined"] += 1
        fights = len(combos) + len(gcombos) + esc_total() * len(esc_open())
        return pointed, best_talents, best_glyphs, points_payload(counts), fights


# ---------------------------------------------------------------- checks (no Python model since 2026-12-08)
def self_check(engine: PriestCL, space, items: dict, sources: dict, targets: int, rows: int, full: int, seed: int):
    """(bare check, fight check): the frozen fights of farm/hybrid/fixtures/priest.json (Python == GPU before the
    removal, the current kernel for fights changed on purpose) and the chunk paths against the explicit pieces."""
    from farm.hybrid.class_cl import fixture_check

    return fixture_check(engine, rows, full, seed)


def find_chunk(space, codes) -> int:
    """Chunk index of a six-item multiset (the space ranks item multiplicity vectors in order)."""
    from sunken_sim.shadow import TALENT_SLOT_ITEMS

    order = [p.code for p in space.pieces]

    def vec(cs):
        return tuple(sum(1 for c in cs if c == o) for o in order)

    target = vec(codes)
    lo, hi = (space.count_without, space.total) if set(codes) & TALENT_SLOT_ITEMS else (0, space.count_without)
    while lo < hi:
        mid = (lo + hi) // 2
        if vec(space.decode(mid)[0]) < target:
            lo = mid + 1
        else:
            hi = mid
    if sorted(space.decode(lo)[0]) != sorted(codes):
        raise KeyError(f"{codes} is not a chunk of this space")
    return lo
