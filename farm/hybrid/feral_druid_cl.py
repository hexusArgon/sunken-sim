"""Exact float64 OpenCL kernel for Feral Druid fights (Primal, Guardian, Savage).

The Feral Druid (O00R, agility, ``sunken_sim.feral_druid``) only; the caster Druid is farm.hybrid.druid_cl.

One work-item scores one fight: unrank the six items, fold the sheet like ``feral_druid.sheet``
(``shadow.character`` with the feral bases, agility primary, white 32, no baked buffs, then the feral
damage / mana / swing / health / armour), run the event loop of ``feral_druid._simulate_feral`` for every
Diamond Ring binding (best of them) and score every event as ``feral_druid.score_events`` the moment it is
emitted, with sources in insertion order. Battle Frenzy / Silent Messenger: farm.hybrid.attack_procs_cl.

The fight does not depend on Potency (``score_events`` applies it per event), so a replayed timeline
cache scores exactly like a fresh fight: tlpoints are not needed.
Rows the kernel cannot score (negative armour, queue overflow, more than MAXT targets) return a non-zero
status and are re-scored by the Python oracle. Host side: farm.hybrid.class_cl.
"""

from __future__ import annotations

import re

import numpy as np

from farm.hybrid import attack_procs_cl as AP
from farm.hybrid import class_cl as C
from farm.hybrid import incoming_cl as INC

NPAL = 3

KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

#ifndef TALENTS
#define TALENTS 1
#endif
/* spec: 0 primal, 1 guardian, 2 savage */
#ifndef SPEC
#define SPEC 0
#endif
#define SP_PRIMAL (SPEC == 0)
#define SP_BEAR (SPEC == 1)
#define SP_CAT (SPEC == 2)
/* REPORT 1: the report kernel also keeps the final fight state (sources in Ledger order, casts, mana) */
#ifndef REPORT
#define REPORT 0
#endif
#define MAXA 160
#define CLS_INT_HERO 0  /* Agility hero: the model heal comes from an ally */
#define CLS_AGI_HERO 1
#ifndef LEVEL
#define LEVEL 15.0  /* the build option of farm.hybrid.class_cl.level_opts */
#endif
@INC_HEAD@
#define CLS_DCS_ROW ad
#define CLS_ITEM_DMG(r) ((r)->b_dcs - 32.0 - 0.75 * (r)->intel)
/* INC_OFF 1 (tests only): no incoming hits and no hero health, as before 2026-11-27 */
#ifndef INC_OFF
#define INC_OFF 0
#endif

#define FIGHT 30.0
#define CAST_POINT 0.15
#define CAST_BACKSWING 0.30
#define CAST_TIME (CAST_POINT + CAST_BACKSWING)
#define MAXE 6
#define NF 15
#define NU 48
#define NP 11
#define NPAL 3
#ifndef MAXT
#define MAXT 10  /* class_cl.target_opts: 8 unless the fight has more targets */
#endif
#define MAXQ 32
#define NSRC 32
#define CLS_SUMMONS 1  /* Primal Instinct: the hero is in Summons_Group (Dinokeeper, Swimsuit) */
#define BS 8

#define S_RING (1UL<<0)
#define S_SULF (1UL<<1)
#define S_ORB  (1UL<<2)
#define S_GALA (1UL<<3)
#define S_SULG (1UL<<4)
#define S_TLUM (1UL<<5)
#define S_GLAS (1UL<<6)
#define S_FLSK (1UL<<7)
#define S_I03C (1UL<<8)
#define S_I00L (1UL<<9)
#define S_I00Y (1UL<<10)
#define S_HARN (1UL<<11)
#define S_ATIE (1UL<<12)
#define S_CORE (1UL<<13)
#define S_ASHA (1UL<<14)
#define S_SHPAD (1UL<<15)
#define S_PACK (1UL<<16)
#define S_SILM (1UL<<17)
#define S_INSA (1UL<<18)
#define S_CATH (1UL<<19)
#define S_VOID (1UL<<20)   /* Voidseeker Hood I07Y: Magical Type damage ignores 2 armour */
#define S_ICLV (1UL<<21)   /* Iron Cleaver I055: Physical Type damage ignores 3 armour */
/* summon items (Primal Instinct) */
#define S_PREDA (1UL<<22)  /* Predaplant Thorn I05W: summon crit damage +20% */
#define S_REXX (1UL<<23)   /* Rexxar's Hunting Guise I04A: Rexxar's Fury B049, +50% DamageIncrease on attacks */
#define S_MOTW (1UL<<24)   /* Mark of the Wild I06B: summons +18% DamageIncrease, +40 max mana */
#define S_TIGER (1UL<<25)  /* Tiger's Visage schl: the hero gets 50% of the item Pet Damage as DamageIncrease */
#define S_PACKT (1UL<<26)  /* Packleader's Talisman I0GQ: summons +25% attack speed */
#define S_HUNTS (1UL<<27)  /* Huntmaster's Sigil I0NL: summons +15% attack speed */
#define S_SKYF (1UL<<28)   /* Skyfeather Gloves I0T2: summon damage restores hero mana */

#define T_PFURY (1u<<0)
#define T_RAZOR (1u<<1)
#define T_SROAR (1u<<2)
#define T_MAIM (1u<<3)
#define T_FFRENZY (1u<<4)
#define T_WILD (1u<<5)
#define T_GRIZZLY (1u<<6)
#define T_MOMENTUM (1u<<7)
#define T_REND (1u<<8)
#define T_URSOC (1u<<9)
#define T_OPEN (1u<<10)
#define T_SHRED (1u<<11)
#define T_FRESH (1u<<12)
#define T_LUNAR (1u<<13)
#define T_PINST (1u<<23)  /* Primal Instinct I0RS: in Cat / Bear Form the Feral Druid deals damage as a summon */
#define T_DREAM (1u<<20)  /* Dreamwalker I0KN: Survival Instincts heals x1.3 and, in B05L, recasts the Roar bloodlust */

#define G_UNSL (1u<<0)
#define G_GLASS (1u<<1)
#define G_FORT (1u<<2)
#define G_SUPR (1u<<3)
#define G_ANIM (1u<<4)
#define G_MIND (1u<<5)
#define G_FORTUNE (1u<<6)
#define G_THUN (1u<<16)  /* Glyph of Thunder I0H5: inc_cast_flush */
#define G_FREN (1u<<7)
#define G_REPL (1u<<8)
#define CLS_TIGER_OWN 1
#define G_BEAST (1u<<9)  /* Beastfury I0OH: summons +25% crit chance */
#define G_BV (1u<<10)  /* Glyph of Blood Violence I0H6 */

#define TM(r, x) (TALENTS && ((r)->tmask & (x)))
#define GM(r, x) (TALENTS && ((r)->gmask & (x)))

/* buttons: feral_druid.buttons order */
#define B_SWIPE 0
#define B_BITE 1
#define B_ROAR 2

/* clock kinds */
#define K_CAST 0
#define K_RAKE 1

/* event kinds (feral_druid.KIND_*) */
#define KD_PHYS 0
#define KD_MAG 1
#define KD_EXEC 2

/* sources */
#define N_AUTO 0
#define N_SWIPE 1
#define N_BITE 2
#define N_RAKE 3
#define N_FRENZY 4
#define N_FIRE 5
#define N_SPLASH N_FIRE
#define N_SULF 6
#define N_SULF_ECHO 7
#define N_ECHO N_SULF_ECHO
/* incoming-hit sources (farm/hybrid/incoming_cl.py) */
#define N_REFL 8
#define N_SUNS 9
#define N_SOD 10
#define N_EVADE 11
#define N_BLOOD 12
#define N_ICE 13
#define N_LBOW 14  /* Dark Ranger's Longbow arrows */
#define N_SABER 15  /* Saberclaws I06K dummy */
#define N_BV 16  /* Glyph of Blood Violence I0H6 */
#define N_SIGIL 17  /* Sigil of Al'ar I09E */
#define N_RAVEN 18  /* Black Raven I0HR */
#define N_DINO 19  /* Dinokeeper's Warmace I0P2 */
#define N_SWIM 20  /* Shugi's Swimsuit I0FF */
#define N_SWARM 21  /* Signet of the Swarm I07W periodic */
#define N_SWARMD 22  /* Signet of the Swarm DISEASE proc */
#define N_SCOURGE 23  /* Crown of the Scourgelord I041 */
#define N_DBLADE 24  /* Sinister Deathblade ram1 */

/* armour kinds (ArmorDamage_Increase): item penetration only on attacks (the auto attack and the Razor Claws
 * shares dealt as ATTACK_TYPE_HERO attacks); Swipe / Savage Bite / Rake are ATTACK_TYPE_NORMAL (Spells) */
#define P_PLAIN 0   /* untyped, ENHANCED */
#define P_MAG 1     /* Magical Type spells (Lunar Inspiration, Sulfuras): Voidseeker Hood */
#define P_ATK 2     /* attacks: item penetration + Iron Cleaver */
#define P_PHYS 3    /* Physical Type spells: Iron Cleaver */

typedef struct {
  double intel, str, agi, potency, mastery, ad, mana_max, crit, rating, haste, aspd;
  double spell_mult, flat_cdr, cd_temp, cast_lock;
  double auto_pct, armor_pen, luck, attack_potency;
  double attack_base, mana_regen, cast_refund, cast_refund_flat, cast_refund_mastery;
  double attack_mana, attack_mana_pct, attack_mana_crit, damage_mana_pct;
  double mag_sum, phy_sum, max_hp, armor;
  double ex_thr[MAXE], ex_pct[MAXE];
  int spell_crit, nexec, targets;
  uint tmask, gmask;
  ulong mask;
  double hp; int pool_on;
  int prim; double pet_items, pet_total, pool_base;  /* Primal Instinct in form; Pet Damage; class DamageIncrease */
@INC_ROW_FIELDS@
} Row;

typedef struct {
  double src[NSRC]; int ord[NSRC]; int nord; ulong seen;
} Sco;

typedef struct {
  double q_w[MAXQ]; uint q_s[MAXQ]; int q_k[MAXQ]; int q_p[MAXQ]; int qn; uint seq;
  double rake[MAXT];
  double ready[3];
  int si; double ready_si;  /* Survival Instincts: 0 never, 1 on cooldown, 2 to extend the Roar buff (Dreamwalker) */
  double mana, mana_time, fer, fer_time;
  double berserk_until, roar_until, maim_until, bite_window, swipe_window, next_hit_bonus;
  double fer_max, fer_rate, rake_period, crit_bonus, rating_bonus;
  double tk[4][6];  /* armour factor by kind, [0] armour 15, [1] Maim on the main target (armour 11); + 2 / + 4: Apocalypse -2 / -4 */
  int rake_clock, armed, status, targets, bound;
  int ferocity_on, lunar, ursoc, momentum, rend, maim, wild, razor, frenzy, shifted, glass;
  AP ap;
  double lm;
  double ch_e[MAXT][BS + 1], ch_m[MAXT][BS + 1]; int ch_n[MAXT]; double ch_t[MAXT], ch_lo[MAXT];  /* Chill */
  Sco* q;
  double rake_acc[MAXT];  /* Rake chances of attack shares, gathered until one whole */
@INC_ST_FIELDS@
#if REPORT
  double act_t[MAXA]; int act_id[MAXA]; int nact;
#endif
} St;

/* actions: feral_druid.BOUND_NAME of the cast button (host ACTION_NAMES, ids = B_*) */
void act(St* s, double now, int id) {
#if REPORT
  if (s->nact < MAXA) { s->act_t[s->nact] = now; s->act_id[s->nact] = id; }
  s->nact++;
#else
  (void)s; (void)now; (void)id;
#endif
}

double target_hp(double t) {
  double v = 1.0 - t / FIGHT;
  return (0.0 >= v) ? 0.0 : v;
}

double crit_factor(double chance, double mult) {
  double c = (100.0 <= chance) ? 100.0 : chance;
  c = (0.0 >= c) ? 0.0 : c;
  c = c / 100.0;
  return 1.0 + c * (mult - 1.0);
}

double armor_taken(double armor, int* status) {
  if (armor > 0.0) return 1.0 - (armor * 0.04) / (1.0 + 0.04 * armor);
  if (armor < 0.0) return 2.0 - pow(1.0 - 0.04, -armor);  /* shadow.armor_taken */
  return 1.0;
}

/* CalculateArmorPenetration: p1 item penetration, p2 Voidseeker / Iron Cleaver: x m(A-p1) x m(A-p2) / m(A) */
double pen_taken(double armor, double p1, double p2) {
  int st = 0;
  if (p2 <= 0.0) return armor_taken(armor - p1, &st);
  double m = (p1 > 0.0) ? armor_taken(armor - p1, &st) : armor_taken(armor, &st);
  return m / armor_taken(armor, &st) * armor_taken(armor - p2, &st);
}

/* ---- expiry_buff._Buff (Chill) ---- */
double bmass(const double* e, const double* m, int n, double tot, double lo, double now) {
  if (now <= lo) return tot;
  double total = 0.0;
  for (int k = 0; k < n; k++)
    if (now <= e[k]) total += m[k];
  return total;
}

void bcache(const double* e, const double* m, int n, double* tot, double* lo) {
  double t = 0.0, l = INFINITY;
  for (int k = 0; k < n; k++) { t += m[k]; if (e[k] < l) l = e[k]; }
  *tot = t; *lo = l;
}

void bsure(double* e, double* m, int* n, double* tot, double* lo, double now, double dur) {
  e[0] = now + dur; m[0] = 1.0; *n = 1;
  *tot = 0.0 + 1.0; *lo = e[0];
}

void bmaybe(double* e, double* m, int* n, double* tot, double* lo, double now, double dur, double p_on, double p_off) {
  double active = bmass(e, m, *n, *tot, *lo, now);
  int c = 0;
  for (int k = 0; k < *n; k++) {
    if (now <= e[k]) { e[c] = e[k]; m[c] = m[k] * (1.0 - p_on); c++; }
  }
  double added = p_on * active + p_off * (1.0 - active);
  double until = now + dur;
  if (c > 0 && e[c - 1] == until) m[c - 1] = m[c - 1] + added;
  else { e[c] = until; m[c] = added; c++; }
  while (c > BS) {
    int k = 0;
    for (int j = 1; j < c - 1; j++) if (m[j] < m[k]) k = j;
    m[k + 1] = m[k + 1] + m[k];
    for (int j = k; j < c - 1; j++) { e[j] = e[j + 1]; m[j] = m[j + 1]; }
    c--;
  }
  *n = c;
  bcache(e, m, c, tot, lo);
}

#define CH_ARGS(s, t) (s)->ch_e[t], (s)->ch_m[t], &(s)->ch_n[t], &(s)->ch_t[t], &(s)->ch_lo[t]
#define CH_MASS(s, t, now) bmass((s)->ch_e[t], (s)->ch_m[t], (s)->ch_n[t], (s)->ch_t[t], (s)->ch_lo[t], now)

double exec_factor(const Row* r, double t) {
  if (!INC_OFF) return 1.0;  /* Aruzal I052 is an Attack_Increase entry: atk_inc */
  double hp = target_hp(t);
  double f = 1.0;
  for (int i = 0; i < r->nexec; i++)
    if (hp <= r->ex_thr[i]) f *= 1.0 + r->ex_pct[i];
  return f;
}

void add_src(Sco* q, int id, double amount) {
  ulong bit = 1UL << id;
  if (q->seen & bit) q->src[id] = q->src[id] + amount;
  else { q->seen |= bit; q->ord[q->nord++] = id; q->src[id] = 0.0 + amount; }
}

void frecover(St* s, const Row* r, double now);
void recover(const Row* r, St* s, double now) { frecover(s, r, now); }
double chance01(double v) { return (v < 1.0) ? v : 1.0; }

#define CLS_ON_CODE 1
@INC_C1@
/* defined after the class hooks (INC_C2) */
void attack_heal(const Row* r, St* s, double now, double dealt);
void taken_event(const Row* r, St* s, double now, double m, double axe);
void inc_ice(const Row* r, St* s, int t, double now, double w, int freeze);

/* shadow._magical_multiplier(codes, when, mastery) */
double magical(const Row* r, const St* s, double t) {
  if (r->prim) return s->glass ? 1.15 : 1.0;  /* no Magical Type bonus for summons */
  double ta = r->mag_sum;
  if (r->mask & S_SULG) ta += 0.13 + 0.25 * target_hp(t);
  double bonus = 1.0 + ta + 0.0;
  double slope = 0.0;
  if (r->mask & S_TLUM) { bonus += 0.05; slope = 0.005; }
  if (r->mask & S_INSA) { bonus *= 1.15; slope *= 1.15; }
  if (r->mask & S_CATH) bonus += 0.30 * target_hp(t);
  if (s->glass) { bonus *= 1.15; slope *= 1.15; }
  return bonus + slope * MAST(r, s);
}

/* feral_druid.score_events for one event */
double emit(const Row* r, const St* s, Sco* q, int name, double when, double weight, int kind, double pc, double pool) {
  double w = weight + r->potency * pc;
  double amount;
  if (kind == KD_MAG) amount = w * magical(r, s, when) * exec_factor(r, when);
  else amount = w * exec_factor(r, when);
  if (r->pool_on) amount *= pool;
  if (amount != 0.0) add_src(q, name, amount);
  return amount;
}

/* ---- clock: (when, order, kind, payload), pop the smallest (when, order) ---- */
void push(St* s, double when, int kind, int payload) {
  if (when >= FIGHT) return;
  s->seq += 1u;
  if (s->qn >= MAXQ) { s->status = 2; return; }
  int i = s->qn++;
  s->q_w[i] = when; s->q_s[i] = s->seq; s->q_k[i] = kind; s->q_p[i] = payload;
}

int peek_idx(const St* s) {
  int b = -1;
  for (int i = 0; i < s->qn; i++)
    if (b < 0 || s->q_w[i] < s->q_w[b] || (s->q_w[i] == s->q_w[b] && s->q_s[i] < s->q_s[b])) b = i;
  return b;
}

double peek(const St* s) {
  int b = peek_idx(s);
  return (b >= 0) ? s->q_w[b] : FIGHT;
}

/* ---- fight helpers (feral_druid._simulate_feral closures) ---- */
double luck_mult(const Row* r) { return 1.0 + r->luck; }
double proc(const Row* r, double percent) {
  double v = percent / 100.0 * luck_mult(r);
  return (1.0 <= v) ? 1.0 : v;
}

/* Ferocity cap and rate (Seal of the Black Empire Mastery raises both) */
double fer_cap(const Row* r, const St* s) {
  if (!(r->imask & I_SEAL)) return s->fer_max;
  return 100.0 + MAST(r, s) + (TM(r, T_PFURY) ? 25.0 : 0.0);
}

/* Rake's period with the timed Haste of the items */
double rake_gap(const St* s) {
  const Row* r = s->xr;
  return r->x_dyn ? 1.0 / (1.0 + r->haste + (TM(r, T_OPEN) ? 0.25 : 0.0)) : s->rake_period;
}
double fer_rate(const Row* r, const St* s) {
  if (!(r->imask & I_SEAL) && !r->x_dyn) return s->fer_rate;
  return 12.0 * (1.0 + r->haste) * (1.0 + 0.01 * MAST(r, s));
}

void frecover(St* s, const Row* r, double now) {
  if (now > s->mana_time && s->mana < r->mana_max) {
    double v = s->mana + r->mana_regen * (now - s->mana_time);
    s->mana = (r->mana_max <= v) ? r->mana_max : v;
  }
  s->mana_time = (s->mana_time >= now) ? s->mana_time : now;
  if (s->ferocity_on && now > s->fer_time) {
    double cap = fer_cap(r, s);
    double v = s->fer + fer_rate(r, s) * (now - s->fer_time);
    s->fer = (cap <= v) ? cap : v;
    s->fer_time = now;
  }
}

int pay(St* s, const Row* r, double cost, double now) {
  frecover(s, r, now);
  if (s->mana < cost) return 0;
  s->mana -= cost;
  double back = cost * r->cast_refund + r->cast_refund_flat + r->cast_refund_mastery * MAST(r, s);
  double v = s->mana + back;
  s->mana = (r->mana_max <= v) ? r->mana_max : v;
  return 1;
}

double dcs(const Row* r, const St* s, double now) {
  if (now < s->berserk_until && (SP_CAT || s->momentum)) {
    double bonus = 0.20 + ((s->momentum && s->shifted) ? 0.15 : 0.0);
    return r->ad * (1.0 + bonus);
  }
  return r->ad;
}

double crit_of(const Row* r, const St* s) {
  /* Primal Instinct: the summon crit block (PreDamage_Increase): 0 + Beastfury 25 (I06B's 7% needs no mana) */
  if (r->prim) return GM(r, G_BEAST) ? 25.0 : 0.0;
  double v = r->crit + s->crit_bonus;
  return (100.0 <= v) ? 100.0 : v;
}

/* the summon crit damage: x 2.0, Predaplant Thorn + 0.20 */
double srating(const Row* r) { return 2.0 + ((r->mask & S_PREDA) ? 0.20 : 0.0); }

/* Primal Instinct: x (1 + Pet Damage) x 0.90 on every damage of the Feral Druid in form (PreDamage_Increase) */
double pmul(const Row* r, const St* s) { return r->prim ? (1.0 + r->pet_total + inc_pet_bonus(r, s)) * 0.90 : 1.0; }

/* class DamageIncrease entries: Primal Instinct: Mark of the Wild + 0.18, Rexxar's Fury + 0.50 on attacks; else Tiger's
 * Visage + 50% of the item Pet Damage. afrac = attack share of the hit */
double pool_extra(const Row* r, double afrac) {
  double d = r->pool_base;
  if (r->prim && (r->mask & S_REXX)) d += 0.50 * afrac;
  return d;
}

double physical(const Row* r, const St* s, double now) {
  if (r->prim) return s->glass ? 1.15 : 1.0;  /* no Physical Type bonus for summons; Glass Cannon is general */
  double extra = TM(r, T_PFURY) ? 0.10 : 0.0;
  if ((r->mask & S_PACK) && now < s->roar_until) extra += 0.15;
  double ta = r->phy_sum;
  if (r->mask & S_SULG) ta += 0.13 + 0.25 * target_hp(now);
  double bonus = 1.0 + ta + extra;
  if (s->glass) bonus *= 1.15;
  return bonus;
}

/* armour factor of kind k for a hit with main_share on the main target (Maim: real armour 11) */
/* the armour factor of kind k on dummy t (Maim on the main target; Apocalypse's faerie fires mix -2 / -4 in);
 * maim = 0: the main target without Maim (the Sulfuras echo) */
double tkt_a(const St* s, int k, int t, double now, int maim) {
  int w = (maim && t == 0 && now < s->maim_until) ? 1 : 0;
  if (!s->ap_on) return s->tk[k][w];
  double ma = inc_apoc_mass(s, t, 0, now), mb = inc_apoc_mass(s, t, 1, now);
  double w4 = ma * mb, w2 = ma + mb - 2.0 * ma * mb;
  return (1.0 - w2 - w4) * s->tk[k][w] + w2 * s->tk[k][w + 2] + w4 * s->tk[k][w + 4];
}
double tkt(const St* s, int k, int t, double now, int maim) { return inc_arm(s->xr, t, tkt_a(s, k, t, now, maim)); }

/* main_share on dummy 0, the rest spread evenly over the dummies in `others` */
double tkmix(const St* s, int k, double share, double now, uint others) {
  if (!s->ap_on && !s->xr->x_arm_on) return share * s->tk[k][(now < s->maim_until) ? 1 : 0] + (1.0 - share) * s->tk[k][0];
  double v = share * tkt(s, k, 0, now, 1), o = 0.0;
  int n = 0;
  for (int t = 1; t < s->targets; t++) if (others & (1u << t)) { o += tkt(s, k, t, now, 1); n++; }
  return v + (1.0 - share) * ((n > 0) ? o / (double)n : s->tk[k][0]);
}

/* Ancient Voodoo Doll: the debuffs on dummy t the kernel tracks (Rake, Maim on the main target, Chill) */
double cls_buffs(const Row* r, St* s, int t, double now) {
  double n = (now <= s->rake[t] + 1e-9) ? 1.0 : 0.0;
  if (t == 0 && now < s->maim_until) n += 1.0;
  if ((r->imask & (I_FORB | I_ICLE)) || INC2(r, I2_COLD)) n += CH_MASS(s, t, now);
  return n;
}

/* DamageIncrease_Amount of the incoming layer on dummy t (Giantsbane reads the real armour: Maim -4) */
double pool_t(const Row* r, St* s, int t, double now) {
  return pool_of(r, s, t, now, (t == 0 && now < s->maim_until) ? 11.0 : 15.0);
}

/* main_share on dummy 0, the rest spread evenly over the dummies in `others` */
double pool_mix(const Row* r, St* s, double now, double share, uint others) {
  if (!r->pool_on) return 1.0;
  double p = (share > 0.0) ? share * pool_t(r, s, 0, now) : 0.0;
  if (share < 1.0) {
    double sum = 0.0; int n = 0;
    for (int t = 1; t < s->targets; t++) if (others & (1u << t)) { sum += pool_t(r, s, t, now); n++; }
    if (n > 0) p += (1.0 - share) * (sum / (double)n);
    else p += (1.0 - share) * pool_t(r, s, 0, now);
  }
  return p;
}

/* attack damage instances (IsDamageAttack: the auto attack, the Razor Claws shares): lifesteal (AfterDamage_Global),
 * Red Court / Goredrinker, Fresh Wound I0AE 2% max HP (PreDamage_Heroes, own Healing Type); count = expected instances */
void attack_damage_heal(const Row* r, St* s, double now, double dealt, double count) {
  if (!s->hp_on || count <= 0.0) return;
  s->tnow = now;
  double ls = r->lifesteal;
  if (r->imask & I_BREAV) ls += 0.13;
  else if (r->imask & I_SERA) ls += 0.10;
  double heal = ls * (dealt / count);
  if (r->imask & I_REDC) heal += 10.0 + LEVEL;
  if (r->imask & I_GORE) {
    double part = (0.01 / 2.0) * 5300.0, cap = 0.03 * s->hp_max;
    heal += (part > cap) ? cap : part;
  }
  if (heal >= 1.0 && hero_ratio(s, now) < 1.0) {
    if (r->imask & I_REDC) heal_mod(r, s, heal, count, 1, 1, 1);
    else if (!((r->imask & I_CRIM) && hero_ratio(s, now) > 0.38)) heal_plain(s, heal * count);
  }
  if (TM(r, T_FRESH)) heal_mod(r, s, 0.02 * s->hp_max, count, 1, 1, 1);
}

/* Cat Form +5% + 0.5% Mastery, Shred +10% attack damage (Seal of the Black Empire Mastery counts) */
double attack_inc(const Row* r, const St* s, double now) {
  double a = atk_inc(r, s, now);
  if (SP_CAT) a += 0.05 + 0.005 * MAST(r, s);
  if (TM(r, T_SHRED)) a += 0.10;
  return a;
}

/* Skyfeather Gloves (OnDamage_Items_Glyphs, summon damage): the hero restores 1% of it x (1 + 1% per 25 max mana) */
void sky_mana(const Row* r, St* s, double dealt) {
  if (dealt <= 0.0) return;
  double v = s->mana + 0.01 * dealt * (1.0 + 0.01 * (r->mana_max / 25.0));
  s->mana = (r->mana_max <= v) ? r->mana_max : v;
}

/* the whole DamageIncrease factor on dummy t for a non-attack hit (item damage, splashes) */
double pool_t2(const Row* r, St* s, int t, double now) {
  return (pool_t(r, s, t, now) + pool_extra(r, 0.0)) * pmul(r, s);
}

/* magical: -1 = None (Lunar Inspiration decides), 0 = False, 1 = True */
void deal(St* s, const Row* r, Sco* q, int name, double raw, double now, double count, int attack, double main_share,
          double attack_share, int magical_flag, double potency_scale, int auto_hit, uint others) {
  if (count <= 0.0 || now >= FIGHT) return;
  int is_magic = (magical_flag < 0) ? s->lunar : magical_flag;
  double mult = is_magic ? 1.0 : physical(r, s, now);
  /* the attack share has no damage type: divide out what the hit gets as Magical / Physical Type, keep Glass Cannon */
  double plain = 1.0;
  if (!INC_OFF && !r->prim) plain = (s->glass ? 1.15 : 1.0) / (is_magic ? magical(r, s, now) : mult);
  double co = crit_of(r, s);
  double attack_mult = plain * (1.0 + attack_inc(r, s, now)) * crit_factor(co, 2.0 + r->rating + s->rating_bonus);
  double spell_mult = r->spell_crit ? crit_factor(co, r->spell_mult + r->rating + s->rating_bonus) : 1.0;
  if (r->prim) {  /* summon crit: attacks, and Magical Type with I0TM / I04F (spell_crit) */
    attack_mult = (1.0 + attack_inc(r, s, now)) * crit_factor(co, srating(r));
    spell_mult = (r->spell_crit && is_magic) ? crit_factor(co, srating(r)) : 1.0;
  }
  double share = (1.0 <= main_share) ? 1.0 : main_share;
  share = (0.0 >= share) ? 0.0 : share;
  /* the attack part (ATTACK_TYPE_HERO) gets the item penetration, the spell part only Voidseeker / Iron Cleaver */
  double ta = tkmix(s, P_ATK, share, now, others);
  double tx = tkmix(s, is_magic ? P_MAG : P_PHYS, share, now, others);
  double afrac = attack ? 1.0 : 0.0;
  double fpot = 1.0;  /* Potency of the attack share: Predaplant Thorn x 2 */
  double aw = attack ? 1.0 : 0.0;  /* the attack share of the multiplier (Blade of the Fallen Seraph) */
  if (attack) { mult *= attack_mult; mult *= ta; }
  else if (ta == tx) {
    mult *= attack_share * attack_mult + (1.0 - attack_share) * spell_mult;
    mult *= ta;
    afrac = attack_share;
  } else {
    double pa = attack_share * attack_mult * ta, px = (1.0 - attack_share) * spell_mult * tx;
    mult *= pa + px;
    afrac = (pa + px > 0.0) ? pa / (pa + px) : 0.0;
  }
  if (!INC_OFF && !attack && attack_share > 0.0) {
    double pa = attack_share * attack_mult * ta, px = (1.0 - attack_share) * spell_mult * tx;
    aw = (pa + px > 0.0) ? pa / (pa + px) : 0.0;
    fpot = 1.0 + aw * (r->attack_potency - 1.0);
  }
  mult *= INC_MALLET(r, 0);  /* Progenitor Mallet: Magical / Physical Type and attacks x 0.5 */
  double weight = raw * mult * count;
  if (!INC_OFF && !auto_hit && aw > 0.0 && (r->imask & I_SERA)) weight += 0.01 * s->hp_max * aw * mult * count;
  if (!INC_OFF && !auto_hit && aw > 0.0) {
    double per = aw * mult / (attack ? 1.0 : attack_share);  /* the multiplier of one attack of this hit */
    double na = attack ? count : count * attack_share;
    if (TM(r, T_FRESH)) weight += 0.02 * r->max_hp * per * na;  /* Fresh Meat I0AE: every attack */
    if (s->next_hit_bonus > 0.0) {  /* Strength of the Wild: the next attack takes the bonus */
      double p1 = (na < 1.0) ? na : 1.0;
      weight += s->next_hit_bonus * p1 * per;
      s->next_hit_bonus *= 1.0 - p1;
    }
  }
  double pc = potency_scale * mult * count * fpot;
  double dealt = 0.0;
  if (weight != 0.0 || pc != 0.0) {
    if (auto_hit && INC_AUTO(r) != 1.0) { weight = weight * r->auto_pct; pc = pc * r->auto_pct; }
    double pool = r->pool_on ? pool_mix(r, s, now, share, others) : 1.0;
    if (r->pool_on && (r->prim || r->pool_base != 0.0)) {
      double fa = afrac;
      if (!attack && attack_share > 0.0) {
        double wa = attack_share * attack_mult, wx = (1.0 - attack_share) * spell_mult;
        fa = (wa + wx > 0.0) ? wa / (wa + wx) : 0.0;
      }
      pool = (pool + pool_extra(r, fa)) * pmul(r, s);
    }
    dealt = emit(r, s, q, name, now, weight, is_magic ? KD_MAG : KD_PHYS, pc, pool);
    if (r->prim && (r->mask & S_SKYF)) sky_mana(r, s, dealt);
  } else if (auto_hit && INC_AUTO(r) != 1.0) {
    s->status = 6;  /* Python would rescale the previous event */
  }
  if (r->damage_mana_pct != 0.0) {
    double v = s->mana + r->damage_mana_pct * r->mana_max * count;
    s->mana = (r->mana_max <= v) ? r->mana_max : v;
  }
  if (s->hp_on) {
    inc_dealt(r, s, now, dealt / count, count);
  }
  /* Dark Ranger's Longbow: the Razor Claws shares are code attacks (the melee auto attack is not) */
  if (!attack && attack_share > 0.0 && (r->imask & I_LBOW)) {
    double ac = count * attack_share, cc = co / 100.0;
    cc = (cc > 0.0) ? cc : 0.0;
    int n_others = 0;
    for (int t = 1; t < s->targets; t++) if (others & (1u << t)) n_others++;
    for (int t = 0; t < s->targets; t++) {
      double f = (t == 0) ? share : ((others & (1u << t)) && n_others > 0 ? (1.0 - share) / (double)n_others : 0.0);
      if (f > 0.0) inc_longbow(r, s, now, t, ac * f, ac * f * cc, dcs(r, s, now), s->targets);
    }
  }  /* Saberclaws, Apocalypse's cripple: the auto attack and the Razor Claws shares (IsDamageAttack) */
  if ((attack || attack_share > 0.0) && (!INC_OFF || (r->imask & (I_SABER | I_APOC | I_DINO | I_SWIM)))) {
    double ac = attack ? count : count * attack_share;
    double cm = r->prim ? srating(r) : 2.0 + r->rating + s->rating_bonus;
    int n_others = 0;
    for (int t = 1; t < s->targets; t++) if (others & (1u << t)) n_others++;
    for (int t = 0; t < s->targets && ac > 0.0; t++) {
      double f = (t == 0) ? share : ((others & (1u << t)) && n_others > 0 ? (1.0 - share) / (double)n_others : 0.0);
      int oc = s->code_at;
      if (!auto_hit) s->code_at = 1;
      if (f > 0.0) inc_on_attack(r, s, t, now, ac * f, co, cm, r->agi, dcs(r, s, now));
      s->code_at = oc;
      /* Primal Instinct puts the hero into Summons_Group: Dinokeeper (the hero is the biggest summon), Swimsuit */
      /* the code attacks (Razor Claws shares, the Dinokeeper strike): their item effects and lifesteal */
      if (f > 0.0 && !auto_hit) inc_code(r, s, t, now, ac * f, co, cm, dealt * afrac * f, 0);
      if (f > 0.0 && r->prim) { inc_dino(r, s, t, now, ac * f); inc_swim(r, s, t, now, ac * f); }
    }
  }
  /* Apocalypse: the hero's Magical / Physical Type damage faerie-fires each target it hits (not with Primal Instinct);
   * the per-damage procs (Blood Violence, Sigil of Al'ar, Black Raven) */
  if ((s->ap_on && !r->prim) || s->bv_on) {
    int n_others = 0;
    for (int t = 1; t < s->targets; t++) if (others & (1u << t)) n_others++;
    for (int t = 0; t < s->targets; t++) {
      double f = (t == 0) ? share : ((others & (1u << t)) && n_others > 0 ? (1.0 - share) / (double)n_others : 0.0);
      if (f <= 0.0) continue;
      if (!r->prim) inc_apoc(r, s, t, now, is_magic ? 1 : 0, count * f * (INC_OFF ? 1.0 : attack ? 0.0 : 1.0 - attack_share));
      inc_bv(s, t, now, count * f);
    }
  }
}

void apply_rake(St* s, double now, int first, int n) {
  for (int i = first; i < first + n; i++) s->rake[i] = now + 4.0;
  if (!s->rake_clock) {
    s->rake_clock = 1;
    push(s, now + rake_gap(s), K_RAKE, 0);
  }
}

double swipe_raw(const Row* r, const St* s, double now) {
  double power = dcs(r, s, now);
  double raw = 30.0 + 1.15 * power;
  if (SP_PRIMAL) {
    raw += 0.55 * r->agi + 0.20 * power;
    if (s->ursoc) raw *= 1.0 + 0.005 * r->str;
  } else if (SP_BEAR) {
    raw += 0.03 * r->max_hp;
  } else {
    raw += 0.40 * r->agi;
  }
  if (r->mask & S_ASHA) raw *= 1.25;
  return raw;
}

void swipe_hit(St* s, const Row* r, Sco* q, double now, double raw, int name, double weight) {
  double low = (target_hp(now) * 100.0 <= crit_of(r, s)) ? 1.15 : 1.0;
  double share = s->razor ? 0.10 * luck_mult(r) : 0.0;
  share = (1.0 <= share) ? 1.0 : share;
  deal(s, r, q, name, raw * low, now, (double)s->targets * weight, 0, 1.0 / (double)s->targets, share, -1, 1.0, 0,
       ((1u << s->targets) - 1u) & ~1u);
}

double cooldown(const Row* r, const St* s, double base, int key, double flat) {
  double temp = r->cd_temp * ((s->bound == key) ? 0.70 : 1.0);
  double v = (base * temp - (r->flat_cdr + inc_flat(r, base)) - flat) / (1.0 + r->haste);
  return (0.5 >= v) ? 0.5 : v;
}

double cast_cost(int b) { return (b == B_SWIPE) ? 15.0 : (b == B_BITE) ? 10.0 : 20.0; }

double cast_cd(const Row* r, const St* s, int b) {
  double flat = s->wild ? 1.0 : 0.0;
  if (b == B_SWIPE) return cooldown(r, s, 6.0, b, flat);
  if (b == B_BITE) return cooldown(r, s, 10.0 - (s->maim ? 2.0 : 0.0), b, flat);
  return cooldown(r, s, 12.0, b, flat);
}

void on_cast(St* s, const Row* r, int b, double now) {
  frecover(s, r, now);
  if (b == B_BITE && s->ferocity_on && s->fer >= 40.0) {
    double left = s->ready[B_BITE] - now;
    double spent = s->fer;
    if (80.0 < spent) spent = 80.0;
    if (left * 10.0 < spent) spent = left * 10.0;
    s->fer -= spent;
    double v = s->ready[B_BITE] - spent / 10.0;
    double lo = now + 0.5;
    s->ready[B_BITE] = (lo >= v) ? lo : v;
  }
  double bonus = 0.0;
  if (s->wild) bonus += 25.0 + 0.75 * r->agi;
  if (b == B_ROAR && SP_CAT) bonus += 50.0 + 1.5 * r->agi;
  s->next_hit_bonus = bonus;
}

void resolve(St* s, const Row* r, Sco* q, int b, double now) {
  frecover(s, r, now);
  if (b == B_SWIPE) {
    double raw = swipe_raw(r, s, now);
    if (s->rend && now < s->swipe_window) { raw *= 1.25; s->swipe_window = -1.0; }
    if (s->ferocity_on && s->fer >= 40.0) {
      double spent = (80.0 < s->fer) ? 80.0 : s->fer;
      s->fer -= spent;
      raw *= 1.0 + 0.01 * spent;
    }
    swipe_hit(s, r, q, now, raw, N_SWIPE, 1.0);
    if (X5(r, X5_I0UZ)) for (int t = 0; t < s->targets; t++) inc_stunned(r, s, t, now, 1.0, 1.25);  /* Cenarion Guardian's Stave */
    apply_rake(s, now, 0, s->targets);
    if (s->rend) s->bite_window = now + 2.0;
  } else if (b == B_BITE) {
    double raw = 100.0 + 1.5 * dcs(r, s, now);
    if (SP_PRIMAL) {
      raw *= 1.25;
      if (s->ursoc) raw *= 1.0 + 0.005 * r->str;
    }
    if (s->rend && now < s->bite_window) { raw *= 1.35; s->bite_window = -1.0; }
    if (s->maim) s->maim_until = now + 5.0;
    deal(s, r, q, N_BITE, raw, now, 1.0, 0, 1.0, 0.0, -1, 1.0, 0, 0u);
    if (s->shifted || s->momentum) s->berserk_until = now + 5.0;
    apply_rake(s, now, 0, 1);
    if (s->rend) s->swipe_window = now + 2.0;
  } else {
    s->roar_until = now + 7.0;
    if (s->ferocity_on) {
      double v = s->fer + 0.25 * fer_cap(r, s);
      s->fer = (fer_cap(r, s) <= v) ? fer_cap(r, s) : v;
    }
  }
}

double attack_interval(const Row* r, St* s, double now) {
  double speed = r->aspd;
  if (TM(r, T_SROAR) && now < s->roar_until) speed += 0.28;
  speed += ap_bonus(&s->ap, now);
  /* Warlord's Battlemask +28% attack speed 6 s; Bloodhowl base cooldown x (1 - 0.30 x missing health) */
  if (r->imask & I_BMASK) speed += 0.28 * bm_active(s, now);
  /* Primal Instinct: the summon attack-speed items (Attack_Speed_Tooltip) */
  if (r->prim) speed += ((r->mask & S_PACKT) ? 0.25 : 0.0) + ((r->mask & S_HUNTS) ? 0.15 : 0.0);
  speed = ap_speed(speed);
  double base = r->attack_base;
  if (r->imask & I_BHOWL) base *= 1.0 - (1.0 - hero_ratio(s, now)) * 0.30;
  return base / (1.0 + speed);
}

void on_attack(St* s, const Row* r, Sco* q, double now) {
  frecover(s, r, now);
  s->tnow = now;
  double raw = dcs(r, s, now) + s->next_hit_bonus;
  s->next_hit_bonus = 0.0;
  if (TM(r, T_FRESH)) raw += 0.02 * r->max_hp;
  /* Blade of the Fallen Seraph: +1% max HP attack damage */
  if (r->imask & I_SERA) raw += 0.01 * s->hp_max;
  double before = q->src[N_AUTO] * ((q->seen & (1UL << N_AUTO)) ? 1.0 : 0.0);
  deal(s, r, q, N_AUTO, raw, now, 1.0, 1, 1.0, 0.0, 0, r->attack_potency, 1, 0u);
  if (s->hp_on) {
    attack_heal(r, s, now, q->src[N_AUTO] - before);
    if (TM(r, T_FRESH)) heal_mod(r, s, 0.02 * s->hp_max, 1.0, 1, 1, 1);
  }
  if (r->imask & I_SERA) {
    if (s->hp_on) hp_add(s, -0.01 * s->hp_max);
    taken_event(r, s, now, 1.0, 0.0);
    if (s->hp_on) dinc_update(r, s);
  }
  {
    double gain = r->attack_mana + r->attack_mana_pct * r->mana_max;
    if (r->attack_mana_crit != 0.0) gain *= 1.0 + ((100.0 <= r->crit) ? 100.0 : r->crit) / 100.0;
    double v = s->mana + gain;
    s->mana = (r->mana_max <= v) ? r->mana_max : v;
  }
  if (SP_CAT && now >= s->rake[0]) apply_rake(s, now, 0, 1);
  if (s->frenzy) {
    double crit_p = crit_of(r, s) / 100.0;
    double chance = (1.0 - crit_p) * proc(r, 5.0) + crit_p * proc(r, 7.5);
    if (chance > 0.0) swipe_hit(s, r, q, now, swipe_raw(r, s, now), N_FRENZY, chance);
  }
  /* Frost Orb chills the attacked dummy (4 s), Ice Cleaver's Ice Nova (18% x Luck) every dummy */
  if (r->imask & I_FORB) { bsure(CH_ARGS(s, 0), now, 4.0); inc_ice(r, s, 0, now, 1.0, 0); }
  if (r->imask & I_ICLE) {
    double c = chance01(0.18 * s->lm);
    for (int t = 0; t < s->targets; t++) {
      if (c > 0.0) bmaybe(CH_ARGS(s, t), now, 4.0, c, c);
      inc_ice(r, s, t, now, c, 0);
    }
  }
  int tg = s->targets;
  if (r->mask & S_ORB) {
    /* Fire Orb splash (DAMAGE_TYPE_NORMAL, Spells, no type): 20 + 0.35 AGI (the primary) + Potency per dummy, Glass
     * Cannon, the DamageIncrease pool, the real armour; no type bonus, no crit */
    double dealt = 0.0;
    for (int t = 0; t < tg; t++) {
      double amount = (20.0 + 0.35 * r->agi + r->potency) * (s->glass ? 1.15 : 1.0);
      amount *= tkt(s, P_PLAIN, t, now, 1) * exec_factor(r, now) * INC_MALLET(r, 1);
      if (r->pool_on) amount *= pool_t2(r, s, t, now);
      if (amount != 0.0) add_src(q, N_FIRE, amount);
      inc_bv(s, t, now, 1.0);
      if (r->prim && (r->mask & S_SKYF)) sky_mana(r, s, amount);
      dealt += amount;
    }
    if (r->damage_mana_pct != 0.0) {
      double v = s->mana + r->damage_mana_pct * r->mana_max * (double)tg;
      s->mana = (r->mana_max <= v) ? r->mana_max : v;
    }
    if (s->hp_on) inc_dealt(r, s, now, dealt / (double)tg, (double)tg);
  }
  if (r->mask & S_SULF) {
    if (s->armed) {
      s->armed = 0;
      /* Sulfuras splash: Magical Type DAMAGE_TYPE_NORMAL, AGI + Potency per dummy (PreDamage_Increase), Voidseeker,
       * the DamageIncrease pool, spell crit */
      double cf = r->spell_crit ? crit_factor(crit_of(r, s), r->prim ? srating(r) : r->spell_mult + r->rating) : 1.0;
      double dealt = 0.0;
      for (int t = 0; t < tg; t++) {
        double amount = (r->agi + r->potency) * magical(r, s, now) * cf;
        amount *= tkt(s, P_MAG, t, now, 1) * exec_factor(r, now) * INC_MALLET(r, 0);
        if (r->pool_on) amount *= pool_t2(r, s, t, now);
        if (amount != 0.0) add_src(q, N_SULF, amount);
        if (!r->prim) inc_apoc(r, s, t, now, 1, 1.0);  /* the hero's Magical Type splash */
        inc_bv(s, t, now, 1.0);
        if (r->prim && (r->mask & S_SKYF)) sky_mana(r, s, amount);
        dealt += amount;
      }
      if (r->damage_mana_pct != 0.0) {
        double v = s->mana + r->damage_mana_pct * r->mana_max * (double)tg;
        s->mana = (r->mana_max <= v) ? r->mana_max : v;
      }
      if (s->hp_on) inc_dealt(r, s, now, dealt / (double)tg, (double)tg);
    }
    /* the echo: DAMAGE_TYPE_ENHANCED, no Potency, no penetration, no DamageIncrease pool */
    double echo_w = dcs(r, s, now) * INC_ENH(tkt(s, P_PLAIN, 0, now, 0)) * (0.10 * (1.0 + r->luck));
    if (echo_w != 0.0) emit(r, s, q, N_SULF_ECHO, now, echo_w, KD_EXEC, 0.0, 1.0);
    inc_bv(s, 0, now, 0.10 * (1.0 + r->luck));
    inc_echo(r, s, now, crit_of(r, s), r->prim ? srating(r) : 2.0 + r->rating + s->rating_bonus, echo_w);
  }
  ap_attack(&s->ap, now, crit_of(r, s));
}

void cls_on_code(const Row* r, St* s, int t, double when, double own, double echo, double stab, double crit, double dealt) {
  (void)own; (void)crit; (void)dealt;
  /* Fresh Meat heal, Rake (Cat Form), Feral Frenzy (10% / 15% on a crit; half of it with ATTACK_TYPE_HERO: the Razor
   * Claws shares and the echo of a HERO attack) */
  double n = own + echo + stab;
  if (TM(r, T_FRESH) && s->hp_on) { s->tnow = when; heal_mod(r, s, 0.02 * s->hp_max, n, 1, 1, 1); }
  if (SP_CAT && when >= s->rake[t]) {
    s->rake_acc[t] += n;
    if (s->rake_acc[t] >= 1.0) { s->rake_acc[t] = 0.0; apply_rake(s, when, t, 1); }
  }
  if (s->frenzy) {
    double c = own * ((1.0 - crit) * proc(r, 5.0) + crit * proc(r, 7.5)) + echo * proc(r, 5.0)
               + stab * ((1.0 - crit) * proc(r, 10.0) + crit * proc(r, 15.0));
    if (c > 0.0) swipe_hit(s, r, s->q, when, swipe_raw(r, s, when), N_FRENZY, c);
  }
}

void on_rake(St* s, const Row* r, Sco* q, double now) {
  int live[MAXT];
  int nl = 0, has0 = 0;
  uint others = 0u;
  for (int i = 0; i < s->targets; i++)
    if (now <= s->rake[i] + 1e-9) { live[nl++] = i; if (i == 0) has0 = 1; else others |= 1u << i; }
  (void)live;
  if (nl == 0) { s->rake_clock = 0; return; }
  double raw = 10.0 + 0.10 * dcs(r, s, now);
  if (SP_PRIMAL) {
    double chance = proc(r, 30.0);
    raw *= 1.0 + 0.35 * chance;
    if (s->ferocity_on) {
      frecover(s, r, now);
      double v = s->fer + 2.0 * chance * (double)nl;
      s->fer = (fer_cap(r, s) <= v) ? fer_cap(r, s) : v;
    }
  }
  double share = 0.0;
  if (s->razor) { share = 0.15 * luck_mult(r); share = (1.0 <= share) ? 1.0 : share; }
  double main = has0 ? 1.0 / (double)nl : 0.0;
  deal(s, r, q, N_RAKE, raw, now, (double)nl, 0, main, share, -1, 1.0, 0, others);
  /* Bear Form (Guardian): every Rake tick heals 3 x level(A0MN) + 0.3% max HP (own Healing Type) per target */
  if (SP_BEAR && s->hp_on) { s->tnow = now; heal_mod(r, s, 3.0 * 1.0 + (0.03 / 10.0) * s->hp_max, (double)nl, 1, 1, 1); }
  push(s, now + rake_gap(s), K_RAKE, 0);
}

/* Dinokeeper's Warmace (Primal Instinct): the hero, the only summon, attacks dummy t for 1.6 x DCS (a code attack);
 * Shugi's Swimsuit: the hero (a summon) deals 75 more, untyped */
void cls_dino(const Row* r, St* s, int t, double when, double w) {
  deal(s, r, s->q, N_DINO, 1.6 * dcs(r, s, when), when, w, 1, (t == 0) ? 1.0 : 0.0, 0.0, 0, INC_OFF ? 1.0 : r->attack_potency,
       0, (t == 0) ? 0u : (1u << t));
}
void item_dmg(const Row* r, St* s, int name, double raw, int t, double when, int magical_type, double count);
void cls_swim(const Row* r, St* s, int t, double when, double w) {
  item_dmg(r, s, N_SWIM, 75.0 * w, t, when, 0, w);
}

/* item_dmg of the incoming layer: a damage instance of the hero per count on dummy t (Potency per instance;
 * magical: the Magical Type multiplier, Voidseeker, spell crit; else untyped: Glass Cannon only) */
void item_dmg(const Row* r, St* s, int name, double raw, int t, double when, int magical_type, double count) {
  const int na = s->noarm;  /* DAMAGE_TYPE_MAGIC: no armour */
  s->noarm = 0;
  if (count <= 0.0 || when >= FIGHT) return;
  double amount = raw / count + r->potency;
  if (magical_type) {  /* 2: Physical Type (Blood Violence with Amplifying Bracers I0P1) */
    amount *= (magical_type == 1) ? magical(r, s, when) : physical(r, s, when);
    if (r->spell_crit) amount *= crit_factor(crit_of(r, s), r->prim ? srating(r) : r->spell_mult + r->rating + s->rating_bonus);
  } else if (s->glass) amount *= 1.15;
  amount *= (na ? 1.0 : tkt(s, (magical_type == 1) ? P_MAG : (magical_type == 2) ? P_PHYS : P_PLAIN, t, when, 1)) * exec_factor(r, when) * count
            * INC_MALLET(r, magical_type == 0 && INC_HERO_PLAIN(name));
  if (INC_PROC_DMG(name)) inc_bv(s, t, when, count);  /* the hero's item damage */
  if (r->pool_on) amount *= pool_t2(r, s, t, when);
  if (amount != 0.0) add_src(s->q, name, amount);
  if (r->prim && (r->mask & S_SKYF)) sky_mana(r, s, amount);
  if (r->damage_mana_pct != 0.0) {
    double v = s->mana + r->damage_mana_pct * r->mana_max * count;
    s->mana = (r->mana_max <= v) ? r->mana_max : v;
  }
  if (s->hp_on) inc_dealt(r, s, when, amount / count, count);
}

/* Coldspine Rod I08P: Chill 4 s with probability p on dummy t (gg_trg_Chill, CC_Hero = the hero): Ice Cleaver and
 * the class's chill effects */
void cls_chill(const Row* r, St* s, int t, double when, double p) {
  inc_ice(r, s, t, when, p, 0);
  bmaybe(CH_ARGS(s, t), when, 4.0, p, p);
}

void cls_taken(const Row* r, St* s, double now, double m, double axe) { (void)r; (void)s; (void)now; (void)m; (void)axe; }
/* PreDamage_Reduce: Survival Instincts A0C4 learned (rank 1): hit chance x (1 - (0.02 x level + 0.01 x 10% STR)) */
double cls_hit(const Row* r, St* s, double now) {
  (void)s; (void)now;
  return 1.0 - (0.02 * 1.0 + 0.01 * (0.10 * (double)(int)r->str));
}
void cls_attacked(const Row* r, St* s, int j, double now, double m) { (void)r; (void)s; (void)j; (void)now; (void)m; }
/* PreDamage_Reduce, an avoided attack: Survival Instincts cooldown - 1 s (Dynamic_CDR, not below 0) */
void cls_evade(const Row* r, St* s, int j, double now, double evaded) {
  (void)r; (void)j;
  if (!s->si || evaded <= 0.0 || s->ready_si <= now) return;
  double v = s->ready_si - evaded;
  s->ready_si = (v > now) ? v : now;
}
/* hooks of the code attacks' item effects (inc_code_flush) */
double cls_dcs(const Row* r, const St* s, double when) { (void)s; (void)when; return dcs(r, s, when); }
double cls_enh(const Row* r, St* s, int t, double when) { return INC_ENH(tkt(s, P_PLAIN, t, when, 0)); }
#define CLS_ADD_SRC(s, id, v) add_src((s)->q, id, v)
#define CLS_SRC(s, id) (((s)->q->seen & (1UL << (id))) ? (s)->q->src[id] : 0.0)
#define CLS_SEEN(s) ((s)->q->seen)

double cls_primary(const Row* r) { return r->agi; }
void cls_lifesteal(const Row* r, St* s, double amount) { (void)r; (void)s; (void)amount; }
double cls_heal_flat(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
/* trigger Healing: the Guardian (A0MP level 2) receives + 5% + 0.8% per Mastery */
double cls_heal_mod(const Row* r, St* s) { return SP_BEAR ? 0.05 + (0.04 / 5.0) * MAST(r, s) : 0.0; }
void cls_own_heal(const Row* r, St* s, double total) { (void)r; (void)s; (void)total; }

@INC_C2@

/* Survival Instincts A0C4 (rank 1, instant, 15 mana, 9 s): heal 50 + 50 x level + 0.8 AGI + 8% max HP (own Healing
 * Type, Dreamwalker x1.3); OnSpellcast_Heroes sets the next-hit bonus to Strength of the Wild only (25 + 0.75 AGI or 0);
 * Dreamwalker in B05L (the Stampeding Roar bloodlust) recasts A036: the Roar buff lasts 7 s more; arms Sulfuras */
double si_bonus(const Row* r, const St* s) { return s->wild ? 25.0 + 0.75 * r->agi : 0.0; }

int si_want(const Row* r, const St* s, double t) {
  if (!s->si || s->ready_si > t + 1e-9) return 0;
  if (s->next_hit_bonus > si_bonus(r, s)) return 0;  /* do not overwrite a larger pending bonus (Stampeding Roar) */
  if (s->si == 2) return t < s->roar_until && s->roar_until - t <= 0.5;
  return 1;
}

/* the next moment Survival Instincts may be wanted (FIGHT if none) */
double si_wake(const St* s, double t) {
  if (!s->si) return FIGHT;
  if (s->si == 1) return (s->ready_si > t + 1e-9) ? s->ready_si : FIGHT;
  if (s->roar_until <= t) return FIGHT;
  double w = s->roar_until - 0.5;
  if (s->ready_si > w) w = s->ready_si;
  return (w > t + 1e-9 && w < s->roar_until) ? w : FIGHT;
}

void cast_si(const Row* r, St* s, double t) {
  if (!pay(s, r, 15.0, t)) { s->ready_si = t + 0.25; return; }
  act(s, t, 3);
  s->tnow = t;
  inc_cast(r, s, t, 3);
  cast_heal(r, s, t, 15.0);
  s->ready_si = t + cooldown(r, s, 9.0, 3, s->wild ? 1.0 : 0.0);
  s->next_hit_bonus = si_bonus(r, s);
  if (TM(r, T_DREAM) && t < s->roar_until) s->roar_until = t + 7.0;
  if ((r->mask & S_SULF) && !s->armed) s->armed = 1;
  if (s->hp_on) {
    double amount = (50.0 + 50.0 * 1.0) + (0.80 * (double)(int)r->agi + 0.08 * s->hp_max);
    if (TM(r, T_DREAM)) amount *= 1.30;
    heal_mod(r, s, amount, 1.0, 1, 1, 1);
  }
}

/* can a Survival Instincts cast change the damage? */
int si_useful(const Row* r) {
  if (TM(r, T_WILD) || (r->mask & S_SULF)) return 1;
  if (TM(r, T_DREAM) && (TM(r, T_SROAR) || (r->mask & S_PACK))) return 1;
  if (r->imask & I_HP_DEP) return 1;
  if (r->cast_refund_flat != 0.0 || r->cast_refund_mastery != 0.0) return 1;
  return 0;
}

/* feral_druid._simulate_feral(build, targets, spec, bound) -> total damage */
#if REPORT
double sim_bound(const Row* r, int bound, int si, int* status_out, St* keep_s, Sco* keep_q) {
#else
double sim_bound(const Row* r, int bound, int si, int* status_out) {
#endif
  St s;
  Sco q;
  q.nord = 0; q.seen = 0u;
#if REPORT
  s.nact = 0;
#endif
  if (r->targets > MAXT) { *status_out = 3; return 0.0; }
  s.targets = r->targets; s.status = 0; s.bound = bound;
  s.si = si; s.ready_si = 0.0;
  s.qn = 0; s.seq = 0u;
  s.shifted = SP_BEAR || SP_CAT;
  s.ferocity_on = SP_PRIMAL || (SP_BEAR && TM(r, T_GRIZZLY));
  s.lunar = SP_CAT && TM(r, T_LUNAR);
  s.ursoc = TM(r, T_URSOC) || ((r->mask & S_SHPAD) != 0);
  s.momentum = TM(r, T_MOMENTUM) != 0;
  s.rend = TM(r, T_REND) != 0;
  s.maim = TM(r, T_MAIM) != 0;
  s.wild = TM(r, T_WILD) != 0;
  s.razor = TM(r, T_RAZOR) != 0;
  s.frenzy = TM(r, T_FFRENZY) != 0;
  s.glass = GM(r, G_GLASS) || ((r->mask & S_GLAS) != 0);
  int st = 0;
  for (int w = 0; w < 6; w++) {
    double a = 15.0 - ((w & 1) ? 4.0 : 0.0) - (double)(w >> 1) * 2.0;  /* Maim: -4 armour on the main target; Apocalypse */
    s.tk[P_PLAIN][w] = armor_taken(a, &st);
    s.tk[P_MAG][w] = (r->mask & S_VOID) ? pen_taken(a, 0.0, 2.0) : s.tk[P_PLAIN][w];
    s.tk[P_ATK][w] = pen_taken(a, r->armor_pen, (INC_OFF && (r->mask & S_ICLV)) ? 3.0 : 0.0);
    s.tk[P_PHYS][w] = (r->mask & S_ICLV) ? pen_taken(a, 0.0, 3.0) : s.tk[P_PLAIN][w];
    if (r->prim) {  /* ArmorDamage_Increase: Voidseeker / Iron Cleaver need PrimalInstincts == false; item penetration stays */
      s.tk[P_MAG][w] = s.tk[P_PLAIN][w];
      s.tk[P_PHYS][w] = s.tk[P_PLAIN][w];
      s.tk[P_ATK][w] = pen_taken(a, r->armor_pen, 0.0);
    }
  }
  if (st) { *status_out = st; return 0.0; }
  s.fer_max = s.ferocity_on ? (100.0 + r->mastery + (TM(r, T_PFURY) ? 25.0 : 0.0)) : 0.0;
  s.fer_rate = s.ferocity_on ? 12.0 * (1.0 + r->haste) * (1.0 + 0.01 * r->mastery) : 0.0;
  s.rake_period = 1.0 / (1.0 + r->haste + (TM(r, T_OPEN) ? 0.25 : 0.0));
  s.crit_bonus = 0.0;
  s.rating_bonus = 0.0;
  if (SP_CAT) {
    s.crit_bonus += 10.0;
    if (s.ursoc) s.crit_bonus += (25.0 <= r->armor) ? 25.0 : r->armor;
    if (s.lunar) s.rating_bonus += 0.15;
  }
  s.mana = r->mana_max; s.mana_time = 0.0; s.fer = 0.0; s.fer_time = 0.0;
  s.lm = 1.0 + r->luck; s.tnow = 0.0; s.q = &q;
  for (int t = 0; t < MAXT; t++) { s.ch_n[t] = 0; s.ch_t[t] = 0.0; s.ch_lo[t] = INFINITY; }
  inc_init(r, &s, r->targets, 0, si ? 1 : 0);  /* Survival Instincts: avoided attacks cut its cooldown */
  s.bv_g = GM(r, G_BV) ? 1 : 0;
  s.bv_on = INC_BV_ON(r, s.bv_g);
#if INC_OFF
  s.hits_on = 0; s.hp_on = 0;
#endif
  for (int k = 0; k < 3; k++) s.ready[k] = 0.0;
  for (int i = 0; i < MAXT; i++) s.rake[i] = -1.0;
  s.berserk_until = -1.0; s.roar_until = -1.0; s.maim_until = -1.0;
  s.bite_window = -1.0; s.swipe_window = -1.0; s.next_hit_bonus = 0.0;
  for (int i = 0; i < MAXT; i++) s.rake_acc[i] = 0.0;
  s.armed = 0; s.rake_clock = 0;
  ap_init(&s.ap, GM(r, G_FREN) ? frenzy_chance(r->luck) : 0.0, (r->mask & S_SILM) ? SILENT_AS : 0.0,
          (r->mask & S_SILM) ? SILENT_DUR : 0.0);
  double hero_ready = 0.0, next_attack = 0.0;
  int guard = 0;
  inc_start(r, &s);
  while (guard < 200000) {
    guard += 1;
    if (s.status) break;
    inc_bv_flush(r, &s, r->agi, 0);
    s.ready_si = inc_hourglass(r, &s, s.last_w, s.ready_si, cooldown(r, &s, 9.0, 3, s.wild ? 1.0 : 0.0));  /* Q: Survival Instincts A0C4 */
    double pk = peek(&s);
    double moment = (pk < next_attack) ? pk : next_attack;
    int hit_j = -1, hit_k = -1;
    double next_inc = (s.hits_on || s.hp_on) ? inc_next(&s, s.targets, &hit_j, &hit_k) : 1.0e9;
    if (next_inc < moment) moment = next_inc;
    if (hero_ready <= moment && hero_ready < FIGHT) {
      if (si_want(r, &s, hero_ready)) { cast_si(r, &s, hero_ready); continue; }
      int spell = -1;
      for (int b = 0; b < 3; b++) if (s.ready[b] <= hero_ready) { spell = b; break; }
      if (spell >= 0) {
        if (!pay(&s, r, cast_cost(spell), hero_ready)) { s.ready[spell] = hero_ready + 0.25; continue; }
        act(&s, hero_ready, spell);
        s.tnow = hero_ready;
        inc_cast(r, &s, hero_ready, spell);
        cast_heal(r, &s, hero_ready, cast_cost(spell));
        s.ready[spell] = hero_ready + cast_cd(r, &s, spell);
        on_cast(&s, r, spell, hero_ready);
        if ((r->mask & S_SULF) && !s.armed) s.armed = 1;
        push(&s, hero_ready + CAST_POINT, K_CAST, spell);
        double busy = hero_ready + CAST_TIME + r->cast_lock;
        hero_ready = busy;
        next_attack = (next_attack >= busy) ? next_attack : busy;
        continue;
      }
      double wake = FIGHT;
      int any = 0;
      for (int b = 0; b < 3; b++) {
        double t = s.ready[b];
        if (t > hero_ready + 1e-9) { if (!any || t < wake) wake = t; any = 1; }
      }
      if (!any) wake = FIGHT;
      double sw = si_wake(&s, hero_ready);
      if (sw < wake) wake = sw;
      if (wake <= moment) { hero_ready = wake; continue; }
      double mw = (wake < FIGHT) ? wake : FIGHT;
      hero_ready = (hero_ready >= mw) ? hero_ready : mw;
    }
    if (moment >= FIGHT) break;
    s.tnow = moment;
    if (s.hp_on) regen_adv(r, &s, moment);
    if (moment == next_inc) {
      inc_event(r, &s, moment, hit_j, hit_k, s.targets);
      continue;
    }
    if (moment == next_attack && (s.qn == 0 || next_attack < peek(&s))) {
      on_attack(&s, r, &q, moment);
      next_attack = moment + attack_interval(r, &s, moment);
      continue;
    }
    int qi = peek_idx(&s);
    double now = s.q_w[qi];
    int kind = s.q_k[qi], payload = s.q_p[qi];
    s.qn--;
    s.q_w[qi] = s.q_w[s.qn]; s.q_s[qi] = s.q_s[s.qn]; s.q_k[qi] = s.q_k[s.qn]; s.q_p[qi] = s.q_p[s.qn];
    if (kind == K_CAST) resolve(&s, r, &q, payload, now);
    else on_rake(&s, r, &q, now);
  }
  if (s.status) { *status_out = s.status; return 0.0; }
  inc_bv_flush(r, &s, r->agi, 1);
  double total = 0.0;
  for (int i = 0; i < q.nord; i++) total += q.src[q.ord[i]];
#if REPORT
  frecover(&s, r, FIGHT);
  *keep_s = s; *keep_q = q;
#endif
  return total;
}

/* feral_druid.simulate: with the Diamond Ring the best binding (first wins ties), else unbound */
#if REPORT
double fight(const Row* r, int* status_out, St* keep_s, Sco* keep_q, int* bound_out) {
  St ts; Sco tq;
#define SIM(b, m, st) sim_bound(r, b, m, st, &ts, &tq)
#define KEEP(b, m) do { *keep_s = ts; *keep_q = tq; *bound_out = (b) + 4 * (m); } while (0)
#else
double fight(const Row* r, int* status_out) {
#define SIM(b, m, st) sim_bound(r, b, m, st)
#define KEEP(b, m) do { } while (0)
#endif
  /* the player's choices: the Diamond Ring binding, and whether / how to press Survival Instincts (best wins, first
   * on ties; never pressing it is the old fight) */
  int nm = 1;
#ifndef SI_OFF  /* tests only: never press Survival Instincts, as before 2026-11-30 */
  if (si_useful(r)) nm = (TM(r, T_DREAM) && (TM(r, T_SROAR) || (r->mask & S_PACK))) ? 3 : 2;
#endif
  int b0 = (r->mask & S_RING) ? 0 : -1, b1 = (r->mask & S_RING) ? 3 : 0;
  double best = 0.0;
  int have = 0;
  for (int m = 0; m < nm; m++)
    for (int b = b0; b < ((b1 > b0) ? b1 : b0 + 1); b++) {
      int st = 0;
      double d = SIM(b, m, &st) / FIGHT;
      if (st) { *status_out = st; return 0.0; }
      if (!have || d > best) { best = d; have = 1; KEEP(b, m); }
    }
  return best;
}
#undef SIM
#undef KEEP

#define IDX(item, slots, leg, orb, amp) (((((long)(item) * 7 + (slots)) * 2 + (leg)) * 2 + (orb)) * 2 + (amp))

typedef struct {
  __global const long* dp0; __global const long* dp1; long count_without; long total;
  int npieces; __global const int* pkind; __global const int* pamp;
  __global const double* fold; __global const double* uniq; __global const ulong* pmask; __global const int* psrc;
  int nmag; __global const int* mag_kind; __global const int* mag_id; __global const double* mag_amt;
  int nphy; __global const int* phy_kind; __global const int* phy_id; __global const double* phy_amt;
  __global const double* pal; __global const double* base; __global const ulong* pimask; __global const double* pinc;
} Tab;

int unrank(Tab* T, long index, int* chosen) {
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
      int took = 0;
      for (int count = 1; count <= slots; count++) {
        long branch = table[IDX(item + 1, slots - count, leg, orb, amp)];
        if (rank < branch) {
          for (int cc = 0; cc < count; cc++) chosen[k++] = item;
          item++; slots -= count; took = 1;
          break;
        }
        rank -= branch;
      }
      if (!took) return 1;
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

/* feral_druid.sheet(build, spec): shadow.character(feral bases, white 32, no baked buffs, agility primary),
   then the feral attack damage, mana, swing, health and armour */
void sheet(Tab* T, Row* r, const int* chosen, uint tmask, uint gmask, const int* pts, int targets, int* group) {
  int first[6];
  double intel = T->base[0], strength = T->base[1], agility = T->base[2];
  double potency = 0.5 * (double)pts[7];
  double mastery = (double)pts[8];
  double damage = 2.0 * (double)pts[5] + LVL_DAMAGE;
  double mana = 20.0 * (double)pts[1] + LVL_MANA;
  double crit = (double)pts[6];
  double rating = 0.0;
  double haste = 0.01 * (double)pts[3];
  double aspd = 0.02 * (double)pts[4];
  ulong mask = 0;
  inc_sheet_init(r); r->heal_power += INC_ESC_HEAL(pts); r->pet_sum = INC_ESC_PET(pts);
  int n_core = 0, n_sulg = 0, sc = 0, sc65 = 0, dap = 0, has_shop = 0, has_drop = 0;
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
    agility = agility + f[6];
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
    if (m & S_CORE) n_core++;
    if (m & S_SULG) n_sulg++;
    __global const double* u = T->uniq + (long)p * NU;
    if (u[11] != 0.0) sc = 1;
    if (u[12] != 0.0) sc65 = 1;
    if (T->psrc[p] == 1) has_shop = 1;
    else if (T->psrc[p] == 2) has_drop = 1;
  }
  r->tmask = tmask; r->gmask = gmask; r->mask = mask;
  *group = (has_shop && has_drop) ? 3 : has_shop ? 1 : has_drop ? 2 : 0;
  if (GM(r, G_FORT)) agility += 4.0 + 2.0 * LEVEL;
  if (GM(r, G_SUPR)) mastery += 20.0;
  damage = 32.0 + 0.75 * intel + damage;
  mana = 175.0 + 7.0 * intel + mana;
  if (GM(r, G_ANIM)) { crit += 12.0; rating += 0.15; }
  if (GM(r, G_MIND)) haste += 0.07;
  double agility_speed = 0.004 * agility;
  agility_speed = (1.0 <= agility_speed) ? 1.0 : agility_speed;
  double asum = aspd + agility_speed;
  asum = (4.0 <= asum) ? 4.0 : asum;
  aspd = (-0.8 >= asum) ? -0.8 : asum;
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
  double cast_lock = 0.0, armor_pen = 0.0, auto_pct = 1.0, regen_rate = 0.0, mp5 = 0.0;
  double keep = 1.0, rflat = 0.0, rmast = 0.0, persec = 0.0, aflat = 0.0, apct = 0.0, dpct = 0.0;
  double item_armor = 0.0, item_health = INC_ESC_HP(pts), pet_items = 0.0;
  int acrit = 0, nexec = 0;
  for (int si = 0; si < 6; si++) {
    if (!first[si]) continue;
    __global const double* u = T->uniq + (long)chosen[si] * NU;
    __global const double* a = T->pal + (long)chosen[si] * NPAL;
    cast_lock += u[1];
    if (u[2] != 0.0) dap = 1;
    armor_pen += u[3];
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
    item_armor += a[0];
    item_health += a[1];
    pet_items += a[2];
    INC_FOLD(r, T->pinc + (long)chosen[si] * NINC);
  }
  double mag_sum = 0.0;
  for (int e = 0; e < T->nmag; e++)
    if (present(T, T->mag_kind[e], T->mag_id[e], chosen, tmask, gmask)) mag_sum += T->mag_amt[e];
  double phy_sum = 0.0;
  for (int e = 0; e < T->nphy; e++)
    if (present(T, T->phy_kind[e], T->phy_id[e], chosen, tmask, gmask)) phy_sum += T->phy_amt[e];
  double luck = 0.01 * (double)pts[9];
  for (int si = 0; si < 6; si++) if (first[si]) luck += T->uniq[(long)chosen[si] * NU + 13];
  if (GM(r, G_FORTUNE)) luck += 0.15;
  /* feral_druid.sheet */
  double item_damage = damage - 32.0 - 0.75 * intel;
  double ad = 32.0 + 0.75 * agility + item_damage;
  double mana_max = mana - 55.0;
  double stat = (1.20 + 0.10 * intel) * (1.0 + regen_rate);
  stat += mp5 / 5.0;
  stat += persec * mana_max;
  if (GM(r, G_REPL)) stat += 1.50 + 0.0075 * mana_max;
  double health = 250.0 + 15.0 * strength + item_health;
  if (SP_BEAR) health += 180.0 + 20.0 * LEVEL;
  double armor = 1.0 + 0.1 * agility;
  armor += item_armor;
  r->intel = intel; r->str = strength; r->agi = agility; r->potency = potency; r->mastery = mastery; r->ad = ad;
  r->mana_max = mana_max; r->crit = (100.0 <= crit) ? 100.0 : crit; r->rating = rating; r->haste = haste; r->aspd = aspd;
  r->spell_mult = sc65 ? 1.65 : 1.50;
  r->flat_cdr = flat_cdr; r->cd_temp = cd_temp; r->cast_lock = cast_lock;
  r->auto_pct = auto_pct; r->armor_pen = armor_pen; r->luck = luck; r->attack_potency = dap ? 2.0 : 1.0;
  r->attack_base = (SP_CAT ? 1.4 : 1.7) * ((mask & S_GALA) ? 1.20 : 1.0);
  r->mana_regen = stat * 0.80;
  r->cast_refund = 1.0 - keep; r->cast_refund_flat = rflat; r->cast_refund_mastery = rmast;
  r->attack_mana = aflat; r->attack_mana_pct = apct; r->attack_mana_crit = acrit ? 1.0 : 0.0; r->damage_mana_pct = dpct;
  r->mag_sum = mag_sum; r->phy_sum = phy_sum; r->max_hp = health; r->armor = armor;
  r->spell_crit = sc; r->nexec = nexec; r->targets = targets;
  /* incoming layer: O00R health = the sheet health (Bear Form +480), armour 1 + 0.1 AGI + items (Dragon Figurine);
   * Bear Form regenerates 0.2 AGI (+ 0.25 STR with Son of Ursoc I0KM / I0RW) per second (Health_Regen);
   * Primalist Ring 0.5% Physical Type per point of HP regeneration for Agility heroes */
  r->hp = health;
  r->armor_hero = armor;
  if (SP_BEAR) {
    double bear = 0.20 * (double)(int)agility;
    if (TM(r, T_URSOC) || (mask & S_SHPAD)) bear += 0.25 * (double)(int)strength;
    r->regen += bear;
  }
  double regen_stat = inc_sheet_finish(r, health);
  if (r->imask & I_PRIM) r->phy_sum += 0.005 * regen_stat;
  r->pool_on = ((r->imask & (I_GIANT | I_CRIM | I_IGM | I_FURN | I_BLS)) || r->pool_flat != 0.0 || r->voodoo != 0.0) ? 1 : 0;
  /* Primal Instinct I0RS (Cat / Bear Form only: PrimalInstinctsCheck): the Feral Druid deals damage as a summon;
   * Pet Damage = item Pet Damage + 1.5% per point (Pet_Damage_Tooltip); Mark of the Wild gives a summon with mana
   * +40 max mana (A03M) */
  r->prim = (TM(r, T_PINST) && (SP_CAT || SP_BEAR)) ? 1 : 0;
  r->pet_items = pet_items;
  r->pet_total = pet_items + 0.015 * (double)pts[10];
  r->pool_base = 0.0;
  if (r->prim) {
    if (mask & S_MOTW) { r->pool_base += 0.18; r->mana_max += 40.0; }
  } else if (mask & S_TIGER) r->pool_base += 0.50 * (INC_OFF ? pet_items : r->pet_total);  /* PetDamage_Items has the ESC points */
  if (r->prim || r->pool_base != 0.0) r->pool_on = 1;
}

#if !REPORT
double row_value(Tab* T, long index, uint tmask, uint gmask, const int* pts, int targets, int* status, int* group) {
  int chosen[6];
  if (unrank(T, index, chosen)) { *status = 1; *group = 0; return 0.0; }
  Row r;
  sheet(T, &r, chosen, tmask, gmask, pts, targets, group);
  return fight(&r, status);
}
#endif

#define TAB_ARGS \
    __global const long* dp0, __global const long* dp1, const long count_without, const long total, \
    const int npieces, __global const int* pkind, __global const int* pamp, \
    __global const double* fold, __global const double* uniq, __global const ulong* pmask, __global const int* psrc, \
    const int nmag, __global const int* mag_kind, __global const int* mag_id, __global const double* mag_amt, \
    const int nphy, __global const int* phy_kind, __global const int* phy_id, __global const double* phy_amt, \
    __global const double* pal, __global const double* base, __global const ulong* pimask, __global const double* pinc

#define TAB_INIT \
  Tab T; T.dp0 = dp0; T.dp1 = dp1; T.count_without = count_without; T.total = total; \
  T.npieces = npieces; T.pkind = pkind; T.pamp = pamp; T.fold = fold; T.uniq = uniq; T.pmask = pmask; T.psrc = psrc; \
  T.nmag = nmag; T.mag_kind = mag_kind; T.mag_id = mag_id; T.mag_amt = mag_amt; \
  T.nphy = nphy; T.phy_kind = phy_kind; T.phy_id = phy_id; T.phy_amt = phy_amt; \
  T.pal = pal; T.base = base; T.pimask = pimask; T.pinc = pinc;

#if !REPORT
__kernel void cls_bare(const long start, const int n, const int targets, TAB_ARGS,
    __global double* out_dps, __global uchar* out_group, __global uchar* out_status)
{
  int gid = get_global_id(0);
  if (gid >= n) return;
  TAB_INIT
  int pts[NP];
  for (int j = 0; j < NP; j++) pts[j] = 0;
  int status = 0, group = 0;
  double d = row_value(&T, start + gid, 0u, 0u, pts, targets, &status, &group);
  out_dps[gid] = d; out_group[gid] = (uchar)group; out_status[gid] = (uchar)status;
}

__kernel void cls_rows(const int n, const int targets, __global const long* chunks, __global const uint* tmasks,
    __global const uint* gmasks, __global const int* points, __global const int* tlpoints, TAB_ARGS,
    __global double* out_dps, __global uchar* out_group, __global uchar* out_status)
{
  int gid = get_global_id(0);
  if (gid >= n) return;
  TAB_INIT
  int pts[NP];
  for (int j = 0; j < NP; j++) pts[j] = points[(long)gid * NP + j];
  int status = 0, group = 0;
  double d = row_value(&T, chunks[gid], tmasks[gid], gmasks[gid], pts, targets, &status, &group);
  out_dps[gid] = d; out_group[gid] = (uchar)group; out_status[gid] = (uchar)status;
}
#endif

/* Explicit pieces (-1 = empty slot): the one-slot screen and any build outside the pool's 6-item ranks. */
int picks_ok(Tab* T, __global const int* picks, long gid, int* chosen) {
  for (int j = 0; j < 6; j++) {
    int p = picks[gid * 6 + j];
    if (p >= T->npieces) return 0;
    chosen[j] = (p < 0) ? -1 : p;
  }
  return 1;
}

#if !REPORT
__kernel void cls_pick(const int n, const int targets, __global const int* picks, __global const uint* tmasks,
    __global const uint* gmasks, __global const int* points, TAB_ARGS,
    __global double* out_dps, __global uchar* out_group, __global uchar* out_status)
{
  int gid = get_global_id(0);
  if (gid >= n) return;
  TAB_INIT
  int pts[NP];
  for (int j = 0; j < NP; j++) pts[j] = points[(long)gid * NP + j];
  int status = 0, group = 0, chosen[6];
  double d = 0.0;
  if (!picks_ok(&T, picks, gid, chosen)) status = 1;
  else {
    Row r;
    sheet(&T, &r, chosen, tmasks[gid], gmasks[gid], pts, targets, &group);
    d = fight(&r, &status);
  }
  out_dps[gid] = d; out_group[gid] = (uchar)group; out_status[gid] = (uchar)status;
}
#else
#define NSTAT 21
__kernel void cls_report(const int n, const int targets, __global const int* picks, __global const uint* tmasks,
    __global const uint* gmasks, __global const int* points, TAB_ARGS,
    __global double* out_dps, __global uchar* out_group, __global uchar* out_status,
    __global double* out_src, __global int* out_ord, __global int* out_nord, __global double* out_mana,
    __global double* out_act_t, __global int* out_act_id, __global int* out_nact, __global double* out_stats)
{
  int gid = get_global_id(0);
  if (gid >= n) return;
  TAB_INIT
  int pts[NP];
  for (int j = 0; j < NP; j++) pts[j] = points[(long)gid * NP + j];
  int status = 0, group = 0, chosen[6], bound = -1;
  double d = 0.0;
  St ks; Sco kq; Row r;
  ks.nact = 0; ks.mana = 0.0; kq.nord = 0;
  if (!picks_ok(&T, picks, gid, chosen)) status = 1;
  else {
    sheet(&T, &r, chosen, tmasks[gid], gmasks[gid], pts, targets, &group);
    d = fight(&r, &status, &ks, &kq, &bound);
  }
  out_dps[gid] = d; out_group[gid] = (uchar)group; out_status[gid] = (uchar)status;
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
    o[7] = r.rating; o[8] = r.haste; o[9] = r.aspd; o[10] = r.luck; o[11] = r.mana_max; o[12] = r.mana_regen;
    o[13] = r.attack_base / (1.0 + r.aspd); o[14] = r.cd_temp; o[15] = r.flat_cdr; o[16] = r.armor_pen;
    o[17] = r.max_hp; o[18] = r.armor; o[19] = (double)bound; o[20] = r.spell_crit ? 1.0 : 0.0;
  }
}
#endif
"""
KERNEL = (KERNEL.replace("@INC_HEAD@", INC.INC_HEAD + "#define NINC %d\n" % INC.NINC + INC.spell_code("feral_druid") + "#define CLS_MAG mag_sum\n#define CLS_PHY phy_sum\n")
          .replace("@INC_ROW_FIELDS@", INC.INC_ROW_FIELDS).replace("@INC_ST_FIELDS@", INC.INC_ST_FIELDS)
          .replace("@INC_C1@", INC.INC_C1).replace("@INC_C2@", INC.INC_C2))
KERNEL = KERNEL.replace("#pragma OPENCL FP_CONTRACT OFF\n", "#pragma OPENCL FP_CONTRACT OFF\n" + AP.C, 1)

SPECIAL_BITS = {
    "I00D": 0, "I0BR": 1, "I07O": 2, "I0JO": 3, "I0QT": 4, "tlum": 5, "I0JA": 6, "I096": 7, "I03C": 8,
    "I00L": 9, "I00Y": 10, "I07P": 11, "I048": 12, "I0FW": 13, "I0RV": 14, "I0RW": 15, "I0RY": 16, "I0QN": 17,
    "I0PU": 18, "I0PS": 19, "I07Y": 20, "I055": 21,
    "I05W": 22, "I04A": 23, "I06B": 24, "schl": 25, "I0GQ": 26, "I0NL": 27, "I0T2": 28,  # summon items (Primal Instinct)
}
TALENT_BITS = {
    "I0KJ": 0, "I0NO": 1, "I0MN": 2, "I0KL": 3, "I0PX": 4, "I0PZ": 5, "I0RU": 6, "I0Q0": 7, "I09M": 8,
    "I0KM": 9, "I0KI": 10, "I0PY": 11, "I0AE": 12, "I0RT": 13,
    "I0KN": 20,  # Dreamwalker: Survival Instincts (2026-11-30)
    # IGNORED_TALENTS and the talent pages: no effect on the fight
    "I0KK": 21, "I0A1": 22, "I0RS": 23, "I0MD": 24, "I0MC": 25,
}
GLYPH_BITS = {"I0H3": 20, "I0EN": 17, "I0H4": 18, "I0HB": 19, "I0H5": 16, "I0AV": 0, "I0JA": 1, "I07B": 2, "I0EK": 3, "I0HC": 4, "I0OF": 5, "I0EJ": 6, "I0GZ": 7, "I0H0": 8,
              "I0OH": 9, "I0H6": 10}  # I0OH Beastfury: summons +25% crit (Primal Instinct)
NO_EFFECT = frozenset()
SPECS = {"primal": 0, "guardian": 1, "savage": 2}

# Level-15 Feral Druid O00R (map 2.5.2c), moved from the removed sunken_sim.feral_druid model
LEVEL = 15
FERAL_STR = int(14 + (LEVEL - 1) * 1.4)
FERAL_AGI = int(25 + (LEVEL - 1) * 2.5)
FERAL_INT = int(11 + (LEVEL - 1) * 1.1)
FERAL_BASE_HP = 250.0


def level_stats(LEVEL: int) -> list:
    """[INT, STR, AGI] of the hero's sheet without items at a level."""
    FERAL_STR = int(14 + (LEVEL - 1) * 1.4)
    FERAL_AGI = int(25 + (LEVEL - 1) * 2.5)
    FERAL_INT = int(11 + (LEVEL - 1) * 1.1)
    return [float(FERAL_INT), float(FERAL_STR), float(FERAL_AGI)]


HERO_CLASS = "FeralDruid"
TALENT_NAMES = {
    "I0KN": "Dreamwalker", "I0KJ": "Primal Fury", "I0NO": "Razor Claws", "I0MN": "Savage Roar", "I0KL": "Maim",
    "I0PX": "Feral Frenzy", "I0KK": "Guardian of Elune", "I0PZ": "Strength of the Wild", "I0RU": "Grizzly Bear",
    "I0Q0": "Savage Momentum", "I09M": "Rend and Tear", "I0A1": "Survival of the Fittest", "I0KM": "Son of Ursoc",
    "I0KI": "Open Wounds", "I0PY": "Shred", "I0AE": "Fresh Wound", "I0RS": "Primal Instinct",
    "I0RT": "Lunar Inspiration",
}
IGNORED_TALENTS = frozenset({"I0KK", "I0A1"})
DIAMOND = "I00D"
PET_RE = re.compile(r"\+(\d+)% Pet Damage\b")


def feral_druid_tables(space, items, sources) -> dict:
    """class_cl.character_tables with the agility primary fold, item armour and item health."""
    from sunken_sim import pressure, shadow
    from sunken_sim.stacking import stack_fields

    if (shadow.LEVEL, pressure.AGI_ARMOR, pressure.STR_HP) != (LEVEL, 0.1, 15.0):
        raise ValueError("kernel constants assume level 15, 0.1 armour per AGI and 15 HP per STR")
    if (shadow.CAST_POINT, shadow.CAST_BACKSWING) != (0.15, 0.30):
        raise ValueError("kernel constants assume cast 0.15 + 0.30")
    AP.check()
    t = C.character_tables(space, items, sources, SPECIAL_BITS, TALENT_BITS, GLYPH_BITS, NO_EFFECT,
                           [*level_stats(C.hero_level()), float(FERAL_BASE_HP)],
                           "Feral Druid")
    pieces = space.pieces
    n = len(pieces)
    fold = t["fold"].reshape(n, 2, C.NF).copy()
    pal = np.zeros((n, NPAL), dtype=np.float64)
    for i, piece in enumerate(pieces):
        item = items[piece.code]
        code = item.rawcode
        bonus = stack_fields(code)
        for state, first in ((0, True), (1, False)):
            if first:
                prim = bonus["primary"] if (bonus.get("primary") and not item.agility and not item.all_stats) else 0.0
            else:
                prim = bonus.get("primary", 0)
            fold[i, state, 6] = prim
        armor = item.armor
        if float(armor) != int(armor):
            raise ValueError(f"{code}: fractional item armour {armor}")
        pal[i] = [float(armor), float(sum(C.health_lines(item.tip))),
                  sum(int(v) for v in PET_RE.findall(item.tip or "")) / 100.0]
    t["fold"] = np.ascontiguousarray(fold.reshape(-1))
    t["pal"] = np.ascontiguousarray(pal.reshape(-1))
    t.update(INC.inc_tables(space, items))
    return t


class FeralDruidCL(C.ExactCL):
    hero = "feral_druid"
    PYTHON = False  # sunken_sim.feral_druid fight model removed 2026-11-27: fixtures + report mode
    KERNEL = KERNEL
    SOURCE_NAMES = ("Автоатака", "Swipe", "Savage Bite", "Rake", "Feral Frenzy", "Всплеск огня", "Sulfuras",
                    "Sulfuras (удар)", "Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard",
                    "Bloodlord's Regalia", "Ice Cleaver", "Dark Ranger's Longbow", "Saberclaws", "Glyph of Blood Violence", "Sigil of Al'ar", "Black Raven", "Dinokeeper's Warmace", "Shugi's Swimsuit", "Signet of the Swarm", "Signet of the Swarm (DISEASE)", "Crown of the Scourgelord", "Sinister Deathblade") + INC.EX_SOURCES
    ACTION_NAMES = ("Swipe", "Savage Bite", "Stampeding Roar", "Survival Instincts")
    STAT_KEYS = ("int", "str", "agi", "ad", "potency", "mastery", "crit", "rating", "haste", "attack_speed", "luck",
                 "mana_max", "mana_regen", "swing", "cd_temp", "flat_cdr", "armor_pen", "max_hp", "armor", "bound",
                 "spell_crit")
    BOOL_STATS = ("spell_crit",)
    NSRC, MAXA = 32, 160

    def report(self, codes, talents=(), glyphs=(), points: dict | None = None) -> dict:
        """class_cl report plus the Elemental Orb mode, the Diamond Ring binding and the ESC-only sheet lines."""
        from sunken_sim.shadow import ORB_MODE

        rep = super().report(codes, talents, glyphs, points)
        code = int(rep["stats"].pop("bound"))  # binding + 4 x Survival Instincts mode
        si = (code + 1) // 4
        bound = code - 4 * si
        rep["bound_spell"] = self.ACTION_NAMES[bound] if bound >= 0 else None
        rep["survival_instincts"] = ("never", "on cooldown", "extend Stampeding Roar")[si]
        rep["orb_mode"] = next((name for code, name in ORB_MODE.items() if code in set(codes)), None)
        rep["stats"]["healing_power"] = float(int((points or {}).get("healing_power", 0)))
        rep["stats"]["pet_damage"] = 0.015 * int((points or {}).get("pet_damage", 0))
        return rep
    SPECS = SPECS
    TALENT_BITS = TALENT_BITS
    GLYPH_BITS = GLYPH_BITS
    NO_EFFECT = NO_EFFECT
    KEY_FREE = ()  # the fight does not depend on Potency: a replayed fight scores like a fresh one
    TABLE_KEYS = ("dp0", "dp1", "count_without", "total", "npieces", "pkind", "pamp", "fold", "uniq", "pmask", "psrc",
                  "nmag", "mag_kind", "mag_id", "mag_amt", "nphy", "phy_kind", "phy_id", "phy_amt", "pal", "base",
                  "pimask", "pinc")
    SCALARS = {"count_without": np.int64, "total": np.int64, "npieces": np.int32, "nmag": np.int32, "nphy": np.int32}

    @staticmethod
    def module():
        raise RuntimeError("feral_druid: the Python fight model was removed (2026-11-27)")

    def tables(self, space, items, sources):
        return feral_druid_tables(space, items, sources)

    def timeline_key(self, build):
        # feral_druid._timeline_key left out Potency, which never changes the fight (health and healing points do since 2026-12-23);
        # the key is every other ESC point.
        from dataclasses import fields

        free = {"potency_points"}
        return tuple((f.name, getattr(build, f.name)) for f in fields(build) if f.name.endswith("_points")
                     and f.name not in free)


oracle = C.oracle
parity = C.parity
parity_full = C.parity_full
random_builds = C.random_builds
self_check = C.self_check


# Talents / items whose effect depends on the incoming-hit model (docs/defense-model.md)
INCOMING_TALENTS = frozenset({"I0AE"})
# talents whose model changed after the fixtures were frozen (Primal Instinct, 2026-12-04)
MODEL_FIX_TALENTS = frozenset({"I0RS"})
INCOMING_ITEMS = INC.INCOMING_ITEMS
# map fixes after the Python model was removed: penetration only on attacks, Voidseeker / Iron Cleaver, Fire Orb
# splash through the class damage (AGI), Sulfuras splash with Potency, the echo without penetration, Ice Cleaver
MODEL_FIX_ITEMS = frozenset({"I07W", "I08P", "I06O", "I041", "I0DC", "ram1", "I0P2", "I0FF", "I0HH", "I09E", "I0HR", "I06K", "I07U", "I031", "I0DU", "I0IU", "I0JU", "I0NT", "I0QN", "I0QV", "I07Y", "I055", "I07O", "lgdh",
                             "I0BR", "I08J", "schl"})  # I08J: Longbow arrows on the Razor Claws shares; schl: Tiger's Visage (2026-12-04)
MODEL_FIX_GLYPHS = frozenset({"I0H6"})
