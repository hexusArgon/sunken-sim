"""Exact float64 OpenCL kernel for Windmaster fights (Upheaval, Storm, Combat).

One work-item scores one fight: unrank the six items (or take explicit pieces), fold the sheet like
the removed ``sunken_sim.windmaster.stats_of`` (agility primary, typed adds, luck / health stat lines) and run
its ``_simulate`` (the 2026-12-23 rework on the map's triggers) for each policy of the spec, keeping the best:
Windstorm (form O01K), Tornado, Lightning Rush, Skyslash, Wind Walk, Storm Cloud, Cyclone and Charged Blade behind their
dummies' cooldowns; Upheaval averages the four stratified runs of Windstorm's resets. Ledger sums in insertion order.

-DINC_OFF=1 replays the Python model; the default adds the incoming-hit layer (farm/hybrid/incoming_cl.py) and the item
effects. Host side: farm.hybrid.class_cl.
"""

from __future__ import annotations

import re

import numpy as np

from farm.hybrid import attack_procs_cl as AP
from farm.hybrid import class_cl as C
from farm.hybrid import incoming_cl as INC

NPAL = 14

KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

#ifndef TALENTS
#define TALENTS 1
#endif
/* spec: 0 upheaval, 1 storm, 2 combat */
#ifndef SPEC
#define SPEC 0
#endif
/* REPORT 1: the report kernel also keeps the final fight state (sources in Ledger order, casts, mana) */
#ifndef REPORT
#define REPORT 0
#endif
/* INC_OFF 1: sunken_sim.windmaster (no incoming hits, no hero health, no direct path) */
#ifndef INC_OFF
#define INC_OFF 0
#endif
#define MAXA 160
#define SP_UPH (SPEC == 0)
#define SP_STORM (SPEC == 1)
#define SP_COMBAT (SPEC == 2)
#define NTOR 8  /* live Tornados */

#define FIGHT 30.0
#define CAST_POINT 0.15
#define CAST_BACKSWING 0.30
#define MAXE 6
#define NF 15
#define NU 48
#define NP 11
#define NPAL 14
#define NOT_PLAYED 200
#ifndef MAXT
#define MAXT 10  /* class_cl.target_opts: 8 unless the fight has more targets */
#endif
#define BS 8
#define NSRC 36
#ifndef LEVEL
#define LEVEL 15.0  /* the build option of farm.hybrid.class_cl.level_opts */
#endif
#define CLS_INT_HERO 0  /* Agility hero: the model heal comes from an ally */
#define CLS_AGI_HERO 1

#define S_SULF (1UL<<0)
#define S_ORB  (1UL<<1)
#define S_GALA (1UL<<2)
#define S_SULG (1UL<<3)
#define S_TLUM (1UL<<4)
#define S_GLAS (1UL<<5)
#define S_FLSK (1UL<<6)
#define S_I03C (1UL<<7)
#define S_I00L (1UL<<8)
#define S_I00Y (1UL<<9)
#define S_HARN (1UL<<10)
#define S_ATIE (1UL<<11)
#define S_CORE (1UL<<12)
#define S_UNSI (1UL<<13)
#define S_MOTW (1UL<<17)   /* Mark of the Wild I06B: summons + 0.18 DamageIncrease; + 40 max mana, else + 7 crit */
#define S_SILM (1UL<<18)
#define S_ARUZ (1UL<<19)   /* Aruzal I052: Attack_Increase + 0.18 at <= 25% target health */
#define S_VOID (1UL<<20)   /* Voidseeker Hood I07Y: Magical Type damage ignores 2 armour */
#define S_ICLV (1UL<<21)   /* Iron Cleaver I055: Physical Type damage ignores 3 armour (attacks have no type) */
#define S_THORN (1UL<<22)  /* Predaplant Thorn I05W: summon crit multiplier + 0.20 */
#define S_REXX (1UL<<23)   /* Rexxar's Hunting Guise I04A (B049): summon attacks + 0.50 DamageIncrease */
#define S_PACK (1UL<<24)   /* Packleader's Talisman I0GQ: summons + 25% attack speed */
#define S_HUNTM (1UL<<25)  /* Huntmaster's Sigil I0NL: summons + 15% attack speed */
#define S_SKYF (1UL<<26)   /* Skyfeather Gloves I0T2: summon damage restores mana */
#define S_BEASTI (1UL<<27) /* Beastfury I0OH */
#define S_SWEAV (1UL<<14)  /* Stormweaver I0RH */
#define S_BEADS (1UL<<15)  /* Master's Warbeads I0RI */
#define S_SKYW (1UL<<16)   /* Skywrath Ring I0RJ */
#define S_WWALK (1UL<<28)  /* Windwalker Leggings I0RK */
@INC_HEAD@
#define CLS_DCS_ST(r, s, d) (s)->white += (d)
#define CLS_CRIT_RAW 1

#define T_BLADE (1u<<0)
#define T_RAGING (1u<<1)
#define T_SHIFT (1u<<2)
#define T_SKYFURY (1u<<3)
#define T_FLOW (1u<<4)
#define T_SHRED (1u<<5)
#define T_MISTRAL (1u<<6)
#define T_SRAGE (1u<<7)
#define T_WINTER (1u<<8)
#define T_GATHER (1u<<9)
#define T_CBLADE (1u<<10)
#define T_CHILLW (1u<<11)
#define T_GTORN (1u<<12)
#define T_ILLU (1u<<13)
#define T_GUST (1u<<14)
#define T_EYE (1u<<15)
#define T_HURR (1u<<16)
#define T_FURY (1u<<17)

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
#define G_BEAST (1u<<10)  /* Beastfury I0OH: summon crit + 25 */
#define G_BV (1u<<9)  /* Glyph of Blood Violence I0H6 */

#define TM(r, x) (TALENTS && ((r)->tmask & (x)))
#define GM(r, x) (TALENTS && ((r)->gmask & (x)))

/* Ledger order: the 11 seeded sources, then first writes */
#define N_AUTO 0
#define N_SLASH 1
#define N_TORN 2
#define N_RUSH 3
#define N_WIND 4
#define N_WINDA 5
#define N_CYC 6
#define N_CYCA 7
#define N_SRAGE 8
#define N_ILLU 9
#define N_CBLADE 10
#define N_SPLASH 11
#define N_SULF 12
#define N_ECHO 13
#define N_REFL 14
#define N_SUNS 15
#define N_SOD 16
#define N_EVADE 17
#define N_BLOOD 18
#define N_ICE 19
#define N_LBOW 20
#define N_SABER 21
#define N_BV 22
#define N_SIGIL 23
#define N_RAVEN 24
#define N_SWARM 25
#define N_SWARMD 26
#define N_SCOURGE 27
#define N_DBLADE 28

/* damage kinds (PreDamage_Increase / ArmorDamage_Increase) */
#define K_ATTACK 0  /* IsDamageAttack: no damage type */
#define K_PHYS 1    /* Physical Type spell */
#define K_MAGIC 2   /* Magical Type spell: the Sulfuras splash */
#define K_PLAIN 3   /* untyped spell: Windstorm outside Storm, Charged Blade, the Fire Orb splash */
#define K_ENH 4     /* DAMAGE_TYPE_ENHANCED: no armour (INC_OFF: once more) (the Sulfuras echo) */

/* buttons (host ACTION_NAMES) */
#define B_WALK 0
#define B_TORNADO 1
#define B_SKY 2
#define B_RUSH 3
#define B_STORM 4
#define B_CLOUD 5
#define GRID 0.25

typedef struct {
  double str, agi, intel, potency, mastery, damage, crit, crit_raw, rating, haste, aspd;
  double magic_add, phys_add, armor_pen, auto_pct, attack_potency, cd_temp, flat_cdr;
  double luck, mana_max, mana_regen, cast_lock, hp;
  double cast_refund, cast_refund_flat, cast_refund_mastery, attack_mana, attack_mana_pct, attack_mana_crit, damage_mana_pct;
  double ex_thr[MAXE], ex_pct[MAXE];
  double spell_mult, pet_damage, summon_crit, summon_rating, summon_speed;
@INC_ROW_FIELDS@  int nexec, targets, glass, spell_crit;
  uint tmask, gmask;
  ulong mask;
  int only;  /* play this policy alone (class_cl.ExactCL.bare), -1 = all */
} Row;

typedef struct {
  double src[NSRC]; int ord[NSRC]; int nord; ulong seen;
  double ch_e[MAXT][BS + 1], ch_m[MAXT][BS + 1]; int ch_n[MAXT]; double ch_t[MAXT], ch_lo[MAXT];  /* Chill */
  double sh_e[MAXT][BS + 1], sh_m[MAXT][BS + 1]; int sh_n[MAXT]; double sh_t[MAXT], sh_lo[MAXT];  /* Shredding Wind B056 */
  double cl_e[BS + 1], cl_m[BS + 1]; int cl_n; double cl_t, cl_lo;  /* cooldown of the Cyclone dummy */
  double bl_e[BS + 1], bl_m[BS + 1]; int bl_n; double bl_t, bl_lo;  /* cooldown of the Charged Blade dummy */
  double nxt[6];
  double mana, mana_time, lm;
  double white, iagi, cyc_mass, ghost_new, ghost_old, sky, sky_until, fury, gathering;
  double rush_until, storm_until, walk_until, cloud_until, shift_until, shift2, shift1;
  double alive, quantile;
  double to_next[NTOR], to_end[NTOR]; int to_k[NTOR], to_n;
  int stacks, resets, charged, run;
  int armed, status, direct, targets;
@INC_ST_FIELDS@
  AP ap;
#if REPORT
  double act_t[MAXA]; int act_id[MAXA]; int nact;
#endif
} St;

double target_hp(double t) {
  double v = 1.0 - t / FIGHT;
  return (0.0 >= v) ? 0.0 : v;
}

double chance01(double v) {
  double m = (1.0 <= v) ? 1.0 : v;
  return (0.0 >= m) ? 0.0 : m;
}

double exec_factor(const Row* r, double t) {
  if (!INC_OFF) return 1.0;  /* Aruzal I052 is an Attack_Increase entry: atk_inc */
  double hp = target_hp(t);
  double f = 1.0;
  for (int i = 0; i < r->nexec; i++)
    if (hp <= r->ex_thr[i]) f *= 1.0 + r->ex_pct[i];
  return f;
}

void add_src(St* s, int id, double amount) {
  ulong bit = 1UL << id;
  if (s->seen & bit) s->src[id] = s->src[id] + amount;
  else { s->seen |= bit; s->ord[s->nord++] = id; s->src[id] = 0.0 + amount; }
}

double armor_mult(double armor) {
  if (armor > 0.0) return 1.0 - (armor * 0.04) / (1.0 + 0.04 * armor);
  if (armor < 0.0) return 2.0 - pow(1.0 - 0.04, -armor);  /* shadow.armor_taken */
  return 1.0;
}

void recover(const Row* r, St* s, double now) {
  if (now > s->mana_time && s->mana < r->mana_max) {
    double v = s->mana + r->mana_regen * (now - s->mana_time);
    s->mana = (v < r->mana_max) ? v : r->mana_max;
  }
  s->mana_time = now;
}

#define CLS_ON_CODE 1
#define CLS_ECHO_DMG(r, s, t, when, w, hit) upheaval_roll(r, s, when, w)
void upheaval_roll(const Row* r, St* s, double now, double count);
@INC_C1@
/* defined after the class hooks (INC_C2) */
void attack_heal(const Row* r, St* s, double now, double dealt);
void taken_event(const Row* r, St* s, double now, double m, double axe);
void inc_ice(const Row* r, St* s, int t, double now, double w, int freeze);
void cast_heal(const Row* r, St* s, double now, double cost);
void inc_cast(const Row* r, St* s, double now, int spell);
void inc_sledge(const Row* r, St* s, int t, double now, double w);
#define WMAST(r, s) (INC_OFF ? (r)->mastery : MAST(r, s))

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
#define SH_ARGS(s, t) (s)->sh_e[t], (s)->sh_m[t], &(s)->sh_n[t], &(s)->sh_t[t], &(s)->sh_lo[t]
#define CL_ARGS(s) (s)->cl_e, (s)->cl_m, &(s)->cl_n, &(s)->cl_t, &(s)->cl_lo
#define BL_ARGS(s) (s)->bl_e, (s)->bl_m, &(s)->bl_n, &(s)->bl_t, &(s)->bl_lo
#define CH_MASS(s, t, now) bmass((s)->ch_e[t], (s)->ch_m[t], (s)->ch_n[t], (s)->ch_t[t], (s)->ch_lo[t], now)

double one(double m) { return (m < 1.0) ? m : 1.0; }
double shredded(const St* s, int t, double now) { return one(bmass(s->sh_e[t], s->sh_m[t], s->sh_n[t], s->sh_t[t], s->sh_lo[t], now)); }

/* Ancient Voodoo Doll: the debuffs on dummy t the kernel tracks (Chill, Shredding Wind) */
double cls_buffs(const Row* r, St* s, int t, double now) { (void)r; return CH_MASS(s, t, now) + shredded(s, t, now); }

/* the armour factor behind item penetration p1 and the type penetration p2 (Voidseeker): m(A - p1) m(A - p2) / m(A) */
double pen_mult(double a, double p1, double p2) {
  double m = armor_mult(a - p1);
  if (p2 != 0.0) m = m / armor_mult(a) * armor_mult(a - p2);
  return m;
}
/* Apocalypse's faerie fires (- 2 / - 4) on armour a */
double apoc_mult(const Row* r, const St* s, double a, double p1, double p2, int t, double now) {
  if (!s->direct || !(r->imask & I_APOC)) return pen_mult(a, p1, p2);
  double w2, w4;
  inc_apoc_w(r, s, t, now, &w2, &w4);
  return (1.0 - w2 - w4) * pen_mult(a, p1, p2) + w2 * pen_mult(a - 2.0, p1, p2) + w4 * pen_mult(a - 4.0, p1, p2);
}
/* Shredding Wind: - 2 */
double taken_of_a(const Row* r, const St* s, double p1, double p2, int t, double now) {
  double m = shredded(s, t, now);
  if (INC_OFF) {  /* armor_taken(15 - p) */
    if (m <= 0.0) return armor_mult(15.0 - p1);
    return (1.0 - m) * armor_mult(15.0 - p1) + m * armor_mult(15.0 - p1 - 2.0);
  }
  if (m <= 0.0) return apoc_mult(r, s, 15.0, p1, p2, t, now);
  return (1.0 - m) * apoc_mult(r, s, 15.0, p1, p2, t, now) + m * apoc_mult(r, s, 13.0, p1, p2, t, now);
}
double taken_of(const Row* r, const St* s, double p1, double p2, int t, double now) { return inc_arm(r, t, taken_of_a(r, s, p1, p2, t, now)); }

void damage_mana(const Row* r, St* s, double count) {
  if (r->damage_mana_pct != 0.0) {
    double v = s->mana + r->damage_mana_pct * r->mana_max * count;
    s->mana = (v < r->mana_max) ? v : r->mana_max;
  }
}
void gain_mana(const Row* r, St* s, double amount) {
  double v = s->mana + amount;
  s->mana = (v < r->mana_max) ? v : r->mana_max;
}

double magic_bonus(const Row* r, St* s, double now) {
  double bonus = 1.0 + r->magic_add;
  if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(now);
  if (r->mask & S_TLUM) bonus += 0.05 + 0.005 * WMAST(r, s);
  return bonus;
}

double typed_bonus(const Row* r, St* s, int kind, double now) {
  if (kind == K_MAGIC) return magic_bonus(r, s, now);
  double bonus = 1.0 + r->phys_add;
  if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(now);
  return bonus;
}

double dcs(const St* s) { return s->white + 2.0 * (double)s->stacks; }  /* DCS_Other_Damage_Sources: Tornado_Stacks */
double crit_chance(const Row* r, St* s, double now) {
  return (r->crit + (SP_COMBAT ? 5.0 + 0.5 * WMAST(r, s) : 0.0)) + ((now < s->walk_until) ? 20.0 : 0.0);
}
double share01(double c) {
  c = (100.0 <= c) ? 100.0 : c;
  return ((0.0 >= c) ? 0.0 : c) / 100.0;
}
/* Wind Walk: the chance above 100% goes into the rating */
double crit_rating(const Row* r, St* s, double now) {
  double over = crit_chance(r, s, now) - 100.0;
  return r->rating + ((now < s->walk_until && over > 0.0) ? over / 100.0 : 0.0);
}
double crit_mult(const Row* r, St* s, double base, double now) {
  double mult = base + crit_rating(r, s, now);
  return 1.0 + share01(crit_chance(r, s, now)) * (mult - 1.0);
}
double attack_speed(const Row* r, St* s, double now) {
  double speed = r->aspd + ap_bonus(&s->ap, now);
  if (now < s->rush_until) speed += 0.15 * (TM(r, T_FLOW) ? 1.75 : 1.0);
  if (TM(r, T_GATHER)) speed += 0.04 * s->gathering;
  if (now < s->shift_until) speed += 0.40 * (s->shift2 + s->shift1);
  speed = (speed > -0.8) ? speed : -0.8;
  return (speed < 4.0) ? speed : 4.0;
}

/* carrionswarm order to the shared dummy with probability p: lost while it cools down */
void cyclone(const Row* r, St* s, double now, double p) {
  (void)r;
  if (p <= 0.0 || now >= FIGHT) return;
  s->cyc_mass += p * (1.0 - one(bmass(s->cl_e, s->cl_m, s->cl_n, s->cl_t, s->cl_lo, now)));
  bmaybe(CL_ARGS(s), now, 1.0, 0.0, p);
}
/* PreDamage_Heroes: every damage of the Windmaster (Upheaval) */
void upheaval_roll(const Row* r, St* s, double now, double count) {
  if (!SP_UPH || now >= FIGHT || count <= 0.0) return;
  cyclone(r, s, now, chance01(count * chance01(0.03 * s->lm)));
  if (s->nxt[B_STORM] > now) {
    s->alive *= 1.0 - chance01(count * chance01(0.035 * s->lm));
    if (s->alive <= s->quantile) { s->nxt[B_STORM] = now; s->resets++; }
  }
}

/* expected damage of one instance of the Windmaster on dummy t, added count times */
double hit(const Row* r, St* s, int name, int kind, double raw, double pot_scale, double now, int t, double count) {
  if (now >= FIGHT || count <= 0.0) return 0.0;
  upheaval_roll(r, s, now, count);
  if (kind == K_ENH) {
    double e = raw * INC_ENH(taken_of(r, s, 0.0, 0.0, t, now));
    add_src(s, name, e * count);
    return e;
  }
  double amount = raw;
  if (kind == K_ATTACK && now < s->walk_until) amount += 30.0 + 4.0 * LEVEL;
  amount += r->potency * pot_scale;
  if (s->direct) amount *= pool_of(r, s, t, now, 15.0 - 2.0 * shredded(s, t, now));
  if (kind == K_MAGIC || kind == K_PHYS) amount *= typed_bonus(r, s, kind, now);
  else if (kind == K_ATTACK) {
    double inc = INC_OFF ? 1.0 + (((r->mask & S_ARUZ) && target_hp(now) <= 0.25) ? 0.18 : 0.0) : 1.0 + atk_inc(r, s, now);
    if (TM(r, T_MISTRAL)) inc += 0.12 * one(CH_MASS(s, t, now));
    amount *= inc;
  }
  if (r->glass) amount *= 1.15;
  if (s->direct) amount *= INC_MALLET(r, kind == K_PLAIN);
  if (kind == K_ATTACK) amount *= crit_mult(r, s, 2.0, now);
  else if (kind == K_MAGIC && r->spell_crit) amount *= crit_mult(r, s, r->spell_mult, now);
  double p2 = INC_OFF ? 0.0 : (kind == K_MAGIC && (r->mask & S_VOID)) ? 2.0 : (kind == K_PHYS && (r->mask & S_ICLV)) ? 3.0 : 0.0;
  double dealt = amount * taken_of(r, s, (kind == K_ATTACK) ? r->armor_pen : 0.0, p2, t, now);
  add_src(s, name, dealt * count);
  damage_mana(r, s, count);
  if (s->direct) {
    inc_bv(s, t, now, count);
    if (kind == K_MAGIC) inc_apoc(r, s, t, now, 1, count);
    if (kind == K_PHYS) inc_apoc(r, s, t, now, 0, count);
    if (s->hp_on) inc_dealt(r, s, now, dealt, count);
  }
  return dealt;
}

/* the item effects of a code attack (Skyslash, Piercing Gust, Hurricane) with probability w on dummy t */
void code_attack(const Row* r, St* s, double now, int t, double w, double dealt) {
  if (!s->direct || w <= 0.0 || now >= FIGHT) return;
  double chance = crit_chance(r, s, now), mult = 2.0 + crit_rating(r, s, now), power = dcs(s);
  { int oc = s->code_at; if (1) s->code_at = 1;
  inc_on_attack(r, s, t, now, w, chance, mult, r->agi, power);
  s->code_at = oc; }
  inc_longbow(r, s, now, t, w, w * share01(chance), power, s->targets);
  inc_code(r, s, t, now, w, chance, mult, dealt * w, 0);
}

/* class effects of an attack that happened with probability w (IsDamageAttack), crit share c; Hurricane's melee type does
 * not start another Cyclone */
void attack_core(const Row* r, St* s, double now, int t, double w, double c, double dealt, int melee) {
  if (TM(r, T_GATHER)) { double v = s->gathering + w; s->gathering = (v < 10.0) ? v : 10.0; }
  if (s->charged) {
    double p = w * chance01(0.15 * ((now < s->rush_until) ? 2.0 : 1.0) * s->lm);
    double cast = p * (1.0 - one(bmass(s->bl_e, s->bl_m, s->bl_n, s->bl_t, s->bl_lo, now)));
    bmaybe(BL_ARGS(s), now, 1.0, 0.0, p);
    int n = (s->targets < 3) ? s->targets : 3;
    for (int j = 0; j < n; j++) hit(r, s, N_CBLADE, K_PLAIN, 0.5 * dealt, 1.0, now, (t + j) % s->targets, cast);
  }
  if (SP_COMBAT) {
    if (!melee) cyclone(r, s, now, w * ((1.0 - c) * chance01(0.30 * s->lm) + c * chance01(0.45 * s->lm)));
    if (s->nxt[B_WALK] > now) { double v = s->nxt[B_WALK] - 0.5 * c * w; s->nxt[B_WALK] = (v > now) ? v : now; }
  }
}
void on_attack(const Row* r, St* s, double now, int t, double w, double c, double dealt, int melee) {
  attack_core(r, s, now, t, w, c, dealt, melee);
  if (s->sky <= 0.0 || now >= s->sky_until) return;
  double p = w * s->sky;  /* Skyslash B03L */
  s->sky -= p;
  double raw = (60.0 + 40.0) + 1.0 * dcs(s);
  if (TM(r, T_SKYFURY)) { raw *= 1.10 + 0.90 * s->fury; s->fury -= p * s->fury; }
  if (SP_STORM) {
    hit(r, s, N_SLASH, K_PHYS, raw * 1.25, 1.0, now, t, p);
    cyclone(r, s, now, p);
  } else {
    double slash = hit(r, s, N_SLASH, K_ATTACK, raw, r->attack_potency, now, t, p);
    attack_core(r, s, now, t, p, share01(crit_chance(r, s, now)), slash, 0);
    code_attack(r, s, now, t, p, slash);
  }
  if (TM(r, T_MISTRAL)) {
    bmaybe(CH_ARGS(s, t), now, 4.0, p, p);
    if (s->direct) inc_ice(r, s, t, now, p, 0);
  }
}

void cyclone_land(const Row* r, St* s, double now, double w) {
  double power = dcs(s);
  double raw = 40.0 + 0.40 * s->iagi + 0.35 * power;
  if (TM(r, T_FURY)) raw *= 1.0 + 0.004 * WMAST(r, s);
  double h = TM(r, T_HURR) ? chance01(0.30 * s->lm) : 0.0;
  for (int t = 0; t < s->targets; t++) {
    hit(r, s, N_CYC, K_PHYS, raw, 1.0, now, t, w * (1.0 - h));
    if (h > 0.0) {
      double dealt = hit(r, s, N_CYCA, K_ATTACK, raw, r->attack_potency, now, t, w * h);
      on_attack(r, s, now, t, w * h, share01(crit_chance(r, s, now)), dealt, 1);
      code_attack(r, s, now, t, w * h, dealt);
    }
    if (TM(r, T_SRAGE)) hit(r, s, N_SRAGE, K_PHYS, 40.0 + 1.40 * power, 1.0, now, t, w * chance01(0.25 * s->lm));
  }
}

void windstorm_tick(const Row* r, St* s, double now) {
  double power = dcs(s);
  double strikes = 1.0 + (TM(r, T_RAGING) ? chance01(0.15 * s->lm) : 0.0);
  double gust = TM(r, T_GUST) ? chance01(0.20 * s->lm) : 0.0;
  double wind = TM(r, T_SHRED) ? chance01(0.25 * s->lm) : 0.0;
  double raw = (3.0 + 7.0 * LEVEL) + 0.60 * s->iagi;
  double mult = 1.0;
  if (SP_STORM) { raw += 0.20 * power; mult *= 1.05 + 0.006 * WMAST(r, s); }
  if (s->targets == 1) mult *= 2.0;
  if (TM(r, T_RAGING)) mult *= 1.12;
  mult *= (1.0 + 0.40 * wind) * 0.5;
  for (int t = 0; t < s->targets; t++) {
    hit(r, s, N_WIND, SP_STORM ? K_PHYS : K_PLAIN, raw * mult, 1.0, now, t, strikes * (1.0 - gust));
    if (gust > 0.0) {
      double dealt = hit(r, s, N_WINDA, K_ATTACK, (raw + 0.20 * power) * mult, r->attack_potency, now, t, strikes * gust);
      double p = chance01(strikes * gust);
      on_attack(r, s, now, t, p, share01(crit_chance(r, s, now)), dealt, 0);
      code_attack(r, s, now, t, p, dealt);
    }
    if (wind > 0.0) {  /* faerie fire on DamageEventTarget: the target of the hit before */
      double p = chance01(strikes * wind);
      bmaybe(SH_ARGS(s, (t - 1 + s->targets) % s->targets), now, 4.0, p, p);
    }
  }
}

void rush_land(const Row* r, St* s, double now) {
  double raw = 75.0 + 1.20 * dcs(s);
  if (SP_STORM) raw *= 1.05 + 0.006 * WMAST(r, s);
  if (r->mask & S_WWALK) raw *= 1.25;
  s->rush_until = now + (TM(r, T_FLOW) ? 6.0 : 4.0);  /* A02L / A0BF B04J */
  for (int t = 0; t < s->targets; t++) {
    hit(r, s, N_RUSH, K_PHYS, raw, 1.0, now, t, 1.0);
    if (TM(r, T_CHILLW)) {  /* a chilled enemy freezes (1.5 s) instead */
      double m = one(CH_MASS(s, t, now));
      bmaybe(CH_ARGS(s, t), now, 3.0, 0.0, 1.0);
      if (s->direct) {
        inc_ice(r, s, t, now, 1.0 - m, 0);
        inc_ice(r, s, t, now, m, 1);
        inc_stun(s, t, now, m);
        inc_sledge(r, s, t, now, m);
      }
    }
  }
}

void illusion(const Row* r, St* s, double count) {
  if (TM(r, T_ILLU)) s->ghost_new += count * chance01(0.50 * s->lm);
}

void hero_attack(const Row* r, St* s, double now) {
  double raw = dcs(s);
  if (now < s->shift_until) raw += 0.40 * s->iagi * (s->shift2 + s->shift1);
  if (s->direct && (r->imask & I_SERA)) raw += 0.01 * s->hp_max;  /* Blade of the Fallen Seraph */
  double scale = INC_AUTO(r);
  double dealt = hit(r, s, N_AUTO, K_ATTACK, raw, r->attack_potency, now, 0, scale);
  on_attack(r, s, now, 0, 1.0, share01(crit_chance(r, s, now)), dealt, 0);
  s->shift1 = s->shift2; s->shift2 = 0.0;
  double chance = crit_chance(r, s, now);
  double c = share01(chance);
  recover(r, s, now);
  double gain = r->attack_mana + r->attack_mana_pct * r->mana_max;
  if (r->attack_mana_crit != 0.0) {
    double c2 = (r->crit_raw < 100.0) ? r->crit_raw : 100.0;
    gain *= 1.0 + c2 / 100.0;
  }
  gain_mana(r, s, gain);
  if (s->direct) {
    double mult = 2.0 + crit_rating(r, s, now);
    if (s->hp_on) attack_heal(r, s, now, dealt * scale * (TM(r, T_WINTER) ? 1.0 + 0.5 * one(CH_MASS(s, 0, now)) : 1.0));
    inc_on_attack(r, s, 0, now, 1.0, chance, mult, r->agi, dcs(s));
    (void)c;  /* melee: no Longbow */
    if (r->imask & I_SERA) {
      if (s->hp_on) hp_add(s, -0.01 * s->hp_max);
      taken_event(r, s, now, 1.0, 0.0);
    }
    /* Frost Orb chills the attacked dummy (4 s), Ice Cleaver's Ice Nova (18% x Luck) every dummy */
    if (r->imask & I_FORB) { bsure(CH_ARGS(s, 0), now, 4.0); inc_ice(r, s, 0, now, 1.0, 0); }
    if (r->imask & I_ICLE) {
      double q = chance01(0.18 * s->lm);
      for (int t = 0; t < s->targets; t++) {
        if (q > 0.0) bmaybe(CH_ARGS(s, t), now, 4.0, q, q);
        inc_ice(r, s, t, now, q, 0);
      }
    }
  }
  if (r->mask & S_ORB)
    for (int t = 0; t < s->targets; t++) hit(r, s, N_SPLASH, K_PLAIN, 20.0 + 0.35 * r->agi, 1.0, now, t, 1.0);
  if (r->mask & S_SULF) {
    if (s->armed) {
      s->armed = 0;
      for (int t = 0; t < s->targets; t++) hit(r, s, N_SULF, K_MAGIC, r->agi, 1.0, now, t, 1.0);
    }
    /* the echo: a copy of the white hit, DAMAGE_TYPE_ENHANCED (no Potency, pool, type or crit) */
    double p = 0.10 * (1.0 + r->luck);
    double echo = hit(r, s, N_ECHO, K_ENH, dcs(s), 0.0, now, 0, p);
    if (s->direct) { inc_bv(s, 0, now, p); inc_echo(r, s, now, chance, 2.0 + crit_rating(r, s, now), echo * p); }
  }
  ap_attack(&s->ap, now, 100.0 * c);
}

/* PreDamage_Heroes / OnDamage_Heroes of the echo and the stab (IsDamageAttack; the echo keeps the hero's siege type and
 * never crits) */
void cls_on_code(const Row* r, St* s, int t, double when, double own, double echo, double stab, double crit, double dealt) {
  (void)own;
  double n = echo + stab;
  if (n > 0.0) on_attack(r, s, when, t, chance01(n), crit * stab / n, dealt / n, 0);
  damage_mana(r, s, echo);
}

int pay(const Row* r, St* s, double cost, double now) {
  recover(r, s, now);
  if (s->mana < cost) return 0;
  s->mana -= cost;
  double back = cost * r->cast_refund + r->cast_refund_flat + r->cast_refund_mastery * WMAST(r, s);
  double v = s->mana + back;
  s->mana = (v < r->mana_max) ? v : r->mana_max;
  return 1;
}

double cooldown_of(double base, const Row* r, double haste, double flat) {
  double v = (base * r->cd_temp - (r->flat_cdr + inc_flat(r, base)) - flat) / (1.0 + haste);
  return (0.5 >= v) ? 0.5 : v;
}
double cast(const Row* r, St* s, int name, double now, double cost) {
#if REPORT
  if (!s->run) {
    if (s->nact < MAXA) { s->act_t[s->nact] = now; s->act_id[s->nact] = name; }
    s->nact++;
  }
#endif
  if (s->direct) inc_cast(r, s, now, name);
  if (s->direct && s->hp_on) { s->tnow = now; cast_heal(r, s, now, cost); dinc_update(r, s); }
  if (r->mask & S_SULF) s->armed = 1;
  return ((name == B_SKY || name == B_CLOUD) ? now : now + (CAST_POINT + CAST_BACKSWING)) + r->cast_lock;
}

/* ---- incoming-layer hooks ---- */
void item_dmg(const Row* r, St* s, int name, double raw, int t, double when, int magical_type, double count) {
  const int na = s->noarm;  /* DAMAGE_TYPE_MAGIC: no armour */
  s->noarm = 0;
  if (count <= 0.0 || when >= FIGHT) return;
  double amount = raw / count + r->potency;
  amount *= pool_of(r, s, t, when, 15.0 - 2.0 * shredded(s, t, when));
  if (magical_type == 1) amount *= magic_bonus(r, s, when);
  else if (magical_type == 2) {
    double bonus = 1.0 + r->phys_add;
    if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(when);
    amount *= bonus;
  }
  if (r->glass) amount *= 1.15;
  if (magical_type == 1 && r->spell_crit) amount *= crit_mult(r, s, r->spell_mult, when);
  double p2 = (magical_type == 1 && (r->mask & S_VOID)) ? 2.0 : (magical_type == 2 && (r->mask & S_ICLV)) ? 3.0 : 0.0;
  double dealt = amount * (na ? 1.0 : taken_of(r, s, 0.0, p2, t, when)) * INC_MALLET(r, magical_type == 0 && INC_HERO_PLAIN(name)) * count;
  if (dealt != 0.0) add_src(s, name, dealt);
  if (INC_PROC_DMG(name)) { inc_bv(s, t, when, count); upheaval_roll(r, s, when, count); }
  damage_mana(r, s, count);
  if (s->hp_on) inc_dealt(r, s, when, dealt / count, count);
}
void cls_chill(const Row* r, St* s, int t, double when, double p) {
  inc_ice(r, s, t, when, p, 0);
  bmaybe(CH_ARGS(s, t), when, 4.0, p, p);
}

void cls_attacked(const Row* r, St* s, int j, double now, double m) { (void)r; (void)s; (void)j; (void)now; (void)m; }
void cls_taken(const Row* r, St* s, double now, double m, double axe) { (void)r; (void)s; (void)now; (void)m; (void)axe; }
/* Wind Shift: two more empowered attacks; Wintergrasp: heal and 5% of max mana */
void cls_evade(const Row* r, St* s, int j, double now, double evaded) {
  (void)j;
  if (evaded <= 0.0) return;
  if (TM(r, T_SHIFT)) {
    double p = one(evaded);
    if (now >= s->shift_until) { s->shift2 = 0.0; s->shift1 = 0.0; }
    s->shift2 = s->shift2 * (1.0 - p) + p;
    s->shift1 = s->shift1 * (1.0 - p);
    s->shift_until = now + 4.0;
  }
  if (TM(r, T_WINTER)) {
    heal_mod(r, s, 25.0 + (0.65 * s->iagi + 1.40 * (double)(int)r->str), evaded, 1, 1, 1);
    recover(r, s, now);
    gain_mana(r, s, 0.05 * r->mana_max * evaded);
  }
}
/* Storm Cloud B010: every attack misses for 0.6 s */
double cls_hit(const Row* r, St* s, double now) { (void)r; return (now < s->cloud_until) ? 0.0 : 1.0; }
/* hooks of the code attacks' item effects (inc_code_flush) */
double cls_dcs(const Row* r, const St* s, double when) { (void)r; (void)when; return dcs(s); }
double cls_enh(const Row* r, St* s, int t, double when) { return INC_ENH(taken_of(r, s, 0.0, 0.0, t, when)); }

double cls_primary(const Row* r) { return r->agi; }
void cls_lifesteal(const Row* r, St* s, double amount) { (void)r; (void)s; (void)amount; }
double cls_heal_flat(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
double cls_heal_mod(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
void cls_own_heal(const Row* r, St* s, double total) { (void)r; (void)s; (void)total; }

@INC_C2@

#if SPEC == 0
#define RUNS 4
#define NQ 10
/* windmaster.QUANTILES: the chance that no reset has come, at which the i-th reset of each run comes */
__constant double QUANT[NQ][RUNS] = {{0.369, 0.028, 0.625, 0.9}, {0.875, 0.625, 0.161, 0.435}, {0.625, 0.82, 0.125, 0.375}, {0.625, 0.375, 0.875, 0.235}, {0.875, 0.375, 0.125, 0.625}, {0.625, 0.875, 0.064, 0.375}, {0.625, 0.875, 0.375, 0.125}, {0.875, 0.125, 0.375, 0.625}, {0.875, 0.625, 0.375, 0.125}, {0.125, 0.375, 0.875, 0.625}};
#else
#define RUNS 1
#endif

/* windmaster._simulate for one policy: storm_first, hold */
void fight_policy(Row* r, St* sp, int storm_first, int hold) {
#define s (*sp)
#if REPORT
  s.nact = 0;
#endif
  s.nord = 0; s.seen = 0UL;
  for (int id = 0; id < 11; id++) { s.seen |= 1UL << id; s.ord[s.nord++] = id; s.src[id] = 0.0; }
  s.status = 0; s.direct = !INC_OFF;
  const int targets = r->targets;
  const double base_cd[6] = {35.0, 12.0, 6.0, 9.0, 12.0, 3.0};
  const double cost[6] = {35.0, 20.0, 10.0, 15.0, 20.0, 0.0};
  const int first[6] = {B_STORM, B_CLOUD, B_WALK, B_TORNADO, B_SKY, B_RUSH}, last[6] = {B_CLOUD, B_WALK, B_TORNADO, B_SKY, B_RUSH, B_STORM};
  const double FAR_AT = FIGHT * 10.0;
  const int use_cloud = TM(r, T_ILLU) || r->cast_lock == 0.0;
  for (int run = 0; run < RUNS && !s.status; run++) {
  s.run = run;
  s.lm = 1.0 + r->luck;
  s.targets = targets;
  s.iagi = (double)(int)r->agi;  /* GetHeroStatBJ */
  s.white = 36.0 + 0.75 * s.iagi + r->damage;
  s.charged = (TM(r, T_CBLADE) || (r->mask & S_SWEAV)) ? 1 : 0;
  for (int t = 0; t < MAXT; t++) {
    s.ch_n[t] = 0; s.ch_t[t] = 0.0; s.ch_lo[t] = INFINITY;
    s.sh_n[t] = 0; s.sh_t[t] = 0.0; s.sh_lo[t] = INFINITY;
  }
  s.cl_n = 0; s.cl_t = 0.0; s.cl_lo = INFINITY; s.bl_n = 0; s.bl_t = 0.0; s.bl_lo = INFINITY;
  s.mana = r->mana_max; s.mana_time = 0.0; s.armed = 0;
  s.cyc_mass = 0.0; s.ghost_new = 0.0; s.ghost_old = 0.0; s.sky = 0.0; s.sky_until = -1.0; s.fury = 0.0; s.stacks = 0;
  s.gathering = 0.0; s.rush_until = -1.0; s.storm_until = -1.0; s.walk_until = -1.0; s.cloud_until = -1.0;
  s.shift_until = -1.0; s.shift2 = 0.0; s.shift1 = 0.0; s.to_n = 0; s.alive = 1.0; s.quantile = 0.0; s.resets = 0;
  ap_init(&s.ap, GM(r, G_FREN) ? frenzy_chance(r->luck) : 0.0, (r->mask & S_SILM) ? SILENT_AS : 0.0,
          (r->mask & S_SILM) ? SILENT_DUR : 0.0);
  inc_init(r, &s, targets, 0, (TM(r, T_SHIFT) || TM(r, T_WINTER)) ? 1 : 0);
  s.bv_g = GM(r, G_BV) ? 1 : 0;
  s.bv_on = INC_BV_ON(r, s.bv_g);
#if INC_OFF
  s.hits_on = 0; s.hp_on = 0;
#endif
  for (int b = 0; b < 6; b++) s.nxt[b] = 0.0;
  double next_attack = 0.0, busy = 0.0, clock = 0.0;
  double flush_at = GRID, tick_at = 0.0, tick_gap = 0.0, rush_at = FAR_AT;
  int hit_j = -1, hit_k = -1;
  int guard = 0;
  if (s.direct) inc_start(r, &s);
  while (1) {
    guard += 1;
    if (guard > 400000) break;
    if (s.status) break;
    if (s.direct) {
      inc_bv_flush(r, &s, r->agi, 0);
      /* Chromatic Hourglass: Q = Skyslash A0KT */
      s.nxt[B_SKY] = inc_hourglass(r, &s, s.last_w, s.nxt[B_SKY], cooldown_of(6.0, r, r->haste, 0.0));
    }
    double free_at = (busy >= clock) ? busy : clock;
    double attack_at = (next_attack >= free_at) ? next_attack : free_at;
    attack_at = (attack_at >= s.storm_until) ? attack_at : s.storm_until;
    double cast_at = FAR_AT;
    int choice = -1;
    for (int q = 0; q < 6; q++) {
      int b = storm_first ? first[q] : last[q];
      if ((b == B_WALK && !SP_COMBAT) || (b == B_STORM && SP_COMBAT) || (b == B_CLOUD && !use_cloud)) continue;
      double ready = (s.nxt[b] >= free_at) ? s.nxt[b] : free_at;
      if (b == B_SKY || b == B_RUSH || (b == B_CLOUD && TM(r, T_ILLU))) ready = (ready >= s.storm_until) ? ready : s.storm_until;
      if (b == B_SKY && s.sky > 0.5) ready = (ready >= s.sky_until) ? ready : s.sky_until;
      if (b == B_STORM) {
        if (s.storm_until > ready) ready = (ready >= s.storm_until - 0.30) ? ready : s.storm_until - 0.30;
        else if (hold && s.sky > 0.5 && s.sky_until > ready) {
          double w = (s.sky_until < attack_at + 0.001) ? s.sky_until : attack_at + 0.001;
          ready = (ready >= w) ? ready : w;
        }
      }
      if (ready < cast_at - 1e-9) { cast_at = ready; choice = b; }
    }
    double bolt_at = FAR_AT;
    int bolt = -1;
    for (int i = 0; i < s.to_n; i++) if (s.to_next[i] < bolt_at) { bolt_at = s.to_next[i]; bolt = i; }
    double tick = (tick_at <= s.storm_until + 1e-9) ? tick_at : FAR_AT;
    double moment = attack_at;
    if (cast_at < moment) moment = cast_at;
    if (bolt_at < moment) moment = bolt_at;
    if (tick < moment) moment = tick;
    if (rush_at < moment) moment = rush_at;
    if (flush_at < moment) moment = flush_at;
    double next_inc = FIGHT;
    if (s.direct && (s.hits_on || s.hp_on)) next_inc = inc_next(&s, targets, &hit_j, &hit_k);
    if (next_inc < moment) {
      if (next_inc >= FIGHT) break;
      s.tnow = next_inc;
      if (s.hp_on) regen_adv(r, &s, next_inc);
      inc_event(r, &s, next_inc, hit_j, hit_k, targets);
      continue;
    }
    if (moment >= FIGHT) break;
    if (s.direct) { s.tnow = moment; if (s.hp_on) regen_adv(r, &s, moment); }
    clock = moment;
    if (moment == tick) {
      tick_at = moment + tick_gap;
      windstorm_tick(r, &s, moment);
      continue;
    }
    if (moment == rush_at) {
      rush_at = FAR_AT;
      rush_land(r, &s, moment);
      continue;
    }
    if (moment == flush_at) {
      double weight = s.cyc_mass, ghosts = s.ghost_old;
      s.cyc_mass = 0.0; s.ghost_old = s.ghost_new; s.ghost_new = 0.0;
      if (weight > 1e-12) cyclone_land(r, &s, moment, weight);
      if (ghosts > 1e-12)  /* the attack of the Illusion on a random enemy */
        for (int t = 0; t < targets; t++)
          hit(r, &s, N_ILLU, K_PHYS, 25.0 + (dcs(&s) + 0.50 * s.iagi), 1.0, moment, t, ghosts / (double)targets);
      flush_at = moment + GRID;
      continue;
    }
    if (bolt >= 0 && moment == bolt_at) {
      int t = s.to_k[bolt] % targets;  /* a random enemy */
      s.to_next[bolt] = moment + (TM(r, T_GTORN) ? 0.50 : 0.75);
      s.to_k[bolt] += 1;
      if (s.to_next[bolt] >= s.to_end[bolt] - 1e-9) {
        s.to_n--;
        for (int i = bolt; i < s.to_n; i++) { s.to_next[i] = s.to_next[i + 1]; s.to_end[i] = s.to_end[i + 1]; s.to_k[i] = s.to_k[i + 1]; }
      }
      s.stacks = (s.stacks < 12) ? s.stacks + 1 : 12;
      hit(r, &s, N_TORN, K_PHYS, 25.0 + (0.30 * s.iagi + 0.10 * dcs(&s)) + (SP_STORM ? 0.20 * dcs(&s) : 0.0), 1.0, moment, t, 1.0);
      if ((r->mask & S_SKYW) && s.nxt[B_SKY] > moment) {
        double v = s.nxt[B_SKY] - 0.30 * chance01(0.50 * s.lm);
        s.nxt[B_SKY] = (v > moment) ? v : moment;
      }
      continue;
    }
    if (choice >= 0 && cast_at <= attack_at) {
      if (!pay(r, &s, cost[choice], moment)) { s.nxt[choice] = moment + 0.25; continue; }
      int instant = choice == B_SKY || choice == B_CLOUD;  /* Absk, AOwk */
      double hit_t = instant ? moment : moment + CAST_POINT;
      busy = cast(r, &s, choice, moment, cost[choice]);
      double haste = r->haste + ((TM(r, T_FLOW) && moment < s.rush_until) ? 0.10 : 0.0);
      double flat = 0.0;
      if (choice == B_TORNADO && TM(r, T_GTORN)) flat = 2.0;
      if (choice == B_RUSH && TM(r, T_EYE)) flat = 1.5;
      s.nxt[choice] = moment + cooldown_of(base_cd[choice], r, haste, flat);
      int in_form = moment < s.storm_until;
      if (TM(r, T_SHIFT) && choice != B_CLOUD) { s.shift_until = hit_t + 4.0; s.shift2 = 1.0; s.shift1 = 0.0; }
      if (choice == B_STORM) {
#if SPEC == 0
        s.quantile = QUANT[s.resets % NQ][run];
        s.alive = 1.0;
#endif
        if (!in_form) {
          double rate = 1.0;
          if (TM(r, T_GUST)) rate += 0.25 * attack_speed(r, &s, moment);
          if (SP_UPH) rate += 0.10 + 0.006 * WMAST(r, &s);
          if (SP_STORM) rate += haste;
          if (r->mask & S_BEADS) rate += 0.20;
          tick_gap = 0.5 / rate;
          tick_at = hit_t + tick_gap;
        }
        s.storm_until = hit_t + (SP_STORM ? 4.0 / (1.0 + haste) : 4.0);
      } else if (choice == B_WALK) {
        s.walk_until = hit_t + 10.0;
      } else if (choice == B_TORNADO) {
        s.fury = 1.0;
        if (s.to_n >= NTOR) { s.status = 5; break; }
        s.to_next[s.to_n] = hit_t; s.to_end[s.to_n] = hit_t + (7.0 + 0.20 * r->potency); s.to_k[s.to_n] = 0; s.to_n++;
      } else if (choice == B_SKY) {
        s.sky = 1.0; s.sky_until = hit_t + 4.0;
      } else if (choice == B_RUSH) {
        rush_at = hit_t + (80.0 / 1200.0 + 0.15);
        busy = (busy >= rush_at) ? busy : rush_at;
        if (SP_STORM) cyclone(r, &s, hit_t, 1.0);
        illusion(r, &s, 1.0);
      } else {
        s.cloud_until = hit_t + 0.6;
      }
      if (!in_form) illusion(r, &s, 1.0);  /* O00Y only */
      next_attack = (next_attack >= busy) ? next_attack : busy;
      continue;
    }
    hero_attack(r, &s, moment);
    if (s.hp_on) dinc_update(r, &s);
    next_attack = moment + 1.60 * ((r->mask & S_GALA) ? 1.20 : 1.0) / (1.0 + attack_speed(r, &s, moment));
  }
  if (s.direct && !s.status) inc_bv_flush(r, &s, r->agi, 1);
#if REPORT
  recover(r, &s, FIGHT);
#endif
  }
  if (RUNS > 1) for (int i = 0; i < s.nord; i++) s.src[s.ord[i]] = s.src[s.ord[i]] / (double)RUNS;
#undef s
}

/* windmaster.POLICIES: storm_first + 2 x hold */
#if SPEC == 0
#define NPOL 3
__constant int POLS[NPOL] = {2, 3, 0};
#elif SPEC == 1
#define NPOL 3
__constant int POLS[NPOL] = {2, 0, 1};
#else
#define NPOL 1
__constant int POLS[NPOL] = {0};
#endif

#if REPORT
double fight(Row* r, int* status, St* keep) {
#else
double fight(Row* r, int* status) {
#endif
  St s;
  double best = 0.0;
  int have = 0;
  for (int p = 0; p < NPOL; p++) {
    if (r->only >= 0 && p != r->only) continue;
    fight_policy(r, &s, POLS[p] % 2, POLS[p] / 2);
    if (s.status) { *status = s.status; return 0.0; }
    double total = 0.0;
    for (int i = 0; i < s.nord; i++) total += s.src[s.ord[i]];
    double dps = total / FIGHT;
    if (!have || dps > best + 1e-9) {
      best = dps; have = 1;
#if REPORT
      *keep = s;
#endif
    }
  }
  if (!have) *status = NOT_PLAYED;
  return best;
}

#define IDX(item, slots, leg, orb, amp) (((((long)(item) * 7 + (slots)) * 2 + (leg)) * 2 + (orb)) * 2 + (amp))

typedef struct {
  __global const long* dp0; __global const long* dp1; long count_without; long total;
  int npieces; __global const int* pkind; __global const int* pamp;
  __global const double* fold; __global const double* uniq; __global const ulong* pmask; __global const int* psrc;
  __global const double* pal; __global const double* base; __global const ulong* pimask; __global const double* pinc;
  int only;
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

/* windmaster.stats_of(build) */
void sheet(Tab* T, Row* r, const int* chosen, uint tmask, uint gmask, const int* pts, int targets, int* group) {
  r->only = T->only;
  int first[6];
  double strength = T->base[1], agility = T->base[2], intel = T->base[0];
  double potency = 0.5 * (double)pts[7];
  double mastery = (double)pts[8];
  double damage = 0.0;
  double crit = (double)pts[6];
  double rating = 0.0, haste = 0.0, aspd = 0.0, magic_add = 0.0, phys_add = 0.0, mana_flat = 0.0, health_flat = INC_ESC_HP(pts);
  double pet_damage = 0.0;
  double armor_pen = 0.0, auto_pct = 1.0, attack_potency = 1.0, spell_mult = 1.50;
  int spell_crit = 0;
  double luck = 0.01 * (double)pts[9];
  haste += 0.01 * (double)pts[3];
  aspd += 0.02 * (double)pts[4];
  damage += 2.0 * (double)pts[5] + LVL_DAMAGE;
  mana_flat += 20.0 * (double)pts[1] + LVL_MANA;
  pet_damage += 0.015 * (double)pts[10];
  ulong mask = 0;
  int n_core = 0, n_sulg = 0, has_shop = 0, has_drop = 0, nexec = 0;
  inc_sheet_init(r); r->heal_power += INC_ESC_HEAL(pts); r->pet_sum = INC_ESC_PET(pts);
  for (int si = 0; si < 6; si++) {
    int p = chosen[si];
    if (p < 0) { first[si] = 0; continue; }
    int f1 = 1;
    for (int j = 0; j < si; j++) if (chosen[j] == p) { f1 = 0; break; }
    first[si] = f1;
    __global const double* f = T->fold + ((long)p * 2 + (f1 ? 0 : 1)) * NF;
    strength = strength + f[2];
    strength = strength + f[3];
    agility = agility + f[4];
    agility = agility + f[5];
    intel = intel + f[0];
    intel = intel + f[1];
    agility = agility + f[6];
    potency += f[7];
    mastery += f[8];
    damage += f[9];
    crit += f[11];
    rating += f[12];
    haste += f[13];
    aspd += f[14];
    ulong m = T->pmask[p];
    mask |= m;
    INC_COPY(r, T, p);
    if (m & S_CORE) n_core++;
    if (m & S_SULG) n_sulg++;
    if (T->psrc[p] == 1) has_shop = 1;
    else if (T->psrc[p] == 2) has_drop = 1;
    if (f1) {
      __global const double* u = T->uniq + (long)p * NU;
      __global const double* a = T->pal + (long)p * NPAL;
      magic_add += a[0];
      phys_add += a[1];
      magic_add += a[2];
      phys_add += a[2];
      if (a[4] == 0.0) { magic_add += a[3]; phys_add += a[3]; }
      armor_pen += u[3];
      if (u[11] != 0.0) spell_crit = 1;
      if (u[12] != 0.0) spell_mult = 1.65;
      /* Aruzal's execute is an Attack_Increase entry (S_ARUZ), not an execute factor */
      auto_pct += u[8];
      if (u[2] != 0.0) attack_potency = 2.0;
      mana_flat += f[10];
      for (int j = 0; j < 4; j++) luck += a[5 + j];
      for (int j = 0; j < 4; j++) health_flat += a[9 + j];
      if (a[13] != 0.0) pet_damage += a[13];
      __global const double* ia = T->pinc + (long)p * NINC;
      INC_FOLD(r, ia);
    }
  }
  r->tmask = tmask; r->gmask = gmask; r->mask = mask;
  *group = (has_shop && has_drop) ? 3 : has_shop ? 1 : has_drop ? 2 : 0;
  if (GM(r, G_FORT)) agility += 4.0 + 2.0 * LEVEL;
  if (TM(r, T_FURY)) mastery += 10.0;
  if (TM(r, T_BLADE)) { armor_pen += 2.0; rating += 0.25; }
  if (!INC_OFF && TM(r, T_WINTER)) r->lifesteal += 0.10;
  if (GM(r, G_SUPR)) mastery += 20.0;
  if (GM(r, G_ANIM)) { crit += 12.0; rating += 0.15; }
  if (GM(r, G_MIND)) haste += 0.07;
  if (GM(r, G_UNSL) && !(mask & S_UNSI)) { magic_add += 0.18; phys_add += 0.18; }
  double agility_speed = 0.004 * agility;
  agility_speed = (1.0 <= agility_speed) ? 1.0 : agility_speed;
  aspd = aspd + agility_speed;
  double flat_cdr = GM(r, G_MIND) ? 0.20 : 0.0;
  if (mask & S_FLSK) flat_cdr += 0.50;
  if (mask & S_I03C) flat_cdr += 0.50;
  if (mask & S_I00L) flat_cdr += 1.50;
  if (mask & S_I00Y) flat_cdr -= 1.00;
  double cd_temp = 1.0;
  if (mask & S_HARN) cd_temp *= 0.92;
  if (mask & S_ATIE) cd_temp *= 0.87;
  cd_temp *= 1.0 + 0.12 * (double)n_core + 0.10 * (double)n_sulg;
  if (GM(r, G_FORTUNE)) luck += 0.15;
  double mana_max = 120.0 + 7.0 * intel + mana_flat;
  double cast_lock = 0.0, regen_rate = 0.0, mp5 = 0.0;
  double keep = 1.0, rflat = 0.0, rmast = 0.0, persec = 0.0, aflat = 0.0, apct = 0.0, dpct = 0.0;
  int acrit = 0;
  for (int si = 0; si < 6; si++) {
    if (!first[si]) continue;
    __global const double* u = T->uniq + (long)chosen[si] * NU;
    cast_lock += u[1];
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
  }
  double stat = (1.20 + 0.10 * intel) * (1.0 + regen_rate);
  stat += mp5 / 5.0;
  stat += persec * mana_max;
  if (GM(r, G_REPL)) stat += 1.50 + 0.0075 * mana_max;
  double hp = (T->base[3] + 15.0 * strength) + health_flat;
  r->str = strength; r->agi = agility; r->intel = intel; r->potency = potency; r->mastery = mastery; r->damage = damage;
  r->crit_raw = crit; r->crit = crit; r->rating = rating; r->haste = haste; r->aspd = aspd;
  r->magic_add = magic_add; r->phys_add = phys_add; r->armor_pen = armor_pen;
  r->auto_pct = auto_pct; r->attack_potency = attack_potency;
  r->spell_crit = spell_crit; r->spell_mult = spell_mult;
  r->cd_temp = cd_temp; r->flat_cdr = flat_cdr; r->luck = luck; r->mana_max = mana_max; r->mana_regen = stat * 0.80;
  r->cast_lock = cast_lock; r->hp = hp;
  r->pet_damage = pet_damage;
  r->summon_crit = (GM(r, G_BEAST) || (mask & S_BEASTI)) ? 25.0 : 0.0;
  r->summon_rating = (mask & S_THORN) ? 0.20 : 0.0;
  r->summon_speed = ((mask & S_PACK) ? 0.25 : 0.0) + ((mask & S_HUNTM) ? 0.15 : 0.0);
  /* incoming layer: armour 0.1 AGI + items; Primalist Ring 0.5% Physical Type per HP regen */
  double regen_stat = inc_sheet_finish(r, hp);
  r->armor_hero = 0.1 * agility + r->item_armor;
  if (!INC_OFF && (r->imask & I_PRIM)) r->phys_add += 0.005 * regen_stat;
  r->cast_refund = 1.0 - keep; r->cast_refund_flat = rflat; r->cast_refund_mastery = rmast;
  r->attack_mana = aflat; r->attack_mana_pct = apct; r->attack_mana_crit = acrit ? 1.0 : 0.0; r->damage_mana_pct = dpct;
  r->nexec = nexec; r->targets = targets;
  r->glass = (GM(r, G_GLASS) || (mask & S_GLAS)) ? 1 : 0;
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
    __global const double* pal, __global const double* base, __global const ulong* pimask, __global const double* pinc

#define TAB_INIT \
  Tab T; T.dp0 = dp0; T.dp1 = dp1; T.count_without = count_without; T.total = total; \
  T.npieces = npieces; T.pkind = pkind; T.pamp = pamp; T.fold = fold; T.uniq = uniq; T.pmask = pmask; T.psrc = psrc; \
  T.pal = pal; T.base = base; T.pimask = pimask; T.pinc = pinc; T.only = -1;

#if !REPORT
__kernel void cls_bare(const long start, const int n, const int targets, TAB_ARGS,
    __global double* out_dps, __global uchar* out_group, __global uchar* out_status, const int only)
{
  int gid = get_global_id(0);
  if (gid >= n) return;
  TAB_INIT
  T.only = only;
  if (only > 0 && out_status[gid]) return;
  int pts[NP];
  for (int j = 0; j < NP; j++) pts[j] = 0;
  int status = 0, group = 0;
  double d = row_value(&T, start + gid, 0u, 0u, pts, targets, &status, &group);
  if (only >= 0) {  /* one policy a launch: the best of those played so far stays */
    if (status == NOT_PLAYED) { if (only > 0) return; status = 0; d = -1.0; }
    else if (only > 0 && !status && !(d > out_dps[gid] + 1e-9)) return;
  }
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
#define NSTAT 22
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
  int status = 0, group = 0, chosen[6];
  double d = 0.0;
  St keep;
  keep.nord = 0; keep.nact = 0; keep.mana = 0.0;
  Row r;
  r.mana_max = 0.0;
  if (!picks_ok(&T, picks, gid, chosen)) status = 1;
  else {
    sheet(&T, &r, chosen, tmasks[gid], gmasks[gid], pts, targets, &group);
    d = fight(&r, &status, &keep);
  }
  out_dps[gid] = d; out_group[gid] = (uchar)group; out_status[gid] = (uchar)status;
  out_nord[gid] = keep.nord;
  for (int i = 0; i < NSRC; i++) {
    out_ord[(long)gid * NSRC + i] = (i < keep.nord) ? keep.ord[i] : -1;
    out_src[(long)gid * NSRC + i] = (i < keep.nord) ? keep.src[keep.ord[i]] : 0.0;
  }
  out_mana[gid] = (status == 0 && r.mana_max > 0.0) ? 100.0 * keep.mana / r.mana_max : 0.0;
  out_nact[gid] = keep.nact;
  for (int i = 0; i < MAXA; i++) {
    out_act_t[(long)gid * MAXA + i] = (i < keep.nact) ? keep.act_t[i] : 0.0;
    out_act_id[(long)gid * MAXA + i] = (i < keep.nact) ? keep.act_id[i] : -1;
  }
  __global double* o = out_stats + (long)gid * NSTAT;
  if (status == 0) {
    o[0] = r.str; o[1] = r.agi; o[2] = r.intel; o[3] = r.damage; o[4] = r.potency; o[5] = r.mastery; o[6] = r.crit;
    o[7] = r.rating; o[8] = r.haste; o[9] = r.aspd; o[10] = r.luck; o[11] = r.magic_add; o[12] = r.phys_add;
    o[13] = r.hp; o[14] = r.mana_max; o[15] = r.mana_regen; o[16] = (r.mask & S_GALA) ? 1.0 : 0.0;
    o[17] = r.cd_temp; o[18] = r.flat_cdr; o[19] = r.armor_pen;
    o[20] = r.pet_damage; o[21] = r.summon_crit;
  }
}
#endif
"""
KERNEL = (KERNEL.replace("@INC_HEAD@", INC.INC_HEAD + "#define NINC %d\n" % INC.NINC + INC.spell_code("windmaster"))
          .replace("@INC_ROW_FIELDS@", INC.INC_ROW_FIELDS).replace("@INC_ST_FIELDS@", INC.INC_ST_FIELDS)
          .replace("@INC_C1@", INC.INC_C1).replace("@INC_C2@", INC.INC_C2))
KERNEL = KERNEL.replace("#pragma OPENCL FP_CONTRACT OFF\n", "#pragma OPENCL FP_CONTRACT OFF\n" + AP.C, 1)

SPECIAL_BITS = {
    "I0BR": 0, "I07O": 1, "I0JO": 2, "I0QT": 3, "tlum": 4, "I0JA": 5, "I096": 6, "I03C": 7, "I00L": 8,
    "I00Y": 9, "I07P": 10, "I048": 11, "I0FW": 12, "I0AV": 13, "I0RH": 14, "I0RI": 15, "I0RJ": 16, "I06B": 17,
    "I0QN": 18, "I052": 19, "I07Y": 20, "I055": 21, "I05W": 22, "I04A": 23, "I0GQ": 24, "I0NL": 25, "I0T2": 26,
    "I0OH": 27, "I0RK": 28,
}
TALENT_BITS = {
    "I0DU": 0, "I0L5": 1, "I09N": 2, "I0L4": 3, "I0L7": 4, "I0JG": 5, "I0L3": 6, "I0L6": 7, "I03S": 8,
    "I0MP": 9, "I0MK": 10, "I0OE": 11, "I0OB": 12, "I0OD": 13, "I0DK": 14, "I0GO": 15, "I03R": 16, "I00M": 17,
    "I0MD": 21, "I0MC": 22,  # pages
}
GLYPH_BITS = {"I0H3": 20, "I0EN": 17, "I0H4": 18, "I0HB": 19, "I0H5": 16, "I0AV": 0, "I0JA": 1, "I07B": 2, "I0EK": 3, "I0HC": 4, "I0OF": 5, "I0EJ": 6, "I0GZ": 7, "I0H0": 8, "I0H6": 9,
              "I0OH": 10}
NO_EFFECT = frozenset()
SPECS = {"upheaval": 0, "storm": 1, "combat": 2}
# every build runs the direct path; -DINC_OFF=1 replays the Part-A fixtures
INCOMING_TALENTS = frozenset()
INCOMING_ITEMS = INC.INCOMING_ITEMS
MODEL_FIX_ITEMS = frozenset({"I07W", "I08P", "I06O", "I041", "I0DC", "ram1", "I0HH", "I09E", "I0HR", "I06K", "I07U",
                             "I07Y", "I055", "lgdh", "I08J", "I0P2", "I0FF", "I0NS", "I0CZ"})
MODEL_FIX_GLYPHS = frozenset({"I0H6"})

# Level-15 Windmaster O00Y (map 2.5.2c), Attribute Bonus A0PW rank 1: + 4 STR, + 4 AGI
LEVEL = 15
BASE_STR = int(13 + (LEVEL - 1) * 1.2) + 4
WHITE_AGI = int(26 + (LEVEL - 1) * 2.6)
BASE_AGI = WHITE_AGI + 4
BASE_INT = int(11 + (LEVEL - 1) * 1.1)
BASE_HP = 250.0
WHITE_BASE = 36.0


def level_stats(LEVEL: int) -> list:
    """[INT, STR, AGI] of the hero's sheet without items at a level."""
    BASE_STR = int(13 + (LEVEL - 1) * 1.2) + 4
    WHITE_AGI = int(26 + (LEVEL - 1) * 2.6)
    BASE_AGI = WHITE_AGI + 4
    BASE_INT = int(11 + (LEVEL - 1) * 1.1)
    return [float(BASE_INT), float(BASE_STR), float(BASE_AGI)]


SWING = 1.60
HERO_CLASS = "Windmaster"
TALENT_NAMES = {
    "I0DU": "Balanced Blade", "I0L5": "Raging Storm", "I09N": "Wind Shift", "I0L4": "Skyfury",
    "I0L7": "Windflow", "I0JG": "Shredding Wind", "I0L3": "Mistral Strikes", "I0L6": "Stormrage",
    "I03S": "Wintergrasp", "I0MP": "Gathering Storm", "I0MK": "Charged Blade", "I0OE": "Chilling Winds",
    "I0OB": "Greater Tornado", "I0OD": "Illusions", "I0DK": "Piercing Gust", "I0GO": "Eye of the Storm",
    "I03R": "Hurricane", "I00M": "Fury of the Storm Peaks",
}
IGNORED_TALENTS = frozenset({"I0MD", "I0MC"})
_HEALTH_LINE = re.compile(r"^\+\s*(\d+)\s+Health\s*$", re.I | re.M)
_PET_LINE = re.compile(r"^\+\s*(\d+)%\s+Pet Damage\s*$", re.I | re.M)
LAYER_SOURCES = ("Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard", "Bloodlord's Regalia",
                 "Ice Cleaver", "Dark Ranger's Longbow", "Saberclaws", "Glyph of Blood Violence", "Sigil of Al'ar",
                 "Black Raven", "Signet of the Swarm", "Signet of the Swarm (DISEASE)", "Crown of the Scourgelord",
                 "Sinister Deathblade")


def windmaster_tables(space, items, sources) -> dict:
    """class_cl.character_tables with the agility primary fold and the class per-piece columns."""
    from sunken_sim import shadow
    from sunken_sim.stacking import stack_fields

    t = C.character_tables(space, items, sources, SPECIAL_BITS, TALENT_BITS, GLYPH_BITS, NO_EFFECT,
                           [*level_stats(C.hero_level()), float(BASE_HP)], "Windmaster")
    pieces = space.pieces
    n = len(pieces)
    fold = t["fold"].reshape(n, 2, C.NF).copy()
    pal = np.zeros((n, NPAL), dtype=np.float64)
    cv = shadow._copy_value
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
            fold[i, state, 13] = cv(code, "haste", item.haste, first) / 100
        lucks = [shadow.item_luck(item)]
        health = [float(int(raw)) for raw in _HEALTH_LINE.findall(item.tip)]
        pal[i] = [
            shadow.MAGICAL_ADDS.get(code, 0.0),
            shadow.PHYSICAL_ADDS.get(code, 0.0),
            item.source_pct / 100.0,
            item.damage_pct / 100.0 - item.source_pct / 100.0,
            1.0 if (code in shadow.MAGICAL_ADDS or code in shadow.PHYSICAL_ADDS) else 0.0,
            *C.pad(lucks, 0.0, "luck", code),
            *C.pad(health, 0.0, "health", code),
            sum(int(raw) / 100.0 for raw in _PET_LINE.findall(item.tip)),
        ]
    t["fold"] = np.ascontiguousarray(fold.reshape(-1))
    t["pal"] = np.ascontiguousarray(pal.reshape(-1))
    t.update(INC.inc_tables(space, items))
    return t


class WindmasterCL(C.ExactCL):
    hero = "windmaster"
    POLICIES = {"upheaval": 3, "storm": 3, "combat": 1}
    PYTHON = False  # sunken_sim.windmaster removed 2026-12-23 (Part A): fixtures + report mode
    KERNEL = KERNEL
    SPECS = SPECS
    TALENT_BITS = TALENT_BITS
    GLYPH_BITS = GLYPH_BITS
    NO_EFFECT = NO_EFFECT
    KEY_FREE = ()  # no timeline cache: every ESC trial is its own fight
    TABLE_KEYS = ("dp0", "dp1", "count_without", "total", "npieces", "pkind", "pamp", "fold", "uniq", "pmask", "psrc",
                  "pal", "base", "pimask", "pinc")
    SCALARS = {"count_without": np.int64, "total": np.int64, "npieces": np.int32}
    TALENT_NAMES = TALENT_NAMES
    STAT_KEYS = ("str", "agi", "int", "damage", "potency", "mastery", "crit", "rating", "haste", "attack_speed", "luck",
                 "magic_add", "phys_add", "hp", "mana_max", "mana_regen", "galactic", "cd_temp", "flat_cdr", "armor_pen",
                 "pet_damage", "summon_crit")
    NSRC, MAXA = 36, 160

    SOURCE_NAMES = ("Автоатака", "Skyslash", "Tornado", "Lightning Rush", "Windstorm", "Windstorm (атаки)", "Cyclone",
                    "Cyclone (атаки)", "Stormrage", "Illusions", "Charged Blade", "Всплеск огня", "Sulfuras",
                    "Sulfuras (удар)", *LAYER_SOURCES) + INC.EX_SOURCES
    ACTION_NAMES = ("Wind Walk", "Tornado", "Skyslash", "Lightning Rush", "Windstorm", "Storm Cloud")

    @staticmethod
    def module():
        raise RuntimeError("windmaster: the Python fight model was removed (2026-12-23)")

    def tables(self, space, items, sources):
        return windmaster_tables(space, items, sources)

    def timeline_key(self, build):
        # windmaster.simulate has no fight cache: every trial is scored on its own points
        from dataclasses import fields

        return tuple((f.name, getattr(build, f.name)) for f in fields(build) if f.name.endswith("_points"))


oracle = C.oracle
parity = C.parity
parity_full = C.parity_full
random_builds = C.random_builds
self_check = C.self_check
