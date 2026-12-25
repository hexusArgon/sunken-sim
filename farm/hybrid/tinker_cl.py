"""Exact float64 OpenCL kernel for Tinker fights (Engineering, Demolitions, Nanotech).

One work-item scores one fight: unrank the six items (or take explicit pieces), fold the sheet like
the removed ``sunken_sim.tinker.stats_of`` (strength primary, typed adds, luck / health / Pet Damage stat lines) and run
``tinker._simulate`` (the 2026-12-23 rework on the map's triggers); Nanotech fights with and without the Exosuit, keeping
the better: goblins with Zap / nanobots / Suicide Goblins, Master Engineer's expected goblins, sentries and their
missiles, Homing Missiles, Ion Grenade, Napalm as a distribution of expiry times, Ledger sums in insertion order.

The Python model was removed on 2026-12-23 after bit-exact parity (2 340 random builds, every item). -DINC_OFF=1 replays
it; the default adds the incoming-hit layer (farm/hybrid/incoming_cl.py) and the item effects. Host side: farm.hybrid.class_cl.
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
/* spec: 0 engineering, 1 demolitions, 2 nanotech */
#ifndef SPEC
#define SPEC 0
#endif
/* REPORT 1: the report kernel also keeps the final fight state (sources in Ledger order, casts, mana) */
#ifndef REPORT
#define REPORT 0
#endif
/* INC_OFF 1: the removed sunken_sim.tinker (no incoming hits, no hero health, no direct path) */
#ifndef INC_OFF
#define INC_OFF 0
#endif
#define MAXA 160
#define SP_ENG (SPEC == 0)
#define SP_DEMO (SPEC == 1)
#define SP_NANO (SPEC == 2)
#define NGOB 48  /* live goblins / nanobots (expected mass for Master Engineer's) */
#define NSEN 3
#define NQ 8     /* missile volleys and grenades in flight */
#define NPS 8    /* Napalm expiry points per target */
#define CLS_SUMMONS 1  /* goblins, nanobots, sentries: Dinokeeper's Warmace, Shugi's Swimsuit */
#define CLS_SUMMON_SRC (1UL<<1 | 1UL<<2 | 1UL<<3 | 1UL<<4 | 1UL<<5 | 1UL<<6 | 1UL<<7 | 1UL<<11 | 1UL<<31 | 1UL<<32)  /* the summons' ledger ids (Dinokeeper's Rod) */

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
#define NSRC 40
#ifndef LEVEL
#define LEVEL 15.0  /* the build option of farm.hybrid.class_cl.level_opts */
#endif
#define CLS_INT_HERO 0  /* Strength hero: the model heal comes from an ally */
#define CLS_AGI_HERO 0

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
#define S_FLAM (1UL<<14)   /* Flammable Rounds I0S3 */
#define S_WELD (1UL<<15)   /* Welding Mask I0S4 */
#define S_BOX (1UL<<16)    /* Box of Harmless Tools I0S5 */
#define S_BELT (1UL<<28)   /* Clockwork Belt I0S6 */
@INC_HEAD@
#define CLS_DCS_ST(r, s, d) do { (s)->power += (d); (s)->mis_raw += 0.20 * (d); } while (0)
#define CLS_CRIT_RAW 1

#define T_BATTERY (1u<<0)
#define T_BOOTS (1u<<1)
#define T_ROCKET (1u<<2)
#define T_ROD (1u<<3)
#define T_LOCK (1u<<4)
#define T_PROD (1u<<5)
#define T_DECON (1u<<6)
#define T_REPEAT (1u<<7)
#define T_REPAIR (1u<<8)
#define T_OILED (1u<<9)
#define T_CORE (1u<<10)
#define T_CLUSTER (1u<<11)
#define T_SHIELD (1u<<12)
#define T_TURRET (1u<<13)
#define T_GAMBLER (1u<<14)
#define T_WRIST (1u<<15)
#define T_DISCH (1u<<16)
#define T_OVER (1u<<17)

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

/* Ledger order: the 13 seeded sources, then first writes */
#define N_AUTO 0
#define N_GOBLIN 1
#define N_ZAP 2
#define N_NANO 3
#define N_SUICIDE 4
#define N_SUIHIT 5
#define N_SENTRY 6
#define N_SMISS 7
#define N_HM 8
#define N_ION 9
#define N_NAPALM 10
#define N_ROD 11
#define N_DISCH 12
#define N_SPLASH 13
#define N_SULF 14
#define N_ECHO 15
#define N_REFL 16
#define N_SUNS 17
#define N_SOD 18
#define N_EVADE 19
#define N_BLOOD 20
#define N_ICE 21
#define N_LBOW 22
#define N_SABER 23
#define N_BV 24
#define N_SIGIL 25
#define N_RAVEN 26
#define N_SWARM 27
#define N_SWARMD 28
#define N_SCOURGE 29
#define N_DBLADE 30
#define N_DINO 31
#define N_SWIM 32

/* damage kinds (PreDamage_Increase / ArmorDamage_Increase) */
#define K_ATTACK 0  /* IsDamageAttack: the auto attack; no damage type */
#define K_PHYS 1    /* Physical Type spell: Homing Missiles, the Suicide Goblin's explosion, Napalm */
#define K_MAGIC 2   /* Magical Type spell (ATTACK_TYPE_NORMAL = Spells) */
#define K_PLAIN 3   /* untyped spell: the Fire Orb splash */
#define K_ENH 4     /* DAMAGE_TYPE_ENHANCED: no armour (INC_OFF: once more) (the Sulfuras echo) */

/* buttons (host ACTION_NAMES) */
#define B_EXO 0
#define B_FACTORY 1
#define B_SENTRY 2
#define B_ION 3
#define B_HM 4
#define B_REINF 5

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
  double st_e[MAXT][BS + 1], st_m[MAXT][BS + 1]; int st_n[MAXT]; double st_t[MAXT], st_lo[MAXT];  /* Zap's stuns */
  double oc_e[BS + 1], oc_m[BS + 1]; int oc_n; double oc_t, oc_lo;  /* Overclocked B00F on the Tinker */
  double np_e[MAXT][NPS + 1], np_m[MAXT][NPS + 1], np_k[MAXT][NPS + 1]; int np_n[MAXT];  /* Napalm B069: mass, stacks */
  double nxt[6];
  double mana, mana_time, lm;
  double power, istr, iint, crit_now, sflat, gob_raw, sen_raw, gob_cap, gob_start, sen_crit, sen_inc, mis_raw, nap_dur;
  double ion_until, stun_until, oc_acc, eng_mass, wrist, fac_at, rf_next, rf_end;
  double g_next[NGOB], g_die[NGOB], g_w[NGOB], g_mana[NGOB], g_mt[NGOB], g_zap[NGOB], g_oc[NGOB]; int g_n;
  double u_next[NSEN], u_die[NSEN], u_oc[NSEN]; int u_n;
  double v_at[NQ], v_c[NQ]; int v_n;   /* missile volleys */
  double i_at[NQ]; int i_n;            /* grenades */
  int exo, fac_left;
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
#define CLS_ECHO_DMG(r, s, t, when, w, hit) engineer(r, s, w, when)
/* Luck_Multiplier: Master Gambler + 2% per second of the fight, up to 30% */
double luck_at(const Row* r, double now) {
  double bonus = r->luck;
  if (TM(r, T_GAMBLER)) {
    double g = 2.0 * (double)(int)now;
    bonus += 0.01 * ((g < 30.0) ? g : 30.0);
  }
  return 1.0 + bonus;
}
/* Master Engineer A0C1: every damage instance of the player (not of nanobots, not DISEASE), 1.5% x Luck a goblin */
void engineer(const Row* r, St* s, double count, double now) {
  if (!SP_NANO && now < FIGHT) s->eng_mass += count * chance01(0.015 * luck_at(r, now));
}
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
#define ST_MASS(s, t, now) bmass((s)->st_e[t], (s)->st_m[t], (s)->st_n[t], (s)->st_t[t], (s)->st_lo[t], now)
#define ST_ARGS(s, t) (s)->st_e[t], (s)->st_m[t], &(s)->st_n[t], &(s)->st_t[t], &(s)->st_lo[t]
#define OC_ARGS(s) (s)->oc_e, (s)->oc_m, &(s)->oc_n, &(s)->oc_t, &(s)->oc_lo
#define CH_MASS(s, t, now) bmass((s)->ch_e[t], (s)->ch_m[t], (s)->ch_n[t], (s)->ch_t[t], (s)->ch_lo[t], now)

double pool_owner(const Row* r, const St* s, double armor) {
  /* DamageIncrease entries read from the owner's items: they count for the summons too (Giantsbane by the
   * target's armour, Crimson Fury / Immortal Gladiator's Mask at <= 40% hero health) */
  double d = 0.0;
  if (!s->direct) return d;
  if (r->imask & I_GIANT) d += (0.03 / 4.0) * armor;
  if (s->hp_on && 100.0 * (s->hp_health / s->hp_max) <= 40.0) {
    if (r->imask & I_CRIM) d += 0.15;
    if (r->imask & I_IGM) d += 0.15;
  }
  return d;
}

/* Napalm on dummy t: the burning probability, *stacks = expected stacks x probability */
double np_live(const St* s, int t, double now, double* stacks) {
  double mass = 0.0, k = 0.0;
  for (int i = 0; i < s->np_n[t]; i++) if (now < s->np_e[t][i]) { mass += s->np_m[t][i]; k += s->np_k[t][i]; }
  *stacks = k;
  return mass;
}
/* with chance p: burning + 1 stack, else 0 stacks; the duration starts again */
void np_apply(St* s, int t, double now, double p) {
  if (p <= 0.0) return;
  double k0, mass = np_live(s, t, now, &k0);
  double *e = s->np_e[t], *m = s->np_m[t], *k = s->np_k[t];
  int c = 0;
  for (int i = 0; i < s->np_n[t]; i++)
    if (now < e[i]) { e[c] = e[i]; m[c] = m[i] * (1.0 - p); k[c] = k[i] * (1.0 - p); c++; }
  double until = now + s->nap_dur;
  if (c > 0 && e[c - 1] == until) { m[c - 1] = m[c - 1] + p; k[c - 1] = k[c - 1] + p * (k0 + mass); }
  else { e[c] = until; m[c] = p; k[c] = p * (k0 + mass); c++; }
  if (c > NPS) {
    int j = 0;
    for (int i = 1; i < c - 1; i++) if (m[i] < m[j]) j = i;
    m[j + 1] = m[j + 1] + m[j];
    k[j + 1] = k[j + 1] + k[j];
    for (int i = j; i < c - 1; i++) { e[i] = e[i + 1]; m[i] = m[i + 1]; k[i] = k[i + 1]; }
    c--;
  }
  s->np_n[t] = c;
}
/* Napalm_Apply on dummy t, weight expected instances */
void burn(const Row* r, St* s, int t, double base, double now, double weight) {
  if (!SP_DEMO || now >= FIGHT) return;
  double p = chance01(base * (TM(r, T_OILED) ? 1.25 : 1.0) * luck_at(r, now));
  while (weight >= 1.0) { np_apply(s, t, now, p); weight -= 1.0; }
  if (weight > 0.0) np_apply(s, t, now, p * weight);
}

/* Ancient Voodoo Doll: the debuffs on dummy t the kernel tracks (Chill, stuns, Ionized, Napalm) */
double cls_buffs(const Row* r, St* s, int t, double now) {
  (void)r;
  double k, n = CH_MASS(s, t, now) + ((now < s->stun_until) ? 1.0 : ST_MASS(s, t, now));
  if (now < s->ion_until) n += 1.0;
  if (SP_DEMO) n += np_live(s, t, now, &k);
  return n;
}

/* the armour factor behind item penetration p1 and the type penetration p2 (Voidseeker, Iron Cleaver): m(A - p1)
 * m(A - p2) / m(A); Apocalypse's faerie fires (- 2 / - 4) on top */
double pen_mult(double a, double p1, double p2) {
  double m = armor_mult(a - p1);
  if (p2 != 0.0) m = m / armor_mult(a) * armor_mult(a - p2);
  return m;
}
double taken_of_a(const Row* r, const St* s, double p1, double p2, int t, double now) {
  const double a = 15.0;
  if (!s->direct || !(r->imask & I_APOC)) return pen_mult(a, p1, p2);
  double w2, w4;
  inc_apoc_w(r, s, t, now, &w2, &w4);
  return (1.0 - w2 - w4) * pen_mult(a, p1, p2) + w2 * pen_mult(a - 2.0, p1, p2) + w4 * pen_mult(a - 4.0, p1, p2);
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

double crit_mult(const Row* r, double mult) {
  double c = (100.0 <= r->crit) ? 100.0 : r->crit;
  c = ((0.0 >= c) ? 0.0 : c) / 100.0;
  return 1.0 + c * (mult - 1.0);
}

/* expected damage of one instance of the Tinker on dummy t, added count times */
double hit(const Row* r, St* s, int name, int kind, double raw, double pot_scale, double now, int t, double count) {
  if (now >= FIGHT || count <= 0.0) return 0.0;
  engineer(r, s, count, now);
  if (kind == K_ENH) {
    double e = raw * INC_ENH(taken_of(r, s, 0.0, 0.0, t, now));
    add_src(s, name, e * count);
    return e;
  }
  double amount = raw + r->potency * pot_scale;
  if (s->direct) amount *= pool_of(r, s, t, now, 15.0);
  if (kind == K_MAGIC || kind == K_PHYS) amount *= typed_bonus(r, s, kind, now);
  else if (kind == K_ATTACK && INC_OFF) amount *= 1.0 + (((r->mask & S_ARUZ) && target_hp(now) <= 0.25) ? 0.18 : 0.0);
  else if (kind == K_ATTACK) amount *= 1.0 + atk_inc(r, s, now);
  if (r->glass) amount *= 1.15;
  if (s->direct) amount *= INC_MALLET(r, kind == K_PLAIN);
  if (kind == K_ATTACK) amount *= crit_mult(r, 2.0 + r->rating);
  else if (kind == K_MAGIC && r->spell_crit) amount *= crit_mult(r, r->spell_mult + r->rating);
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

/* a summon's damage: Potency (Predaplant Thorn x 2 on attacks), Pet Damage (Engineering: + mana / 50 %), the
 * DamageIncrease entries of the owner (inc = the class's own; Clockwork Belt + 0.30 on Ionized), Glass Cannon, mult
 * (n040 x 0.75), the summon crit on attacks. unit: goblin index with mana, else -1; bot: a nanobot (A0BZ: no OnDamage, item
 * or Master Engineer effects) */
void summon_hit(const Row* r, St* s, int name, double raw, double now, int t, int attack, double chance, double inc,
                double mult, double count, int unit, int bot) {
  if (now >= FIGHT || count <= 0.0) return;
  double amount = raw * inc_hive(r, s, now) + r->potency * (attack ? r->attack_potency : 1.0);
  double pet = 1.0 + r->pet_damage + inc_pet_bonus(r, s);
  if (SP_ENG) { recover(r, s, now); pet += s->mana / 50.0 / 100.0; }
  amount *= pet;
  double pool = 1.0 + inc;
  if (r->mask & S_MOTW) pool += 0.18;
  pool += r->x_sum;  /* Progenitor Orb, Void Hunter */
  if (attack) pool += (r->mask & S_REXX) ? 0.50 : 0.0;
  if ((r->mask & S_BELT) && now < s->ion_until) pool += 0.30;
  if (s->direct) pool += pool_owner(r, s, 15.0);
  amount *= pool;
  if (r->glass) amount *= 1.15;
  if (s->direct) amount *= INC_MALLET(r, 0) * inc_x_smul(r, attack);
  amount *= mult;
  if (attack) {
    double c = (100.0 <= chance) ? 100.0 : chance;
    c = ((0.0 >= c) ? 0.0 : c) / 100.0;
    amount *= 1.0 + c * (1.0 + r->summon_rating);
  }
  double dealt = amount * taken_of(r, s, 0.0, 0.0, t, now);
  add_src(s, name, dealt * count);
  if (bot) return;
  engineer(r, s, count, now);
  if (r->mask & S_SKYF) {
    recover(r, s, now);
    gain_mana(r, s, 0.01 * dealt * (1.0 + 0.01 * (r->mana_max / 25.0)) * count);
    if (unit >= 0) {
      double v = s->g_mana[unit] + 0.0015 * r->mana_max;
      s->g_mana[unit] = (v < s->gob_cap) ? v : s->gob_cap;
    }
  }
  if (s->direct) {
    inc_bv_summon(s, t, now, count);
    if (attack) inc_swim(r, s, t, now, count);
  }
}

int missile_kind(const St* s) { return s->exo ? K_MAGIC : K_PHYS; }

/* Rocketpack: each missile hit resets the cooldown with 4% x Luck: the expected remaining cooldown */
void reset_missiles(const Row* r, St* s, double now, double count) {
  if (!TM(r, T_ROCKET) || now >= FIGHT) return;
  double q = chance01(0.04 * luck_at(r, now));
  while (count > 0.0 && s->nxt[B_HM] > now) {
    s->nxt[B_HM] = now + (s->nxt[B_HM] - now) * (1.0 - q * ((count < 1.0) ? count : 1.0));
    count -= 1.0;
  }
}

/* Overclocking of a goblin / sentry: an unbiased dither over all of them; returns the new end of B00F */
double unit_overclock(const Row* r, St* s, double until, double now) {
  if (!TM(r, T_OVER) || until > now) return until;
  s->oc_acc += chance01(((now < s->ion_until) ? 0.30 : 0.20) * luck_at(r, now));
  if (s->oc_acc >= 1.0 - 1e-9) { s->oc_acc -= 1.0; return now + 4.0; }
  return until;
}

void goblin_mana(St* s, int i, double now) {
  if (now > s->g_mt[i]) {
    double v = s->g_mana[i] + 1.0 * (now - s->g_mt[i]);
    s->g_mana[i] = (v < s->gob_cap) ? v : s->gob_cap;
  }
  s->g_mt[i] = now;
}

void spawn_goblin(St* s, double now, double life, double weight) {
  if (s->g_n >= NGOB) { if (!s->status) s->status = 5; return; }
  int i = s->g_n++;
  s->g_next[i] = now + (SP_DEMO ? 1.0 : 0.0); s->g_die[i] = now + life; s->g_w[i] = weight;
  s->g_mana[i] = s->gob_start; s->g_mt[i] = now; s->g_zap[i] = now; s->g_oc[i] = -1.0;
}
void drop_goblin(St* s, int k) {
  s->g_n--;
  for (int i = k; i < s->g_n; i++) {
    s->g_next[i] = s->g_next[i + 1]; s->g_die[i] = s->g_die[i + 1]; s->g_w[i] = s->g_w[i + 1];
    s->g_mana[i] = s->g_mana[i + 1]; s->g_mt[i] = s->g_mt[i + 1]; s->g_zap[i] = s->g_zap[i + 1]; s->g_oc[i] = s->g_oc[i + 1];
  }
}
void drop_sentry(St* s, int k) {
  s->u_n--;
  for (int i = k; i < s->u_n; i++) { s->u_next[i] = s->u_next[i + 1]; s->u_die[i] = s->u_die[i + 1]; s->u_oc[i] = s->u_oc[i + 1]; }
}

/* Mechs_Deaths, Field Repair: 2% of max mana and health (Healing Type) */
void mech_death(const Row* r, St* s, double weight, double now) {
  if (!TM(r, T_REPAIR)) return;
  recover(r, s, now);
  gain_mana(r, s, 0.02 * r->mana_max * weight);
  if (s->hp_on) heal_ht(r, s, 0.02 * s->hp_max * weight, 1);
}

double unit_swing(const Row* r, double base, double oc, double now) {
  return base / (1.0 + (r->summon_speed + ((oc > now) ? 0.50 : 0.0)));
}

void goblin_attack(const Row* r, St* s, int i, double now) {
  double w = s->g_w[i];
  if (SP_DEMO) {
    /* the 1 damage attack of n05R, then its explosion (250: the whole pack) by the hero */
    summon_hit(r, s, N_SUIHIT, 1.0, now, 0, 1, r->summon_crit, 0.0, 1.0, w, -1, 0);
    for (int t = 0; t < s->targets; t++) {
      hit(r, s, N_SUICIDE, K_PHYS, 20.0 + s->power, 1.0, now, t, w);
      burn(r, s, t, 0.50, now, w);
    }
    mech_death(r, s, w, now);
    return;
  }
  goblin_mana(s, i, now);
  s->g_oc[i] = unit_overclock(r, s, s->g_oc[i], now);
  if (SP_NANO) {
    summon_hit(r, s, N_NANO, s->gob_raw, now, 0, 1, r->summon_crit, 0.0, 1.0, w, -1, 1);
    return;
  }
  double mult = TM(r, T_SHIELD) ? 0.75 : 1.0;  /* n040 */
  summon_hit(r, s, N_GOBLIN, s->gob_raw + s->sflat, now, 0, 1, r->summon_crit, 0.0, mult, w, i, 0);
  if (s->g_mana[i] >= 60.0 && s->g_zap[i] <= now) {
    s->g_mana[i] -= 60.0;
    s->g_zap[i] = now + 5.0;
    double zap = (10.0 + 0.10 * r->mana_max) * ((now < s->ion_until) ? 1.30 : 1.0);
    summon_hit(r, s, N_ZAP, zap, now, 0, 0, 0.0, 0.0, mult, w, i, 0);
    if (s->direct) { double p = chance01(0.25 * luck_at(r, now)) * w; bmaybe(ST_ARGS(s, 0), now, 0.5, p, p); inc_stunned(r, s, 0, now, p, 0.0); }
  }
}

/* what an attack of a sentry on dummy t sets off (weight = expected attacks): Napalm, a missile (A08T, 900 per second) */
void sentry_procs(const Row* r, St* s, double now, int t, double weight) {
  double chance = 0.25;
  if (TM(r, T_LOCK)) {
    double c = (100.0 <= s->sen_crit) ? 100.0 : s->sen_crit;
    chance *= 1.0 + 0.50 * (((0.0 >= c) ? 0.0 : c) / 100.0);
  }
  double p = chance01(chance * luck_at(r, now)) * weight;
  double when = now + 400.0 / 900.0;
  if (SP_ENG) summon_hit(r, s, N_SMISS, s->mis_raw, when, t, 0, 0.0, s->sen_inc, 1.0, p, -1, 0);
  else hit(r, s, N_SMISS, missile_kind(s), s->mis_raw, 1.0, when, t, p);
  reset_missiles(r, s, when, p);
  burn(r, s, t, 0.20, when, p);
}

void sentry_attack(const Row* r, St* s, int i, double now) {
  burn(r, s, 0, (r->mask & S_FLAM) ? 0.20 : 0.15, now, 1.0);
  s->u_oc[i] = unit_overclock(r, s, s->u_oc[i], now);
  summon_hit(r, s, N_SENTRY, s->sen_raw + s->sflat, now, 0, 1, s->sen_crit, s->sen_inc, 1.0, 1.0, -1, 0);
  sentry_procs(r, s, now, 0, 1.0);
}

void volley(const Row* r, St* s, double now, double n) {
  double per = n / (double)s->targets;
  for (int t = 0; t < s->targets; t++) {
    hit(r, s, N_HM, missile_kind(s), s->mis_raw, 1.0, now, t, per);
    burn(r, s, t, 0.20, now, per);
  }
  if (!SP_DEMO && s->nxt[B_ION] > now) {  /* Dynamic_CDR: 0.4 s per missile */
    double v = s->nxt[B_ION] - 0.40 * n;
    s->nxt[B_ION] = (v > now) ? v : now;
  }
  reset_missiles(r, s, now, n);
}

void hold_dummy(St* s, int j, double until);

void grenade(const Row* r, St* s, double now) {
  double raw = 60.0 + (1.20 * s->istr + 1.60 * s->iint);
  if (SP_NANO) {
    for (int i = 0; i < s->g_n; i++) { goblin_mana(s, i, now); raw += s->g_mana[i] * s->g_w[i]; s->g_mana[i] = 0.0; }
    raw *= 1.05 + 0.006 * WMAST(r, s);
  }
  if (s->exo) { raw *= 1.0 + 0.004 * s->istr; raw *= 1.0 + 0.002 * s->iint; }
  if (now < s->ion_until) raw *= 1.25;
  for (int t = 0; t < s->targets; t++) hit(r, s, N_ION, K_MAGIC, raw, 1.0, now, t, 1.0);
  s->ion_until = now + 7.0;
  s->stun_until = now + 1.5;
  if (s->direct) for (int t = 0; t < s->targets; t++) { hold_dummy(s, t, s->stun_until); inc_sledge(r, s, t, s->tnow, 1.0); }
}

void napalm_tick(const Row* r, St* s, double now) {
  for (int t = 0; t < s->targets; t++) {
    double k, mass = np_live(s, t, now, &k);
    if (mass > 0.0) {
      double raw = (5.0 + 0.25 * s->power) + (1.0 + 0.04 * s->power) * (k / mass);
      hit(r, s, N_NAPALM, K_PHYS, (raw < 75.0 * LEVEL) ? raw : 75.0 * LEVEL, 1.0, now, t, mass);
    }
  }
}

void lightning_rod(const Row* r, St* s, double now) {
  if (!TM(r, T_ROD)) return;
  double p = chance01(0.30 * luck_at(r, now));
  for (int t = 0; t < s->targets; t++)
    hit(r, s, N_ROD, K_MAGIC, 40.0 + (1.25 * s->istr + 1.25 * s->iint), 1.0, now, t, p);
}

int summons_up(const St* s, double now) { (void)now; return s->g_n > 0 || s->u_n > 0; }

/* PreDamage_Heroes of an attack of the Tinker (weight = expected attacks): Napalm, Wrist Launcher, Overclocking */
void attack_procs(const Row* r, St* s, int t, double now, double weight) {
  burn(r, s, t, 0.35, now, weight);
  if (TM(r, T_WRIST)) s->wrist += 2.0 * chance01(0.33 * luck_at(r, now)) * weight;
  if (TM(r, T_OVER))
    bmaybe(OC_ARGS(s), now, 4.0, 0.0, chance01(((s->exo || now < s->ion_until) ? 0.30 : 0.20) * luck_at(r, now)) * weight);
}

void hero_attack(const Row* r, St* s, double now) {
  attack_procs(r, s, 0, now, 1.0);
  double raw = s->power;
  if (s->direct && (r->imask & I_SERA)) raw += 0.01 * s->hp_max;  /* Blade of the Fallen Seraph */
  double chance = r->crit;
  double scale = INC_AUTO(r);
  double dealt = hit(r, s, N_AUTO, K_ATTACK, raw, r->attack_potency, now, 0, scale);
  recover(r, s, now);
  double gain = r->attack_mana + r->attack_mana_pct * r->mana_max;
  if (r->attack_mana_crit != 0.0) {
    double c2 = (r->crit_raw < 100.0) ? r->crit_raw : 100.0;
    gain *= 1.0 + c2 / 100.0;
  }
  gain_mana(r, s, gain);
  if (s->direct) {
    double mult = 2.0 + r->rating;
    double c = (100.0 <= chance) ? 100.0 : chance;
    c = ((0.0 >= c) ? 0.0 : c) / 100.0;
    if (s->hp_on) attack_heal(r, s, now, dealt * scale);
    inc_on_attack(r, s, 0, now, 1.0, chance, mult, r->str, s->power);
    if (!s->exo) inc_longbow(r, s, now, 0, 1.0, c, s->power, s->targets);  /* ranged */
    if (summons_up(s, now)) inc_dino(r, s, 0, now, 1.0);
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
    for (int t = 0; t < s->targets; t++) hit(r, s, N_SPLASH, K_PLAIN, 20.0 + 0.35 * r->str, 1.0, now, t, 1.0);
  if (r->mask & S_SULF) {
    if (s->armed) {
      s->armed = 0;
      for (int t = 0; t < s->targets; t++) hit(r, s, N_SULF, K_MAGIC, r->str, 1.0, now, t, 1.0);
    }
    /* the echo: a copy of the white hit, DAMAGE_TYPE_ENHANCED (no Potency, pool, type or crit) */
    double p = 0.10 * (1.0 + (luck_at(r, now) - 1.0));
    double echo = hit(r, s, N_ECHO, K_ENH, s->power, 0.0, now, 0, p);
    if (s->direct) { inc_bv(s, 0, now, p); inc_echo(r, s, now, chance, 2.0 + r->rating, echo * p); }
  }
  if (GM(r, G_FREN)) s->ap.p = frenzy_chance(luck_at(r, now) - 1.0);
  ap_attack(&s->ap, now, chance);
}

/* the echo and the stab (IsDamageAttack) */
void cls_on_code(const Row* r, St* s, int t, double when, double own, double echo, double stab, double crit, double dealt) {
  (void)own; (void)crit; (void)dealt;
  if (echo + stab > 0.0) attack_procs(r, s, t, when, echo + stab);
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

double cooldown_of(double base, const Row* r, double flat) {
  double v = (base * r->cd_temp - (r->flat_cdr + inc_flat(r, base)) - flat) / (1.0 + r->haste);
  return (v > 0.5) ? v : 0.5;
}

double cast(const Row* r, St* s, int name, double now, double cost) {
#if REPORT
  if (s->nact < MAXA) { s->act_t[s->nact] = now; s->act_id[s->nact] = name; }
  s->nact++;
#endif
  if (s->direct) inc_cast(r, s, now, name);
  if (s->direct && s->hp_on) { s->tnow = now; cast_heal(r, s, now, cost); dinc_update(r, s); }
  if (r->mask & S_SULF) s->armed = 1;
  return ((name == B_REINF) ? now : now + (CAST_POINT + CAST_BACKSWING)) + r->cast_lock;
}

double attack_interval(const Row* r, St* s, double now) {
  double swing = 2.00 * ((r->mask & S_GALA) ? 1.20 : 1.0);
  if (s->direct && (r->imask & I_BHOWL)) swing *= 1.0 - (1.0 - hero_ratio(s, now)) * 0.30;
  double speed = r->aspd + ap_bonus(&s->ap, now);
  if (TM(r, T_OVER)) speed += 0.50 * bmass(s->oc_e, s->oc_m, s->oc_n, s->oc_t, s->oc_lo, now);
  if (s->direct && (r->imask & I_BMASK)) speed += 0.28 * bm_active(s, now);
  speed = (-0.8 >= speed) ? -0.8 : speed;
  speed = (4.0 <= speed) ? 4.0 : speed;
  return swing / (1.0 + speed);
}

/* the Ion Grenade stun: dummy j does not attack before `until` */
void hold_dummy(St* s, int j, double until) {
  if (!s->hits_on) return;
  int kn = (int)ceil((until - s->db[j]) / 0.5 - 1e-9);
  if (kn >= INC_NG) kn = INC_NG - 1;
  for (int i = 0; i < kn; i++) { s->dm[j][kn] += s->dm[j][i]; s->dm[j][i] = 0.0; }
  dummy_note(s, j);
}

/* ---- incoming-layer hooks ---- */
void item_dmg(const Row* r, St* s, int name, double raw, int t, double when, int magical_type, double count) {
  const int na = s->noarm;  /* DAMAGE_TYPE_MAGIC: no armour */
  s->noarm = 0;
  if (count <= 0.0 || when >= FIGHT) return;
  double amount = raw / count + r->potency;
  amount *= pool_of(r, s, t, when, 15.0);
  if (magical_type == 1) amount *= magic_bonus(r, s, when);
  else if (magical_type == 2) {
    double bonus = 1.0 + r->phys_add;
    if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(when);
    amount *= bonus;
  }
  if (r->glass) amount *= 1.15;
  if (magical_type == 1 && r->spell_crit) amount *= crit_mult(r, r->spell_mult + r->rating);
  double p2 = (magical_type == 1 && (r->mask & S_VOID)) ? 2.0 : (magical_type == 2 && (r->mask & S_ICLV)) ? 3.0 : 0.0;
  double dealt = amount * (na ? 1.0 : taken_of(r, s, 0.0, p2, t, when)) * INC_MALLET(r, magical_type == 0 && INC_HERO_PLAIN(name)) * count;
  if (dealt != 0.0) add_src(s, name, dealt);
  if (INC_PROC_DMG(name)) { inc_bv(s, t, when, count); engineer(r, s, count, when); }
  damage_mana(r, s, count);
  if (s->hp_on) inc_dealt(r, s, when, dealt / count, count);
}
void cls_chill(const Row* r, St* s, int t, double when, double p) {
  inc_ice(r, s, t, when, p, 0);
  bmaybe(CH_ARGS(s, t), when, 4.0, p, p);
}
/* Dinokeeper's Warmace: the summon with the most max life attacks for 1.6 x DCS: a goblin (100 + a quarter of the hero's max
 * life), else a sentry (125) */
void cls_dino(const Row* r, St* s, int t, double when, double w) {
  double raw = 1.6 * s->power + s->sflat;
  if (s->g_n)
    summon_hit(r, s, N_DINO, raw, when, t, 1, r->summon_crit, 0.0, (SP_ENG && TM(r, T_SHIELD)) ? 0.75 : 1.0, w, -1, SP_NANO);
  else if (s->u_n) {
    summon_hit(r, s, N_DINO, raw, when, t, 1, s->sen_crit, s->sen_inc, 1.0, w, -1, 0);
    burn(r, s, t, (r->mask & S_FLAM) ? 0.20 : 0.15, when, w);
    sentry_procs(r, s, when, t, w);
  }
}
void cls_swim(const Row* r, St* s, int t, double when, double w) {
  summon_hit(r, s, N_SWIM, 75.0, when, t, 0, 0.0, 0.0, 1.0, w, -1, 0);
}

void cls_attacked(const Row* r, St* s, int j, double now, double m) { (void)r; (void)s; (void)j; (void)now; (void)m; }
void cls_taken(const Row* r, St* s, double now, double m, double axe) { (void)r; (void)s; (void)now; (void)m; (void)axe; }
void cls_evade(const Row* r, St* s, int j, double now, double evaded) { (void)r; (void)s; (void)j; (void)now; (void)evaded; }
double cls_hit(const Row* r, St* s, double now) { (void)r; (void)s; (void)now; return 1.0; }
/* hooks of the code attacks' item effects (inc_code_flush) */
double cls_dcs(const Row* r, const St* s, double when) { (void)s; (void)when; return s->power; }
double cls_enh(const Row* r, St* s, int t, double when) { return INC_ENH(taken_of(r, s, 0.0, 0.0, t, when)); }

double cls_primary(const Row* r) { return r->str; }
void cls_lifesteal(const Row* r, St* s, double amount) { (void)r; (void)s; (void)amount; }
double cls_heal_flat(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
double cls_heal_mod(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
void cls_own_heal(const Row* r, St* s, double total) { (void)r; (void)s; (void)total; }

@INC_C2@

/* tinker._simulate for one policy */
void fight_policy(Row* r, St* sp, int use_exo) {
#define s (*sp)
#if REPORT
  s.nact = 0;
#endif
  s.nord = 0; s.seen = 0UL;
  for (int id = 0; id < 13; id++) { s.seen |= 1UL << id; s.ord[s.nord++] = id; s.src[id] = 0.0; }
  s.status = 0; s.direct = !INC_OFF;
  s.lm = 1.0 + r->luck;
  const int targets = r->targets;
  s.targets = targets;
  s.istr = (double)(int)r->str; s.iint = (double)(int)r->intel;  /* GetHeroStatBJ */
  s.power = 13.0 + 0.75 * s.istr + r->damage;
  s.sflat = SP_ENG ? 2.0 + 0.30 * r->mastery : 0.0;
  s.gob_raw = 3.0 + (double)(int)(0.18 * s.power);
  s.sen_raw = 15.0 + (double)(int)(0.10 * s.power);
  s.gob_cap = 100.0 + (TM(r, T_BATTERY) ? (double)(int)(0.10 * r->mana_max) : 0.0) + ((r->mask & S_MOTW) ? 40.0 : 0.0);
  s.gob_start = SP_NANO ? 0.0 : (TM(r, T_BATTERY) || (r->mask & S_MOTW)) ? s.gob_cap : 100.0;
  s.sen_crit = r->summon_crit + ((r->mask & S_MOTW) ? 7.0 : 0.0) + (TM(r, T_LOCK) ? 15.0 : 0.0);
  s.sen_inc = TM(r, T_REPEAT) ? 0.10 : 0.0;
  s.mis_raw = 15.0 * 1.0 + (0.20 * s.power + 0.15 * s.istr);
  if (SP_DEMO) s.mis_raw *= 1.10 + 0.01 * r->mastery;
  s.nap_dur = TM(r, T_OILED) ? 8.0 : 5.0;
  const double mis_base = 5.0 + (TM(r, T_CLUSTER) ? 2.0 : 0.0) + ((r->mask & S_BOX) ? 2.0 : 0.0);
  const double mis_cap = (r->mask & S_BOX) ? 15.0 : 13.0;
  const int sen_max = TM(r, T_TURRET) ? 3 : 2;
  for (int t = 0; t < MAXT; t++) {
    s.ch_n[t] = 0; s.ch_t[t] = 0.0; s.ch_lo[t] = INFINITY;
    s.st_n[t] = 0; s.st_t[t] = 0.0; s.st_lo[t] = INFINITY;
    s.np_n[t] = 0;
  }
  s.oc_n = 0; s.oc_t = 0.0; s.oc_lo = INFINITY;
  s.mana = r->mana_max; s.mana_time = 0.0;
  s.armed = 0; s.ion_until = -1.0; s.stun_until = -1.0; s.oc_acc = 0.5; s.eng_mass = 0.0; s.wrist = 0.0;
  s.g_n = 0; s.u_n = 0; s.v_n = 0; s.i_n = 0; s.exo = 0; s.fac_left = 0; s.fac_at = 0.0; s.rf_next = 0.0; s.rf_end = -1.0;
  ap_init(&s.ap, GM(r, G_FREN) ? frenzy_chance(r->luck) : 0.0, (r->mask & S_SILM) ? SILENT_AS : 0.0,
          (r->mask & S_SILM) ? SILENT_DUR : 0.0);
  inc_init(r, &s, targets, 0, 0);
  s.bv_g = GM(r, G_BV) ? 1 : 0;
  s.bv_on = INC_BV_ON(r, s.bv_g);
#if INC_OFF
  s.hits_on = 0; s.hp_on = 0;
#endif
  const double base_cd[6] = {5.0, 21.0, 5.0, 15.0, 4.0, 10.0};
  const double cost[6] = {20.0, 50.0, 15.0, 25.0, 10.0, 25.0};
  const double flat[6] = {0.0, ((r->mask & S_WELD) ? 5.0 : 0.0) + (TM(r, T_PROD) ? 3.0 : 0.0), TM(r, T_TURRET) ? 1.0 : 0.0,
                          TM(r, T_CORE) ? 3.0 : 0.0, 0.0, TM(r, T_REPAIR) ? 2.0 : 0.0};
  const double FAR_AT = FIGHT * 10.0;
  for (int b = 0; b < 6; b++) s.nxt[b] = 0.0;
  double next_attack = 0.0, busy = 0.0, clock = 0.0, tick_at = 1.0;
  int hit_j = -1, hit_k = -1;
  int guard = 0;
  if (s.direct) inc_start(r, &s);
  while (1) {
    guard += 1;
    if (guard > 400000) break;
    if (s.status) break;
    if (s.direct) {
      if (TM(r, T_GAMBLER)) {
        s.lm = luck_at(r, clock);
        if (GM(r, G_FREN)) s.ap.p = frenzy_chance(s.lm - 1.0);
      }
      inc_bv_flush(r, &s, r->str, 0);
      /* Chromatic Hourglass: Q = Homing Missiles A02T */
      s.nxt[B_HM] = inc_hourglass(r, &s, s.last_w, s.nxt[B_HM], cooldown_of(4.0, r, 0.0));
    }
    double attack_at = (next_attack >= busy) ? next_attack : busy;
    attack_at = (attack_at >= clock) ? attack_at : clock;
    double cast_at = FAR_AT;
    int choice = -1;
    for (int b = 0; b < 6; b++) {
      if ((b == B_EXO && (!use_exo || s.exo)) || (b == B_FACTORY && s.fac_left) || (b == B_SENTRY && s.u_n >= sen_max)
          || (b == B_ION && SP_DEMO) || (b == B_REINF && (SP_DEMO || !s.g_n))) continue;
      double ready = s.nxt[b];
      ready = (ready >= busy) ? ready : busy;
      ready = (ready >= clock) ? ready : clock;
      if (ready < cast_at - 1e-9) { cast_at = ready; choice = b; }
    }
    double unit_at = FAR_AT;
    int unit = -1;  /* goblins 0 .., sentries NGOB .. */
    for (int i = 0; i < s.g_n; i++) {
      double at = (s.g_next[i] < s.g_die[i]) ? s.g_next[i] : s.g_die[i];
      if (at < unit_at) { unit_at = at; unit = i; }
    }
    for (int i = 0; i < s.u_n; i++) {
      double at = (s.u_next[i] < s.u_die[i]) ? s.u_next[i] : s.u_die[i];
      if (at < unit_at) { unit_at = at; unit = NGOB + i; }
    }
    double spawn_at = s.fac_left ? s.fac_at : FAR_AT;
    double volley_at = s.v_n ? s.v_at[0] : FAR_AT;
    double grenade_at = s.i_n ? s.i_at[0] : FAR_AT;
    double moment = attack_at;
    if (cast_at < moment) moment = cast_at;
    if (unit_at < moment) moment = unit_at;
    if (spawn_at < moment) moment = spawn_at;
    if (volley_at < moment) moment = volley_at;
    if (grenade_at < moment) moment = grenade_at;
    if (tick_at < moment) moment = tick_at;
    double heal_at = (s.hp_on && s.rf_next <= s.rf_end) ? s.rf_next : FAR_AT;
    if (heal_at < moment) moment = heal_at;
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
    if (s.hp_on && moment == heal_at) {
      /* Reinforce_Periodic: B04T, 4 s: 10 + 15 x rank + 0.3 STR + 5% max mana per second, Exosuit x 1.12 */
      heal_ht(r, &s, (25.0 + (0.30 * s.istr + 0.05 * r->mana_max)) * (s.exo ? 1.12 : 1.0), 1);
      s.rf_next = moment + 1.0;
      dinc_update(r, &s);
      continue;
    }
    if (moment == spawn_at) {
      spawn_goblin(&s, moment, 21.0, 1.0);
      s.fac_left--;
      s.fac_at = moment + 0.45;
      continue;
    }
    if (moment == volley_at) {
      double n = s.v_c[0];
      s.v_n--;
      for (int i = 0; i < s.v_n; i++) { s.v_at[i] = s.v_at[i + 1]; s.v_c[i] = s.v_c[i + 1]; }
      volley(r, &s, moment, n);
      continue;
    }
    if (moment == grenade_at) {
      s.i_n--;
      for (int i = 0; i < s.i_n; i++) s.i_at[i] = s.i_at[i + 1];
      grenade(r, &s, moment);
      continue;
    }
    if (moment == tick_at) {
      /* Napalm every second; the goblins Master Engineer built in the last second */
      napalm_tick(r, &s, moment);
      double live = 0.0;
      for (int i = 0; i < s.g_n; i++) live += s.g_w[i];
      double weight = 18.0 - live;
      if (s.eng_mass < weight) weight = s.eng_mass;
      s.eng_mass = 0.0;
      if (weight > 1e-12) spawn_goblin(&s, moment, 10.5, weight);
      tick_at = moment + 1.0;
      continue;
    }
    if (unit >= 0 && moment == unit_at) {
      if (unit < NGOB) {
        if (s.g_die[unit] <= s.g_next[unit]) {
          double w = s.g_w[unit];
          drop_goblin(&s, unit);
          mech_death(r, &s, w, moment);
        } else {
          goblin_attack(r, &s, unit, moment);
          if (SP_DEMO) drop_goblin(&s, unit);
          else s.g_next[unit] = moment + unit_swing(r, 1.3, s.g_oc[unit], moment);
        }
      } else {
        int i = unit - NGOB;
        if (s.u_die[i] <= s.u_next[i]) { drop_sentry(&s, i); mech_death(r, &s, 1.0, moment); }
        else { sentry_attack(r, &s, i, moment); s.u_next[i] = moment + unit_swing(r, 1.0, s.u_oc[i], moment); }
      }
      continue;
    }
    if (choice >= 0 && cast_at <= attack_at) {
      if (!pay(r, &s, cost[choice], moment)) { s.nxt[choice] = moment + 0.25; continue; }
      double hit_t = moment + CAST_POINT;
      busy = cast(r, &s, choice, moment, cost[choice]);
      s.nxt[choice] = moment + cooldown_of(base_cd[choice], r, flat[choice]);
      if (choice == B_REINF) {  /* Absk: instant, the attack goes on */
        double pct = 0.15 * (TM(r, T_BATTERY) ? 1.50 : 1.0);
        for (int i = 0; i < s.g_n; i++) {
          goblin_mana(&s, i, moment);
          double v = s.g_mana[i] + pct * s.gob_cap;
          s.g_mana[i] = (v < s.gob_cap) ? v : s.gob_cap;
        }
        s.rf_next = moment + 1.0; s.rf_end = moment + 4.0;
        hit_t = moment;
      } else if (choice == B_EXO) {
        s.exo = 1;
        if (TM(r, T_DISCH)) {
          for (int t = 0; t < targets; t++)
            hit(r, &s, N_DISCH, K_MAGIC, (100.0 + 4.0 * s.istr) * (1.0 + 0.01 * s.iint), 1.0, hit_t, t, 1.0);
          s.ion_until = hit_t + 7.0;
        }
      } else if (choice == B_FACTORY) {
        s.fac_at = hit_t + 0.45;
        s.fac_left = TM(r, T_PROD) ? 6 : 5;
      } else if (choice == B_SENTRY) {
        int i = s.u_n++;
        s.u_next[i] = hit_t; s.u_die[i] = hit_t + 20.0; s.u_oc[i] = -1.0;
      } else if (choice == B_ION) {
        if (s.i_n >= NQ) { s.status = 6; break; }
        s.i_at[s.i_n++] = hit_t + (s.exo ? 0.35 : 0.70);
      } else {
        if (s.v_n >= NQ) { s.status = 6; break; }
        double n = mis_base + s.wrist;
        s.wrist = 0.0;
        s.v_at[s.v_n] = hit_t + (TM(r, T_ROCKET) ? 0.6 : 1.0) + (s.exo ? 100.0 / 750.0 : 600.0 / 750.0);
        s.v_c[s.v_n++] = (n < mis_cap) ? n : mis_cap;
      }
      lightning_rod(r, &s, hit_t);
      next_attack = (next_attack >= busy) ? next_attack : busy;
      continue;
    }
    hero_attack(r, &s, moment);
    if (s.hp_on) dinc_update(r, &s);
    next_attack = moment + attack_interval(r, &s, moment);
  }
  if (s.direct && !s.status) inc_bv_flush(r, &s, r->str, 1);
#if REPORT
  recover(r, &s, FIGHT);
#endif
#undef s
}

#if REPORT
double fight(Row* r, int* status, St* keep) {
#else
double fight(Row* r, int* status) {
#endif
  St s;
  double best = 0.0;
  int have = 0;
  for (int p = 0; p < (SP_NANO ? 2 : 1); p++) {
    if (r->only >= 0 && p != r->only) continue;
    fight_policy(r, &s, SP_NANO && p == 0);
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

/* tinker.stats_of(build) */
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
    strength = strength + f[6];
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
  if (GM(r, G_FORT)) strength += 4.0 + 2.0 * LEVEL;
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
  r->summon_crit += inc_x_scrit(r); r->summon_speed += inc_x_sspeed(r);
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
KERNEL = (KERNEL.replace("@INC_HEAD@", INC.INC_HEAD + "#define NINC %d\n" % INC.NINC + INC.spell_code("tinker"))
          .replace("@INC_ROW_FIELDS@", INC.INC_ROW_FIELDS).replace("@INC_ST_FIELDS@", INC.INC_ST_FIELDS)
          .replace("@INC_C1@", INC.INC_C1).replace("@INC_C2@", INC.INC_C2))
KERNEL = KERNEL.replace("#pragma OPENCL FP_CONTRACT OFF\n", "#pragma OPENCL FP_CONTRACT OFF\n" + AP.C, 1)

SPECIAL_BITS = {
    "I0BR": 0, "I07O": 1, "I0JO": 2, "I0QT": 3, "tlum": 4, "I0JA": 5, "I096": 6, "I03C": 7, "I00L": 8,
    "I00Y": 9, "I07P": 10, "I048": 11, "I0FW": 12, "I0AV": 13, "I0S3": 14, "I0S4": 15, "I0S5": 16, "I06B": 17,
    "I0QN": 18, "I052": 19, "I07Y": 20, "I055": 21, "I05W": 22, "I04A": 23, "I0GQ": 24, "I0NL": 25, "I0T2": 26,
    "I0OH": 27, "I0S6": 28,
}
TALENT_BITS = {
    "I0N3": 0, "I0I6": 1, "I0N7": 2, "I0Q5": 3, "I0N8": 4, "I0N9": 5, "I0N6": 6, "I0N2": 7, "I0N4": 8, "I0Q3": 9,
    "I0Q2": 10, "I0EF": 11, "I0N5": 12, "I0Q4": 13, "I0S0": 14, "I0S1": 15, "I0Q1": 16, "I0S2": 17,
    "I0MD": 21, "I0MC": 22,  # pages
}
GLYPH_BITS = {"I0H3": 20, "I0EN": 17, "I0H4": 18, "I0HB": 19, "I0H5": 16, "I0AV": 0, "I0JA": 1, "I07B": 2, "I0EK": 3, "I0HC": 4, "I0OF": 5, "I0EJ": 6, "I0GZ": 7, "I0H0": 8, "I0H6": 9,
              "I0OH": 10}
NO_EFFECT = frozenset()
SPECS = {"engineering": 0, "demolitions": 1, "nanotech": 2}
# every build runs the direct path; -DINC_OFF=1 replays the Part-A fixtures
INCOMING_TALENTS = frozenset()
INCOMING_ITEMS = INC.INCOMING_ITEMS
MODEL_FIX_ITEMS = frozenset({"I07W", "I08P", "I06O", "I041", "I0DC", "ram1", "I0HH", "I09E", "I0HR", "I06K", "I07U",
                             "I07Y", "I055", "lgdh", "I08J", "I0P2", "I0FF", "I0NS", "I0CZ"})
MODEL_FIX_GLYPHS = frozenset({"I0H6"})

# Level-15 Tinker N03Y (map 2.5.2c), Attribute Bonus A0F6 rank 1: + 4 STR, + 4 INT
LEVEL = 15
BASE_STR = int(24 + (LEVEL - 1) * 2.4) + 4
WHITE_AGI = int(10 + (LEVEL - 1) * 1.0)
BASE_AGI = WHITE_AGI
BASE_INT = int(16 + (LEVEL - 1) * 1.6) + 4
BASE_HP = 300.0
WHITE_BASE = 13.0


def level_stats(LEVEL: int) -> list:
    """[INT, STR, AGI] of the hero's sheet without items at a level."""
    BASE_STR = int(24 + (LEVEL - 1) * 2.4) + 4
    WHITE_AGI = int(10 + (LEVEL - 1) * 1.0)
    BASE_AGI = WHITE_AGI
    BASE_INT = int(16 + (LEVEL - 1) * 1.6) + 4
    return [float(BASE_INT), float(BASE_STR), float(BASE_AGI)]


SWING = 2.00
HERO_CLASS = "Tinker"
TALENT_NAMES = {
    "I0N3": "Battery Pack", "I0I6": "Rocket Boots", "I0N7": "Rocketpack", "I0Q5": "Lightning Rod", "I0N8": "Target Locking",
    "I0N9": "Advanced Production", "I0N6": "Nano Deconstruction", "I0N2": "Repeater Cannon", "I0N4": "Field Repair",
    "I0Q3": "Oiled Munition", "I0Q2": "Unstable Core", "I0EF": "Cluster Rockets", "I0N5": "Shieldtronic Gear",
    "I0Q4": "Pocket Turret", "I0S0": "Master Gambler", "I0S1": "Wrist Launcher", "I0Q1": "Electric Discharge",
    "I0S2": "Overclocking",
}
# Nano Deconstruction: a heal on lethal damage (health never falls below 1); Rocket Boots: Potency only while moving
IGNORED_TALENTS = frozenset({"I0N6", "I0I6", "I0MD", "I0MC"})
_HEALTH_LINE = re.compile(r"^\+\s*(\d+)\s+Health\s*$", re.I | re.M)
_PET_LINE = re.compile(r"^\+\s*(\d+)%\s+Pet Damage\s*$", re.I | re.M)
LAYER_SOURCES = ("Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard", "Bloodlord's Regalia",
                 "Ice Cleaver", "Dark Ranger's Longbow", "Saberclaws", "Glyph of Blood Violence", "Sigil of Al'ar",
                 "Black Raven", "Signet of the Swarm", "Signet of the Swarm (DISEASE)", "Crown of the Scourgelord",
                 "Sinister Deathblade", "Dinokeeper's Warmace", "Shugi's Swimsuit")


def tinker_tables(space, items, sources) -> dict:
    """class_cl.character_tables with the strength primary fold and the class per-piece columns."""
    from sunken_sim import shadow
    from sunken_sim.stacking import stack_fields

    t = C.character_tables(space, items, sources, SPECIAL_BITS, TALENT_BITS, GLYPH_BITS, NO_EFFECT,
                           [*level_stats(C.hero_level()), float(BASE_HP)], "Tinker")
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
                prim = bonus["primary"] if (bonus.get("primary") and not item.strength and not item.all_stats) else 0.0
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


class TinkerCL(C.ExactCL):
    hero = "tinker"
    POLICIES = {"engineering": 1, "demolitions": 1, "nanotech": 2}
    PYTHON = False  # sunken_sim.tinker removed 2026-12-23 (Part A): fixtures + report mode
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
    NSRC, MAXA = 40, 160

    SOURCE_NAMES = ("Автоатака", "Гоблины", "Zap", "Наноботы", "Suicide Goblin", "Suicide Goblin (удар)", "Minigun Sentry",
                    "Ракеты турелей", "Homing Missiles", "Ion Grenade", "Napalm", "Lightning Rod", "Electric Discharge",
                    "Всплеск огня", "Sulfuras", "Sulfuras (удар)", *LAYER_SOURCES) + INC.EX_SOURCES
    ACTION_NAMES = ("Exosuit", "Pocket Factory", "Minigun Sentry", "Ion Grenade", "Homing Missiles", "Reinforce")

    @staticmethod
    def module():
        raise RuntimeError("tinker: the Python fight model was removed (2026-12-23)")

    def tables(self, space, items, sources):
        return tinker_tables(space, items, sources)

    def timeline_key(self, build):
        # tinker.simulate has no fight cache: every trial is scored on its own points
        from dataclasses import fields

        return tuple((f.name, getattr(build, f.name)) for f in fields(build) if f.name.endswith("_points"))


oracle = C.oracle
parity = C.parity
parity_full = C.parity_full
random_builds = C.random_builds
self_check = C.self_check
