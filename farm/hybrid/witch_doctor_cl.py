"""Exact float64 OpenCL kernel for Witch Doctor fights (Voodoo, Poison).

One work-item scores one fight: unrank the six items (or take explicit pieces), fold the sheet like
the removed ``sunken_sim.witch_doctor.stats_of`` (intellect primary, typed adds, luck / health / Pet Damage stat lines) and run
its ``_simulate`` (the 2026-12-23 rework on the map's triggers) for each policy of the spec, keeping the best:
Plague Toad, Vile Spiders with Noxious Venom as distributions of expiry times, the Possessed Soul, the Poison Ward with
expected Cobras and Spiders, Poison Dart, Addling Toads, Ledger sums in insertion order.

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
/* spec: 0 voodoo, 1 poison */
#ifndef SPEC
#define SPEC 0
#endif
/* REPORT 1: the report kernel also keeps the final fight state (sources in Ledger order, casts, mana) */
#ifndef REPORT
#define REPORT 0
#endif
/* INC_OFF 1: sunken_sim.witch_doctor (no incoming hits, no hero health, no direct path) */
#ifndef INC_OFF
#define INC_OFF 0
#endif
#define MAXA 160
#define SP_VOODOO (SPEC == 0)
#define SP_POISON (SPEC == 1)
#define NUN 64  /* live Spiders and Cobras (one entry per cast or per second, with its expected mass) */
#define NWARD 32
#define CLS_SUMMONS 1  /* Spiders, Cobras, the Soul, n01F: Dinokeeper's Warmace, Shugi's Swimsuit */
#define CLS_SUMMON_SRC (1UL<<2 | 1UL<<3 | 1UL<<4 | 1UL<<5 | 1UL<<6 | 1UL<<7 | 1UL<<28 | 1UL<<29)  /* the summons' ledger ids (Dinokeeper's Rod) */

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
#define NSRC 37
#ifndef LEVEL
#define LEVEL 15.0  /* the build option of farm.hybrid.class_cl.level_opts */
#endif
#define CLS_INT_HERO 1  /* Intelligence hero: the model heal comes from itself */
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
#define S_WEBM (1UL<<14)   /* Webmaster's Pendant I0RP */
#define S_EREDAR (1UL<<15) /* Severed Eredar Head I0RR */
@INC_HEAD@
#define CLS_DCS_ST(r, s, d) (s)->power += (d)
#define CLS_CRIT_RAW 1

#define T_TIKI (1u<<0)
#define T_HEX (1u<<1)
#define T_WIDOW (1u<<2)
#define T_DART (1u<<3)
#define T_ADDL (1u<<4)
#define T_RAVEN (1u<<5)
#define T_JUNGLE (1u<<6)
#define T_GRAVE (1u<<7)
#define T_RUSH (1u<<8)
#define T_TRIBAL (1u<<9)
#define T_MUTANT (1u<<10)
#define T_UNBOUND (1u<<11)
#define T_TOXIC (1u<<12)
#define T_GRASP (1u<<13)
#define T_BIND (1u<<14)
#define T_TOUCH (1u<<15)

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

/* Ledger order: the 10 seeded sources, then first writes */
#define N_AUTO 0
#define N_TOAD 1
#define N_SPIDER 2
#define N_VENOM 3
#define N_BITE 4
#define N_SOUL 5
#define N_WARD 6
#define N_COBRA 7
#define N_DART 8
#define N_ADDL 9
#define N_SPLASH 10
#define N_SULF 11
#define N_ECHO 12
#define N_REFL 13
#define N_SUNS 14
#define N_SOD 15
#define N_EVADE 16
#define N_BLOOD 17
#define N_ICE 18
#define N_LBOW 19
#define N_SABER 20
#define N_BV 21
#define N_SIGIL 22
#define N_RAVEN 23
#define N_SWARM 24
#define N_SWARMD 25
#define N_SCOURGE 26
#define N_DBLADE 27
#define N_DINO 28
#define N_SWIM 29

/* damage kinds (PreDamage_Increase / ArmorDamage_Increase) */
#define K_ATTACK 0  /* IsDamageAttack: no damage type */
#define K_MAGIC 2   /* Magical Type spell */
#define K_PLAIN 3   /* untyped spell: the Poison Ward's proc, the Fire Orb splash */
#define K_ENH 4     /* DAMAGE_TYPE_ENHANCED: no armour (INC_OFF: once more) (the Sulfuras echo) */

/* buttons (host ACTION_NAMES) */
#define B_WARD 0
#define B_SPIDER 1
#define B_TOAD 2
#define B_SOUL 3
#define B_VOODOO 4
#define SOUL_RAW 110.0  /* the median monster of the map */
#define SOUL_SWING 1.30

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
  double nv_e[MAXT][BS + 1], nv_m[MAXT][BS + 1]; int nv_n[MAXT]; double nv_t[MAXT], nv_lo[MAXT];  /* Noxious Venom B082 */
  double u_next[NUN], u_die[NUN], u_w[NUN], u_raw[NUN], u_mana[NUN], u_ven[NUN]; int u_cobra[NUN], u_n;
  double ward[NWARD]; int w_n;
  double nxt[5];
  double mana, mana_time, lm;
  double power, iint, iagi, pet, soul_until, soul_next, dart_at, addling, spider_mass, cobra_mass, toad_base, toad_mult;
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

#define CLS_ECHO_DMG(r, s, t, when, w, hit) owner_procs(r, s, when, t, w, 0)
void owner_procs(const Row* r, St* s, double now, int t, double count, int unit);
@INC_C1@
/* defined after the class hooks (INC_C2) */
void attack_heal(const Row* r, St* s, double now, double dealt);
void taken_event(const Row* r, St* s, double now, double m, double axe);
void inc_ice(const Row* r, St* s, int t, double now, double w, int freeze);
void cast_heal(const Row* r, St* s, double now, double cost);
void inc_cast(const Row* r, St* s, double now, int spell);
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
#define NV_ARGS(s, t) (s)->nv_e[t], (s)->nv_m[t], &(s)->nv_n[t], &(s)->nv_t[t], &(s)->nv_lo[t]
#define CH_MASS(s, t, now) bmass((s)->ch_e[t], (s)->ch_m[t], (s)->ch_n[t], (s)->ch_t[t], (s)->ch_lo[t], now)

double one(double m) { return (m < 1.0) ? m : 1.0; }
double infected(const St* s, int t, double now) { return one(bmass(s->nv_e[t], s->nv_m[t], s->nv_n[t], s->nv_t[t], s->nv_lo[t], now)); }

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

/* Ancient Voodoo Doll, Hex: the debuffs on dummy t the kernel tracks (Chill, Noxious Venom, Soul Rip, Grasp) */
double cls_buffs(const Row* r, St* s, int t, double now) {
  double souled = (t == 0 && now < s->soul_until) ? 1.0 : 0.0;
  return CH_MASS(s, t, now) + (infected(s, t, now) + souled + (TM(r, T_GRASP) ? 1.0 : 0.0));
}
/* DamageIncrease entries of the target: Hex (4% + 2% per buff), Grasp of the Shadowlands (aura B028) */
double wd_pool(const Row* r, St* s, int t, double now) {
  double value = 0.0;
  double souled = (t == 0 && now < s->soul_until) ? 1.0 : 0.0;
  if (TM(r, T_HEX)) {
    double buffs = infected(s, t, now) + souled + (TM(r, T_GRASP) ? 1.0 : 0.0);
    if (s->direct) {
      buffs += CH_MASS(s, t, now);
      if (r->imask & I_LBOW) buffs += inc_curse_mass(s, t, now);
      if (r->imask & I_APOC) buffs += inc_apoc_mass(s, t, 0, now) + inc_apoc_mass(s, t, 1, now) + inc_apoc_mass(s, t, 2, now);
    }
    value += 0.04 + 0.02 * buffs;
  }
  if (TM(r, T_GRASP)) value += (souled != 0.0) ? 0.12 : 0.07;
  return value;
}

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
double taken_of_a(const Row* r, const St* s, double p1, double p2, int t, double now) {
  if (INC_OFF) return armor_mult(15.0 - p1);
  return apoc_mult(r, s, 15.0, p1, p2, t, now);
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

/* Spirits Unbound: + 15 Mastery at 75% mana */
double mastery_now(const Row* r, St* s) {
  return WMAST(r, s) + ((TM(r, T_UNBOUND) && s->mana >= 0.75 * r->mana_max) ? 15.0 : 0.0);
}
double magic_bonus(const Row* r, St* s, double now) {
  double bonus = 1.0 + r->magic_add;
  if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(now);
  if (r->mask & S_TLUM) bonus += 0.05 + 0.005 * mastery_now(r, s);
  return bonus;
}
double share01(double c) {
  c = (100.0 <= c) ? 100.0 : c;
  return ((0.0 >= c) ? 0.0 : c) / 100.0;
}
double crit_mult(const Row* r, double base) { return 1.0 + share01(r->crit) * (base + r->rating - 1.0); }

/* expected damage of one instance of the Witch Doctor on dummy t, added count times; no class procs (dis = DAMAGE_TYPE_DISEASE:
 * no item penetration, no per-damage item procs) */
double strike(const Row* r, St* s, int name, int kind, double raw, double pot_scale, double now, int t, double count, int chaos,
              int dis) {
  if (now >= FIGHT || count <= 0.0) return 0.0;
  if (kind == K_ENH) {
    double e = raw * INC_ENH(taken_of(r, s, 0.0, 0.0, t, now));
    add_src(s, name, e * count);
    return e;
  }
  double amount = (raw + r->potency * pot_scale) * ((s->direct ? pool_of(r, s, t, now, 15.0) : 1.0) + wd_pool(r, s, t, now));
  if (kind == K_MAGIC) amount *= magic_bonus(r, s, now);
  else if (kind == K_ATTACK && INC_OFF) amount *= 1.0 + (((r->mask & S_ARUZ) && target_hp(now) <= 0.25) ? 0.18 : 0.0);
  else if (kind == K_ATTACK) amount *= 1.0 + atk_inc(r, s, now);
  if (r->glass) amount *= 1.15;
  if (s->direct) amount *= INC_MALLET(r, kind == K_PLAIN);
  if (chaos) amount *= 1.25;
  if (kind == K_ATTACK) amount *= crit_mult(r, 2.0);
  else if (kind == K_MAGIC && r->spell_crit) amount *= crit_mult(r, r->spell_mult);
  double p2 = INC_OFF ? 0.0 : (kind == K_MAGIC && (r->mask & S_VOID)) ? 2.0 : 0.0;
  double dealt = amount * taken_of(r, s, (kind == K_ATTACK && !dis) ? r->armor_pen : 0.0, p2, t, now);
  add_src(s, name, dealt * count);
  damage_mana(r, s, count);
  if (s->direct) {
    if (!dis) inc_bv(s, t, now, count);
    if (kind == K_MAGIC) inc_apoc(r, s, t, now, 1, count);
    if (s->hp_on) inc_dealt(r, s, now, dealt, count);
  }
  return dealt;
}

int wards_live(const St* s, double now) {
  int live = 0;
  for (int i = 0; i < s->w_n; i++) if (s->ward[i] > now) live++;
  return live;
}

/* PreDamage_Heroes: every damage of the player that is not DISEASE; unit 0 the hero, 1 a unit, 2 a Spider or the Soul */
void owner_procs(const Row* r, St* s, double now, int t, double count, int unit) {
  if (now >= FIGHT || count <= 0.0) return;
  if (unit && TM(r, T_ADDL)) s->addling += count * chance01(((unit == 2) ? 0.05 : 0.025) * s->lm);
  if (TM(r, T_DART) && s->dart_at > now) {
    double v = s->dart_at - 0.5 * count * chance01(0.10 * s->lm);
    s->dart_at = (now + 0.01 >= v) ? now + 0.01 : v;
  }
  int live = SP_POISON ? wards_live(s, now) : 0;
  if (live) {
    double cobras = s->cobra_mass;
    for (int i = 0; i < s->u_n; i++) if (s->u_cobra[i] && s->u_die[i] > now) cobras += s->u_w[i];
    double chance = 0.03 * (1.5 - 0.5 * chance01(cobras - 4.0)) * ((unit && TM(r, T_RUSH)) ? 1.3 : 1.0);
    double p = count * (double)live * chance01(chance * s->lm);
    strike(r, s, N_WARD, K_PLAIN, 50.0 + (0.10 * r->mana_max + s->iint), 1.0, now, t, p, 0, 1);
    double bite = chance01((5.0 + 0.40 * mastery_now(r, s)) / 100.0);
    s->spider_mass += p * bite;
    s->cobra_mass += p * (1.0 - bite) * chance01((TM(r, T_TIKI) ? 8.0 : 6.0) - cobras);
  }
}

double hit(const Row* r, St* s, int name, int kind, double raw, double pot_scale, double now, int t, double count) {
  double dealt = strike(r, s, name, kind, raw, pot_scale, now, t, count, 0, 0);
  owner_procs(r, s, now, t, count, 0);
  return dealt;
}

/* damage of a unit of the player: Potency (Predaplant Thorn x 2 on attacks), Pet Damage, the DamageIncrease entries; unit 0 = a
 * toad (1 life: no procs), wild = Mark of the Wild's + 7 crit for units without mana */
void summon_hit(const Row* r, St* s, int name, double raw, double now, int t, double count, int attack, int unit, double inc,
                double mult, double wild) {
  if (now >= FIGHT || count <= 0.0) return;
  double amount = (raw * inc_hive(r, s, now) + r->potency * (attack ? r->attack_potency : 1.0)) * (s->pet + inc_pet_bonus(r, s));
  double total = 1.0 + inc + wd_pool(r, s, t, now);
  if (r->mask & S_MOTW) total += 0.18;
  total += r->x_sum;  /* Progenitor Orb, Void Hunter */
  if (attack) total += (r->mask & S_REXX) ? 0.50 : 0.0;
  if (s->direct) total += pool_owner(r, s, 15.0);
  amount *= total * mult;
  if (r->glass) amount *= 1.15;
  if (s->direct) amount *= INC_MALLET(r, 0) * inc_x_smul(r, attack);
  if (attack) amount *= 1.0 + share01(r->summon_crit + ((r->mask & S_MOTW) ? wild : 0.0)) * (1.0 + r->summon_rating);
  /* Noxious Venom, Toxic Bite: DAMAGE_TYPE_MAGIC */
  double dealt = amount * ((name == N_VENOM || name == N_BITE) ? INC_ENH(taken_of(r, s, 0.0, 0.0, t, now)) : taken_of(r, s, 0.0, 0.0, t, now));
  add_src(s, name, dealt * count);
  if (!unit) return;
  if (r->mask & S_SKYF) {
    recover(r, s, now);
    gain_mana(r, s, 0.01 * dealt * (1.0 + 0.01 * (r->mana_max / 25.0)) * count);
  }
  if (s->direct) {
    inc_bv_summon(s, t, now, count);
    if (attack) inc_swim(r, s, t, now, count);
  }
  owner_procs(r, s, now, t, count, unit);
}

/* Noxious_Venom_Damage: a random unit of VileSpider_Group (the live Spiders and the dummy n01F) deals it */
void noxious(const Row* r, St* s, int name, double now, int t, double count) {
  double live = 0.0;
  for (int i = 0; i < s->u_n; i++) if (!s->u_cobra[i] && s->u_die[i] > now) live += s->u_w[i];
  double part = live / (live + 1.0);
  double raw = 5.0 + s->iagi;
  summon_hit(r, s, name, raw, now, t, count * part, 0, 2, 0.0, 1.0, 0.0);
  summon_hit(r, s, name, raw, now, t, count * (1.0 - part), 0, 1, 0.0, 1.0, 0.0);
}

void spawn_unit(const Row* r, St* s, int cobra, double now, double w) {
  if (s->u_n >= NUN) { if (!s->status) s->status = 5; return; }
  int i = s->u_n++;
  s->u_cobra[i] = cobra; s->u_next[i] = now; s->u_die[i] = now + (cobra ? 20.0 : 12.0); s->u_w[i] = w;
  s->u_raw[i] = cobra ? 4.0 + (double)(int)((TM(r, T_TIKI) ? 0.18 : 0.10) * s->power) + 1.0
                      : 3.0 + (double)(int)(4.0 + 0.20 * s->power) + 1.0;
  s->u_mana[i] = 60.0 + ((r->mask & S_MOTW) ? 40.0 : 0.0); s->u_ven[i] = now;
}
void drop_unit(St* s, int k) {
  s->u_n--;
  for (int i = k; i < s->u_n; i++) {
    s->u_cobra[i] = s->u_cobra[i + 1]; s->u_next[i] = s->u_next[i + 1]; s->u_die[i] = s->u_die[i + 1]; s->u_w[i] = s->u_w[i + 1];
    s->u_raw[i] = s->u_raw[i + 1]; s->u_mana[i] = s->u_mana[i + 1]; s->u_ven[i] = s->u_ven[i + 1];
  }
}

/* Grave Injustice: the remaining cooldowns - 3% per death, - 6% for a Spider or a Soul */
void grave(const Row* r, St* s, double now, double part, double w) {
  if (!TM(r, T_GRAVE)) return;
  double keep = 1.0;
  while (w >= 1.0) { keep *= 1.0 - part; w -= 1.0; }
  keep *= 1.0 - part * w;
  for (int b = 0; b < 5; b++) if (s->nxt[b] > now) s->nxt[b] = now + (s->nxt[b] - now) * keep;
}

/* Tribal Aura B085: + 16% attack speed near a ward */
double warded(const Row* r, const St* s, double now) { return (TM(r, T_TRIBAL) && wards_live(s, now)) ? 0.16 : 0.0; }

/* Noxious Venom A0PL of Spiders: prefers the dummies without it (the least remaining time) */
void cast_venom(St* s, double w, double now) {
  double rest = w;
  while (rest > 1e-12) {
    double q = (rest < 1.0) ? rest : 1.0, low = 0.0;
    int best = 0;
    for (int t = 0; t < s->targets; t++) {
      double left = 0.0;
      for (int k = 0; k < s->nv_n[t]; k++) if (now <= s->nv_e[t][k]) left += s->nv_m[t][k] * (s->nv_e[t][k] - now);
      if (t == 0 || left < low) { best = t; low = left; }
    }
    bmaybe(NV_ARGS(s, best), now, 4.0, q, q);
    rest -= q;
  }
}

/* Poison Dart: a code attack of the Chaos type, DAMAGE_TYPE_DISEASE */
void fire_dart(const Row* r, St* s, double now) {
  double clean = 0.0, none = 1.0, mass[MAXT];
  for (int t = 0; t < s->targets; t++) { mass[t] = infected(s, t, now); clean += 1.0 - mass[t]; none *= mass[t]; }
  for (int t = 0; t < s->targets; t++) {
    double w = none / (double)s->targets;
    if (clean > 1e-12) w += (1.0 - none) * (1.0 - mass[t]) / clean;
    double dealt = strike(r, s, N_DART, K_ATTACK, s->power + 0.75 * s->iagi, r->attack_potency, now, t, w, 1, 1);
    double p = chance01(w);
    bmaybe(NV_ARGS(s, t), now, 4.0, p, p);
    if (s->direct && w > 0.0) {
      double mult = 2.0 + r->rating;
      { int oc = s->code_at; if (1) s->code_at = 1;
      inc_on_attack(r, s, t, now, w, r->crit, mult, r->intel, s->power);
      s->code_at = oc; }
      inc_longbow(r, s, now, t, w, w * share01(r->crit), s->power, s->targets);
      inc_dino(r, s, t, now, w);
      inc_code(r, s, t, now, w, r->crit, mult, dealt * w, 0);
    }
  }
}

void hero_attack(const Row* r, St* s, double now) {
  double chance = r->crit;
  double raw = s->power;
  if (s->direct && (r->imask & I_SERA)) raw += 0.01 * s->hp_max;  /* Blade of the Fallen Seraph */
  double scale = INC_AUTO(r);
  double dealt = hit(r, s, N_AUTO, K_ATTACK, raw, r->attack_potency, now, 0, scale);
  double c = share01(chance);
  recover(r, s, now);
  double gain = r->attack_mana + r->attack_mana_pct * r->mana_max;
  if (r->attack_mana_crit != 0.0) {
    double c2 = (r->crit_raw < 100.0) ? r->crit_raw : 100.0;
    gain *= 1.0 + c2 / 100.0;
  }
  gain_mana(r, s, gain);
  if (s->direct) {
    double mult = 2.0 + r->rating;
    if (s->hp_on) attack_heal(r, s, now, dealt * scale);
    inc_on_attack(r, s, 0, now, 1.0, chance, mult, r->intel, s->power);
    inc_longbow(r, s, now, 0, 1.0, c, s->power, s->targets);  /* ranged */
    inc_dino(r, s, 0, now, 1.0);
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
    for (int t = 0; t < s->targets; t++) hit(r, s, N_SPLASH, K_PLAIN, 20.0 + 0.35 * r->intel, 1.0, now, t, 1.0);
  if (r->mask & S_SULF) {
    if (s->armed) {
      s->armed = 0;
      for (int t = 0; t < s->targets; t++) hit(r, s, N_SULF, K_MAGIC, r->intel, 1.0, now, t, 1.0);
    }
    /* the echo: a copy of the white hit, DAMAGE_TYPE_ENHANCED (no Potency, pool, type or crit) */
    double p = 0.10 * (1.0 + r->luck);
    double echo = hit(r, s, N_ECHO, K_ENH, s->power, 0.0, now, 0, p);
    if (s->direct) { inc_bv(s, 0, now, p); inc_echo(r, s, now, chance, 2.0 + r->rating, echo * p); }
  }
  ap_attack(&s->ap, now, chance);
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
  return ((name == B_TOAD) ? now : now + (CAST_POINT + CAST_BACKSWING)) + r->cast_lock;
}

/* ---- incoming-layer hooks ---- */
void item_dmg(const Row* r, St* s, int name, double raw, int t, double when, int magical_type, double count) {
  const int na = s->noarm;  /* DAMAGE_TYPE_MAGIC: no armour */
  s->noarm = 0;
  if (count <= 0.0 || when >= FIGHT) return;
  double amount = raw / count + r->potency;
  amount *= pool_of(r, s, t, when, 15.0) + wd_pool(r, s, t, when);
  if (magical_type == 1) amount *= magic_bonus(r, s, when);
  else if (magical_type == 2) {
    double bonus = 1.0 + r->phys_add;
    if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(when);
    amount *= bonus;
  }
  if (r->glass) amount *= 1.15;
  if (magical_type == 1 && r->spell_crit) amount *= crit_mult(r, r->spell_mult);
  double p2 = (magical_type == 1 && (r->mask & S_VOID)) ? 2.0 : (magical_type == 2 && (r->mask & S_ICLV)) ? 3.0 : 0.0;
  double dealt = amount * (na ? 1.0 : taken_of(r, s, 0.0, p2, t, when)) * INC_MALLET(r, magical_type == 0 && INC_HERO_PLAIN(name)) * count;
  if (dealt != 0.0) add_src(s, name, dealt);
  if (INC_PROC_DMG(name)) { inc_bv(s, t, when, count); owner_procs(r, s, when, t, count, 0); }
  damage_mana(r, s, count);
  if (s->hp_on) inc_dealt(r, s, when, dealt / count, count);
}
void cls_chill(const Row* r, St* s, int t, double when, double p) {
  inc_ice(r, s, t, when, p, 0);
  bmaybe(CH_ARGS(s, t), when, 4.0, p, p);
}
/* Dinokeeper's Warmace: the summon with the most max life attacks for 1.6 x DCS: the Soul (a monster's life), a Spider (150 +
 * 30%), a Cobra (110), else the dummy n01F (100; it is always in Summons_Group) */
void cls_dino(const Row* r, St* s, int t, double when, double w) {
  int kind = 1;
  double wild = 7.0;
  for (int i = 0; i < s->u_n; i++) if (!s->u_cobra[i]) { kind = 2; wild = 0.0; }
  if (!s->u_n) wild = 0.0;
  int soul = when < s->soul_until;
  if (soul) { kind = 2; wild = 7.0; }
  summon_hit(r, s, N_DINO, 1.6 * s->power, when, t, w, 1, kind, (soul && TM(r, T_BIND) && t == 0) ? 0.20 : 0.0, soul ? 0.50 : 1.0, wild);
}
void cls_swim(const Row* r, St* s, int t, double when, double w) { summon_hit(r, s, N_SWIM, 75.0, when, t, w, 0, 1, 0.0, 1.0, 0.0); }

void cls_attacked(const Row* r, St* s, int j, double now, double m) { (void)r; (void)s; (void)j; (void)now; (void)m; }
void cls_taken(const Row* r, St* s, double now, double m, double axe) { (void)r; (void)s; (void)now; (void)m; (void)axe; }
void cls_evade(const Row* r, St* s, int j, double now, double evaded) { (void)r; (void)s; (void)j; (void)now; (void)evaded; }
double cls_hit(const Row* r, St* s, double now) { (void)r; (void)s; (void)now; return 1.0; }
/* hooks of the code attacks' item effects (inc_code_flush) */
double cls_dcs(const Row* r, const St* s, double when) { (void)s; (void)when; return s->power; }
double cls_enh(const Row* r, St* s, int t, double when) { return INC_ENH(taken_of(r, s, 0.0, 0.0, t, when)); }

double cls_primary(const Row* r) { return r->intel; }
void cls_lifesteal(const Row* r, St* s, double amount) { (void)r; (void)s; (void)amount; }
double cls_heal_flat(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
/* Spiritual Touch: + 12% received, + 20% above 75% mana */
double cls_heal_mod(const Row* r, St* s) { return TM(r, T_TOUCH) ? ((s->mana > 0.75 * r->mana_max) ? 0.20 : 0.12) : 0.0; }
void cls_own_heal(const Row* r, St* s, double total) { (void)r; (void)s; (void)total; }

@INC_C2@

/* witch_doctor._simulate for one policy: use_soul, spider_first */
void fight_policy(Row* r, St* sp, int use_soul, int spider_first, int* same) {
#define s (*sp)
#if REPORT
  s.nact = 0;
#endif
  s.nord = 0; s.seen = 0UL;
  for (int id = 0; id < 10; id++) { s.seen |= 1UL << id; s.ord[s.nord++] = id; s.src[id] = 0.0; }
  s.status = 0; s.direct = !INC_OFF;
  s.lm = 1.0 + r->luck;
  const int targets = r->targets;
  s.targets = targets;
  s.iint = (double)(int)r->intel; s.iagi = (double)(int)r->agi;  /* GetHeroStatBJ */
  s.power = 11.0 + 0.75 * s.iint + r->damage;
  s.pet = 1.0 + r->pet_damage + (TM(r, T_JUNGLE) ? 0.006 * s.iagi : 0.0);
  s.toad_mult = TM(r, T_MUTANT) ? 1.15 : 1.0;
  const double FAR_AT = FIGHT * 10.0;
  for (int t = 0; t < MAXT; t++) {
    s.ch_n[t] = 0; s.ch_t[t] = 0.0; s.ch_lo[t] = INFINITY;
    s.nv_n[t] = 0; s.nv_t[t] = 0.0; s.nv_lo[t] = INFINITY;
  }
  s.u_n = 0; s.w_n = 0; s.mana = r->mana_max; s.mana_time = 0.0; s.armed = 0;
  s.soul_until = -1.0; s.soul_next = 0.0; s.toad_base = 50.0 + 2.0 * s.iint;
  s.dart_at = TM(r, T_DART) ? 1.5 : FAR_AT;
  s.addling = 0.0; s.spider_mass = 0.0; s.cobra_mass = 0.0;
  ap_init(&s.ap, GM(r, G_FREN) ? frenzy_chance(r->luck) : 0.0, (r->mask & S_SILM) ? SILENT_AS : 0.0,
          (r->mask & S_SILM) ? SILENT_DUR : 0.0);
  inc_init(r, &s, targets, 0, 0);
  s.bv_g = GM(r, G_BV) ? 1 : 0;
  s.bv_on = INC_BV_ON(r, s.bv_g);
#if INC_OFF
  s.hits_on = 0; s.hp_on = 0;
#endif
  const double base_cd[5] = {12.0, 12.0, 5.5, 25.0, 12.0};
  const double cost[5] = {30.0, 30.0, 20.0, 40.0, 30.0};
  const int order[5] = {B_WARD, B_VOODOO, spider_first ? B_SPIDER : B_TOAD, spider_first ? B_TOAD : B_SPIDER, B_SOUL};
  for (int b = 0; b < 5; b++) s.nxt[b] = 0.0;
  double next_attack = 0.0, busy = 0.0, clock = 0.0;
  double tick_at = 1.0, flush_at = 1.0, toad_at = FAR_AT;
  int hit_j = -1, hit_k = -1;
  int guard = 0;
  if (s.direct) inc_start(r, &s);
  while (1) {
    guard += 1;
    if (guard > 400000) break;
    if (s.status) break;
    if (s.direct) {
      inc_bv_flush(r, &s, r->intel, 0);
      /* Chromatic Hourglass: Q = Plague Toad A0PK */
      s.nxt[B_TOAD] = inc_hourglass(r, &s, s.last_w, s.nxt[B_TOAD], cooldown_of(5.5, r, 0.0));
    }
    double free_at = (busy >= clock) ? busy : clock;
    double attack_at = (next_attack >= free_at) ? next_attack : free_at;
    double cast_at = FAR_AT;
    int choice = -1;
    double at_b[5] = {FAR_AT, FAR_AT, FAR_AT, FAR_AT, FAR_AT};
    for (int q = 0; q < 5; q++) {
      int b = order[q];
      if ((b == B_WARD && !SP_POISON) || (b == B_SOUL && !use_soul) || (b == B_VOODOO && !(SP_VOODOO && TM(r, T_TRIBAL)))) continue;
      double ready = (s.nxt[b] >= free_at) ? s.nxt[b] : free_at;
      if (ready < cast_at - 1e-9) { cast_at = ready; choice = b; }
      at_b[b] = ready;
    }
    if (*same) {  /* would the other order of toad and spider choose the same? */
      double other_at = FAR_AT;
      int other = -1;
      for (int q = 0; q < 5; q++) {
        int b = order[(q == 2) ? 3 : (q == 3) ? 2 : q];
        if (at_b[b] < other_at - 1e-9) { other_at = at_b[b]; other = b; }
      }
      if (other != choice || other_at != cast_at) *same = 0;
    }
    double unit_at = FAR_AT, venom_at = FAR_AT;
    int unit = -1, caster = -1;
    for (int i = 0; i < s.u_n; i++) {
      double at = (s.u_next[i] < s.u_die[i]) ? s.u_next[i] : s.u_die[i];
      if (at < unit_at) { unit_at = at; unit = i; }
      if (!s.u_cobra[i] && s.u_mana[i] >= 30.0 && s.u_ven[i] < s.u_die[i] && s.u_ven[i] < venom_at) { venom_at = s.u_ven[i]; caster = i; }
    }
    double ward_at = FAR_AT;
    int wi = -1;
    for (int i = 0; i < s.w_n; i++) if (s.ward[i] < ward_at) { ward_at = s.ward[i]; wi = i; }
    double soul_at = FAR_AT;
    if (s.soul_until > 0.0) soul_at = (s.soul_next < s.soul_until) ? s.soul_next : s.soul_until;
    double moment = attack_at;
    if (cast_at < moment) moment = cast_at;
    if (unit_at < moment) moment = unit_at;
    if (venom_at < moment) moment = venom_at;
    if (ward_at < moment) moment = ward_at;
    if (soul_at < moment) moment = soul_at;
    if (toad_at < moment) moment = toad_at;
    if (s.dart_at < moment) moment = s.dart_at;
    if (tick_at < moment) moment = tick_at;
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
    if (moment == ward_at) {
      s.w_n--;
      for (int i = wi; i < s.w_n; i++) s.ward[i] = s.ward[i + 1];
      grave(r, &s, moment, 0.03, 1.0);
      continue;
    }
    if (moment == toad_at) {
      toad_at = FAR_AT;
      for (int t = 0; t < targets; t++)  /* one toad per enemy, each bursts on the whole pack */
        hit(r, &s, N_TOAD, K_MAGIC, s.toad_base * s.toad_mult / (double)targets, 1.0, moment, t, (double)targets);
      continue;
    }
    if (moment == tick_at) {
      tick_at = moment + 1.0;
      double twice = 1.0 + (TM(r, T_WIDOW) ? chance01(0.25 * s.lm) : 0.0);
      for (int t = 0; t < targets; t++) noxious(r, &s, N_VENOM, moment, t, infected(&s, t, moment) * twice);
      continue;
    }
    if (moment == s.dart_at) {
      s.dart_at = moment + 3.0;
      fire_dart(r, &s, moment);
      continue;
    }
    if (moment == flush_at) {
      flush_at = moment + 1.0;
      double toads = s.addling, w = s.spider_mass, c = s.cobra_mass;
      s.addling = 0.0; s.spider_mass = 0.0; s.cobra_mass = 0.0;
      if (w > 1e-12) spawn_unit(r, &s, 0, moment, w);
      if (c > 1e-12) spawn_unit(r, &s, 1, moment, c);
      if (toads > 1e-12)
        for (int t = 0; t < targets; t++)
          summon_hit(r, &s, N_ADDL, s.toad_base * s.toad_mult, moment, t, toads, 0, 0, 0.0, 1.0, 0.0);
      continue;
    }
    if (caster >= 0 && moment == venom_at) {
      s.u_mana[caster] -= 30.0;
      s.u_ven[caster] = moment + 2.0;
      double v = moment + CAST_POINT;
      s.u_next[caster] = (s.u_next[caster] >= v) ? s.u_next[caster] : v;
      cast_venom(&s, s.u_w[caster], moment);
      continue;
    }
    if (moment == soul_at) {
      if (s.soul_until <= s.soul_next) {
        s.soul_until = -1.0;
        grave(r, &s, moment, 0.06, 1.0);
      } else {
        summon_hit(r, &s, N_SOUL, SOUL_RAW, moment, 0, 1.0, 1, 2, TM(r, T_BIND) ? 0.20 : 0.0, 0.50, 7.0);
        double speed = r->summon_speed + warded(r, &s, moment) + (TM(r, T_RAVEN) ? 0.50 : 0.0);
        s.soul_next = moment + SOUL_SWING / (1.0 + speed);
      }
      continue;
    }
    if (unit >= 0 && moment == unit_at) {
      double w = s.u_w[unit];
      int cobra = s.u_cobra[unit];
      if (s.u_die[unit] <= s.u_next[unit]) {
        drop_unit(&s, unit);
        grave(r, &s, moment, cobra ? 0.03 : 0.06, w);
        continue;
      }
      if (!cobra) {
        summon_hit(r, &s, N_SPIDER, s.u_raw[unit], moment, 0, w, 1, 2, 0.0, 1.0, 0.0);
        if (TM(r, T_TOXIC)) {
          double top = 60.0 + ((r->mask & S_MOTW) ? 40.0 : 0.0), v = s.u_mana[unit] + 3.0;
          s.u_mana[unit] = (v < top) ? v : top;
          noxious(r, &s, N_BITE, moment, 0, w * infected(&s, 0, moment));
        }
      } else {
        summon_hit(r, &s, N_COBRA, s.u_raw[unit], moment, 0, w, 1, 1, 0.0, TM(r, T_TIKI) ? 1.25 : 1.0, 7.0);
      }
      s.u_next[unit] = moment + 1.5 / (1.0 + (r->summon_speed + warded(r, &s, moment)));
      continue;
    }
    if (choice >= 0 && cast_at <= attack_at) {
      if (!pay(r, &s, cost[choice], moment)) { s.nxt[choice] = moment + 0.25; continue; }
      double hit_t = (choice == B_TOAD) ? moment : moment + CAST_POINT;  /* A0PK: AOwk, instant */
      busy = cast(r, &s, choice, moment, cost[choice]);
      s.nxt[choice] = moment + cooldown_of(base_cd[choice], r, (choice == B_SOUL && (r->mask & S_EREDAR)) ? 6.0 : 0.0);
      if (choice == B_TOAD) {
        s.toad_base = 20.0 + 60.0 + 1.65 * s.iint;
        toad_at = hit_t + 0.5;
      } else if (choice == B_SPIDER) {
        spawn_unit(r, &s, 0, hit_t, (r->mask & S_WEBM) ? 3.0 : 2.0);
      } else if (choice == B_SOUL) {
        s.soul_next = hit_t; s.soul_until = hit_t + 12.0 + (TM(r, T_BIND) ? 4.0 : 0.0);
      } else {
        if (s.w_n >= NWARD) { s.status = 5; break; }
        s.ward[s.w_n++] = hit_t + 12.0;
      }
      next_attack = (next_attack >= busy) ? next_attack : busy;
      continue;
    }
    hero_attack(r, &s, moment);
    if (s.hp_on) dinc_update(r, &s);
    double speed = r->aspd + ap_bonus(&s.ap, moment) + warded(r, &s, moment);
    speed = (speed > -0.8) ? speed : -0.8;
    speed = (speed < 4.0) ? speed : 4.0;
    next_attack = moment + 2.0 * ((r->mask & S_GALA) ? 1.20 : 1.0) / (1.0 + speed);
  }
  if (s.direct && !s.status) inc_bv_flush(r, &s, r->intel, 1);
#if REPORT
  recover(r, &s, FIGHT);
#endif
#undef s
}

/* witch_doctor.POLICIES: use_soul + 2 x spider_first */
#if SPEC == 0
#define NPOL 2
__constant int POLS[NPOL] = {1, 3};
#else
#define NPOL 2
__constant int POLS[NPOL] = {1, 3};
#endif

#if REPORT
double fight(Row* r, int* status, uint* seen, St* keep) {
#else
double fight(Row* r, int* status, uint* seen) {
#endif
  St s;
  double best = 0.0;
  int have = 0;
  for (int p = 0; p < NPOL; p++) {
    if (r->only >= 0 && p != r->only) continue;
    if ((*seen >> p) & 1u) continue;  /* the first order already made every choice of this one */
    int same = 1;
    fight_policy(r, &s, POLS[p] % 2, POLS[p] / 2, &same);
    if (s.status) { *status = s.status; return 0.0; }
    *seen |= same ? 3u : 1u << p;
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

/* witch_doctor.stats_of(build) */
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
    intel = intel + f[6];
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
  if (GM(r, G_FORT)) intel += 4.0 + 2.0 * LEVEL;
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
  double mana_max = 175.0 + 7.0 * intel + mana_flat;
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
double row_value(Tab* T, long index, uint tmask, uint gmask, const int* pts, int targets, int* status, int* group, uint* seen) {
  int chosen[6];
  if (unrank(T, index, chosen)) { *status = 1; *group = 0; return 0.0; }
  Row r;
  sheet(T, &r, chosen, tmask, gmask, pts, targets, group);
  return fight(&r, status, seen);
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
    __global double* out_dps, __global uchar* out_group, __global uchar* out_status, const int only, __global const int* pick, __global uint* out_seen)
{
  int gid = get_global_id(0);
  if (gid >= n) return;
  TAB_INIT
  T.only = only;
  if (only > 0) gid = pick[gid];  /* the sets whose earlier policies did not already play this one */
  if (only > 0 && out_status[gid]) return;
  int pts[NP];
  for (int j = 0; j < NP; j++) pts[j] = 0;
  int status = 0, group = 0;
  uint seen = 0u;
  double d = row_value(&T, start + gid, 0u, 0u, pts, targets, &status, &group, &seen);
  if (only == 0) out_seen[gid] = seen;
  else if (only > 0) { seen |= out_seen[gid]; out_seen[gid] = seen; }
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
  uint seen = 0u;
  double d = row_value(&T, chunks[gid], tmasks[gid], gmasks[gid], pts, targets, &status, &group, &seen);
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
  uint seen = 0u;
  double d = 0.0;
  if (!picks_ok(&T, picks, gid, chosen)) status = 1;
  else {
    Row r;
    sheet(&T, &r, chosen, tmasks[gid], gmasks[gid], pts, targets, &group);
    d = fight(&r, &status, &seen);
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
  uint seen = 0u;
  double d = 0.0;
  St keep;
  keep.nord = 0; keep.nact = 0; keep.mana = 0.0;
  Row r;
  r.mana_max = 0.0;
  if (!picks_ok(&T, picks, gid, chosen)) status = 1;
  else {
    sheet(&T, &r, chosen, tmasks[gid], gmasks[gid], pts, targets, &group);
    d = fight(&r, &status, &seen, &keep);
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
KERNEL = (KERNEL.replace("@INC_HEAD@", INC.INC_HEAD + "#define NINC %d\n" % INC.NINC + INC.spell_code("witch_doctor"))
          .replace("@INC_ROW_FIELDS@", INC.INC_ROW_FIELDS).replace("@INC_ST_FIELDS@", INC.INC_ST_FIELDS)
          .replace("@INC_C1@", INC.INC_C1).replace("@INC_C2@", INC.INC_C2))
KERNEL = KERNEL.replace("#pragma OPENCL FP_CONTRACT OFF\n", "#pragma OPENCL FP_CONTRACT OFF\n" + AP.C, 1)

SPECIAL_BITS = {
    "I0BR": 0, "I07O": 1, "I0JO": 2, "I0QT": 3, "tlum": 4, "I0JA": 5, "I096": 6, "I03C": 7, "I00L": 8,
    "I00Y": 9, "I07P": 10, "I048": 11, "I0FW": 12, "I0AV": 13, "I0RP": 14, "I0RR": 15, "I06B": 17,
    "I0QN": 18, "I052": 19, "I07Y": 20, "I055": 21, "I05W": 22, "I04A": 23, "I0GQ": 24, "I0NL": 25, "I0T2": 26,
    "I0OH": 27,
}
TALENT_BITS = {
    "I0M5": 0, "I0M8": 1, "I0MH": 2, "I0FN": 3, "I0A4": 4, "I0FM": 5, "I0BA": 6, "I013": 7, "I0AK": 8,
    "I012": 9, "I0M7": 10, "I00A": 11, "I0RM": 12, "I0RN": 13, "I0RL": 14, "I0M6": 15,
    "I0MG": 17, "I09P": 18,  # defence only
    "I0MD": 21, "I0MC": 22,  # pages
}
GLYPH_BITS = {"I0H3": 20, "I0EN": 17, "I0H4": 18, "I0HB": 19, "I0H5": 16, "I0AV": 0, "I0JA": 1, "I07B": 2, "I0EK": 3, "I0HC": 4, "I0OF": 5, "I0EJ": 6, "I0GZ": 7, "I0H0": 8, "I0H6": 9,
              "I0OH": 10}
NO_EFFECT = frozenset()
SPECS = {"voodoo": 0, "poison": 1}
# every build runs the direct path; -DINC_OFF=1 replays the Part-A fixtures
INCOMING_TALENTS = frozenset()
INCOMING_ITEMS = INC.INCOMING_ITEMS
MODEL_FIX_ITEMS = frozenset({"I07W", "I08P", "I06O", "I041", "I0DC", "ram1", "I0HH", "I09E", "I0HR", "I06K", "I07U",
                             "I07Y", "I055", "lgdh", "I08J", "I0P2", "I0FF", "I0NS", "I0CZ"})
MODEL_FIX_GLYPHS = frozenset({"I0H6"})

# Level-15 Witch Doctor O00N (map 2.5.2c), Attribute Bonus A0PV rank 1: + 4 AGI, + 4 INT
LEVEL = 15
BASE_STR = int(10 + (LEVEL - 1) * 1.0)
WHITE_AGI = int(13 + (LEVEL - 1) * 1.3)
BASE_AGI = WHITE_AGI + 4
BASE_INT = int(27 + (LEVEL - 1) * 2.7) + 4
BASE_HP = 230.0
WHITE_BASE = 11.0


def level_stats(LEVEL: int) -> list:
    """[INT, STR, AGI] of the hero's sheet without items at a level."""
    BASE_STR = int(10 + (LEVEL - 1) * 1.0)
    WHITE_AGI = int(13 + (LEVEL - 1) * 1.3)
    BASE_AGI = WHITE_AGI + 4
    BASE_INT = int(27 + (LEVEL - 1) * 2.7) + 4
    return [float(BASE_INT), float(BASE_STR), float(BASE_AGI)]


SWING = 2.0
HERO_CLASS = "WitchDoctor"
TALENT_NAMES = {
    "I0M5": "Tiki Army", "I0M8": "Hex", "I0MH": "Widow Venom", "I0FN": "Poison Dart",
    "I0A4": "Addling Toad", "I0FM": "Ravenous Spirit", "I0BA": "Jungle Fortitude", "I013": "Grave Injustice",
    "I0AK": "Venom Rush", "I012": "Tribal Warding", "I0M7": "Mutated Toads", "I00A": "Spirits Unbound",
    "I0RM": "Toxic Bite", "I0RN": "Grasp of the Shadowlands", "I0RL": "Soul Bind", "I0M6": "Spiritual Touch",
}
IGNORED_TALENTS = frozenset({"I0MG", "I09P", "I0MD", "I0MC"})
_HEALTH_LINE = re.compile(r"^\+\s*(\d+)\s+Health\s*$", re.I | re.M)
_PET_LINE = re.compile(r"^\+\s*(\d+)%\s+Pet Damage\s*$", re.I | re.M)
LAYER_SOURCES = ("Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard", "Bloodlord's Regalia",
                 "Ice Cleaver", "Dark Ranger's Longbow", "Saberclaws", "Glyph of Blood Violence", "Sigil of Al'ar",
                 "Black Raven", "Signet of the Swarm", "Signet of the Swarm (DISEASE)", "Crown of the Scourgelord",
                 "Sinister Deathblade", "Dinokeeper's Warmace", "Shugi's Swimsuit")


def witch_doctor_tables(space, items, sources) -> dict:
    """class_cl.character_tables with the intellect primary fold and the class per-piece columns."""
    from sunken_sim import shadow
    from sunken_sim.stacking import stack_fields

    t = C.character_tables(space, items, sources, SPECIAL_BITS, TALENT_BITS, GLYPH_BITS, NO_EFFECT,
                           [*level_stats(C.hero_level()), float(BASE_HP)], "WitchDoctor")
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
                prim = bonus["primary"] if (bonus.get("primary") and not item.intel and not item.all_stats) else 0.0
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


class WitchDoctorCL(C.ExactCL):
    hero = "witch_doctor"
    SEEN_STEP = 1
    POLICIES = {"voodoo": 2, "poison": 2}
    PYTHON = False  # sunken_sim.witch_doctor removed 2026-12-23 (Part A): fixtures + report mode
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
    NSRC, MAXA = 37, 160

    SOURCE_NAMES = ("Автоатака", "Plague Toad", "Vile Spider", "Noxious Venom", "Toxic Bite", "Одержимая душа", "Poison Ward",
                    "Кобры", "Poison Dart", "Addling Toad", "Всплеск огня", "Sulfuras", "Sulfuras (удар)", *LAYER_SOURCES) + INC.EX_SOURCES
    ACTION_NAMES = ("Poison Ward", "Vile Spider", "Plague Toad", "Soul Possession", "Voodoo Ward")

    @staticmethod
    def module():
        raise RuntimeError("witch_doctor: the Python fight model was removed (2026-12-23)")

    def tables(self, space, items, sources):
        return witch_doctor_tables(space, items, sources)

    def timeline_key(self, build):
        # witch_doctor.simulate has no fight cache: every trial is scored on its own points
        from dataclasses import fields

        return tuple((f.name, getattr(build, f.name)) for f in fields(build) if f.name.endswith("_points"))


oracle = C.oracle
parity = C.parity
parity_full = C.parity_full
random_builds = C.random_builds
self_check = C.self_check
