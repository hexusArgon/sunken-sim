"""Exact float64 OpenCL kernel for Rogue fights (Subtlety, Combat).

One work-item scores one fight: unrank the six items (or take explicit pieces), fold the sheet like
the removed ``sunken_sim.rogue.stats_of`` (agility primary, typed adds, luck and health from tooltips) and run
``rogue.simulate`` (the 2026-12-23 rework on the map's triggers) with its Ledger sums in insertion order: Vendetta
feeding on every Rogue damage on its target, Coup de Grace, Rupture (Subtlety Physical Type, Combat a Pierce attack with
Combat Potency), Sinister Strike / Dispatch, Shadowstep with Ambush, Fan of Knives with Hidden Blades and Shuriken
Storm, Vanish on the evasion accumulator. ``rogue.simulate`` has no timeline cache, so every row is its own fight.
The Python model was removed on 2026-12-23 after bit-exact parity (bare scan, talents / glyphs / ESC points, every
item, reports, top-150 refine): farm/hybrid/fixtures/rogue.json holds the frozen fights.

-DINC_OFF=1 is the Python model; the default adds the incoming-hit layer (farm/hybrid/incoming_cl.py) and the direct
per-dummy path (Part B). Host side: farm.hybrid.class_cl.
"""

from __future__ import annotations

import re

import numpy as np

from farm.hybrid import attack_procs_cl as AP
from farm.hybrid import class_cl as C
from farm.hybrid import incoming_cl as INC

NPAL = 13

KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

#ifndef TALENTS
#define TALENTS 1
#endif
/* spec: 0 subtlety, 1 combat */
#ifndef SPEC
#define SPEC 0
#endif
/* REPORT 1: the report kernel also keeps the final fight state (sources in Ledger order, casts, mana) */
#ifndef REPORT
#define REPORT 0
#endif
/* INC_OFF 1: the removed sunken_sim.rogue (no incoming hits, no hero health, no direct path) */
#ifndef INC_OFF
#define INC_OFF 0
#endif
#define MAXA 160
#define SP_SUB (SPEC == 0)
#define SP_COMBAT (SPEC == 1)

#define FIGHT 30.0
#define CAST_POINT 0.15
#define CAST_BACKSWING 0.30
#define MAXE 6
#define NF 15
#define NU 48
#define NP 11
#define NPAL 13
#ifndef MAXT
#define MAXT 10  /* class_cl.target_opts: 8 unless the fight has more targets */
#endif
#define BS 8
#define NSRC 34
#ifndef LEVEL
#define LEVEL 15.0  /* the build option of farm.hybrid.class_cl.level_opts */
#endif
#define CLS_INT_HERO 0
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
#define S_SHAD (1UL<<14)   /* Assassin's Shadowguise I0RA: Shadowstep x 1.25 */
#define S_BELT (1UL<<15)   /* Shadowcraft Belt I0RB: Fan of Knives x 1.25 */
#define S_BOUNTY (1UL<<16) /* Bounty Hunter's Blades I0RC: + 15 / + 40 to a critical strike before the multiplier */
#define S_SHIV (1UL<<17)   /* Cutthroat's Shiv I0R9: Rupture x 1.25 */
#define S_SILM (1UL<<18)
#define S_ARUZ (1UL<<19)   /* Aruzal I052: Attack_Increase + 0.18 at <= 25% target health */
#define S_VOID (1UL<<20)   /* Voidseeker Hood I07Y: Magical Type damage ignores 2 armour */
#define S_ICLV (1UL<<21)   /* Iron Cleaver I055: Physical Type damage ignores 3 armour (attacks have no type) */
@INC_HEAD@
#define CLS_HIDDEN(s) ((s)->stealth_pending)

#define T_PHANTOM (1u<<0)
#define T_FW (1u<<1)
#define T_DANCE (1u<<2)
#define T_HAT (1u<<3)
#define T_POT (1u<<4)
#define T_PARA (1u<<5)
#define T_SUBT (1u<<6)
#define T_VANISH (1u<<7)
#define T_COUP (1u<<8)
#define T_NIGHT (1u<<9)
#define T_SURP (1u<<10)
#define T_SPREE (1u<<11)
#define T_DIRTY (1u<<12)
#define T_HIDDEN (1u<<13)
#define T_MARKED (1u<<14)
#define T_PLAN (1u<<15)
#define T_STORM (1u<<16)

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
#define G_BV (1u<<9)  /* Glyph of Blood Violence I0H6 */

#define TM(r, x) (TALENTS && ((r)->tmask & (x)))
#define GM(r, x) (TALENTS && ((r)->gmask & (x)))

/* Ledger order: the 10 seeded sources, then first writes */
#define N_AUTO 0
#define N_STRIKE 1
#define N_SSTEP 2
#define N_FOK 3
#define N_RUPT 4
#define N_VEND 5
#define N_PARA 6
#define N_HIDDEN 7
#define N_COUP 8
#define N_SPLASH 9
#define N_SULF 10
#define N_ECHO 11
#define N_REFL 12
#define N_SUNS 13
#define N_SOD 14
#define N_EVADE 15
#define N_BLOOD 16
#define N_ICE 17
#define N_LBOW 18
#define N_SABER 19
#define N_BV 20
#define N_SIGIL 21
#define N_RAVEN 22
#define N_SWARM 23
#define N_SWARMD 24
#define N_SCOURGE 25
#define N_DBLADE 26

/* damage kinds (PreDamage_Increase / ArmorDamage_Increase) */
#define K_ATTACK 0  /* IsDamageAttack: the auto attack, the Combat Rupture (ATTACK_TYPE_PIERCE) */
#define K_PHYS 1    /* Physical Type spell (ATTACK_TYPE_NORMAL = Spells) */
#define K_MAGIC 2   /* Magical Type spell: the Sulfuras splash */
#define K_PLAIN 3   /* untyped spell: the Fire Orb splash */
#define K_ENH 4     /* DAMAGE_TYPE_ENHANCED: no armour (INC_OFF: once more) (Vendetta, Coup de Grace, the Sulfuras echo) */

/* buttons (host ACTION_NAMES) */
#define B_INSPECT 0
#define B_VEND 1
#define B_SSTEP 2
#define B_STEALTH 3
#define B_STRIKE 4
#define B_FOK 5

typedef struct {
  double str, agi, intel, potency, mastery, damage, crit, rating, haste, aspd;
  double magic_add, phys_add, armor_pen, auto_pct, attack_potency, cd_temp, flat_cdr;
  double luck, mana_max, mana_regen, cast_lock, hp;
  double cast_refund, cast_refund_flat, cast_refund_mastery, attack_mana, attack_mana_pct, attack_mana_crit, damage_mana_pct;
  double ex_thr[MAXE], ex_pct[MAXE];
  double spell_mult;
@INC_ROW_FIELDS@  int nexec, targets, glass, spell_crit;
  uint tmask, gmask;
  ulong mask;
} Row;

typedef struct {
  double src[NSRC]; int ord[NSRC]; int nord; ulong seen;
  double ch_e[MAXT][BS + 1], ch_m[MAXT][BS + 1]; int ch_n[MAXT]; double ch_t[MAXT], ch_lo[MAXT];  /* Chill */
  double nxt[6];
  double mana, mana_time, lm;
  double vend_start, vend_until, vend_acc, planning_until, ambush_until, spree_until, strike_until;
  double storm_acc, vanish_ready, vanish_acc;
  double taken[5], taken_m[5], plain, tk2[5], tk4[5], plain2, plain4;
  double feed, combat_p, coup_attack, coup_phys, hidden_p, storm_p, phys_learned;
  int stealth_pending, behind_pending, ruptured, dance_pending;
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
#define CH_MASS(s, t, now) bmass((s)->ch_e[t], (s)->ch_m[t], (s)->ch_n[t], (s)->ch_t[t], (s)->ch_lo[t], now)

/* Ancient Voodoo Doll: the debuffs on dummy t the kernel tracks (Chill from items) */
int vend_on(const St* s, double now) { return s->vend_start <= now && now < s->vend_until; }

double cls_buffs(const Row* r, St* s, int t, double now) {
  double n = ((r->imask & (I_FORB | I_ICLE)) || INC2(r, I2_COLD)) ? CH_MASS(s, t, now) : 0.0;
  if (t == 0 && vend_on(s, now)) n += 1.0;  /* Vendetta's faerie fire B04N on the Rogue's target */
  return n;
}

/* DamageIncrease_Amount: Subterfuge (+0.08 + 0.01 per 50 current mana), Elaborate Planning B030 +0.15
 * (+ the layer's entries on the direct path) */
double pool_at(const Row* r, St* s, int t, double when) {
  double value = 1.0;
  if (TM(r, T_SUBT)) {
    recover(r, s, when);
    value += 0.08 + 0.01 * (s->mana / 50.0);
  }
  if (TM(r, T_PLAN) && when < s->planning_until) value += 0.15;
  if (!s->direct) return value;
  if (!((r->imask & I_GIANT) || r->pool_flat != 0.0 || r->voodoo != 0.0 || s->dinc != 0.0)) return value;
  return value + (pool_of(r, s, t, when, 15.0) - 1.0);
}

/* the armour factor of kind k on dummy t: Marked for Death on the Vendetta target; direct path: Apocalypse's faerie
 * fires mix armour 13 / 11 in */
double taken_of_a(const Row* r, const St* s, int k, int t, double now) {
  if (t == 0 && vend_on(s, now)) return s->taken_m[k];
  if (!s->direct || !(r->imask & I_APOC)) return s->taken[k];
  double w2, w4;
  inc_apoc_w(r, s, t, now, &w2, &w4);
  return (1.0 - w2 - w4) * s->taken[k] + w2 * s->tk2[k] + w4 * s->tk4[k];
}
double taken_of(const Row* r, const St* s, int k, int t, double now) { return inc_arm(r, t, taken_of_a(r, s, k, t, now)); }
double plain_of_a(const Row* r, const St* s, int t, double now) {
  if (t == 0 && vend_on(s, now)) return s->taken_m[K_PLAIN];
  if (!s->direct || !(r->imask & I_APOC)) return s->plain;
  double w2, w4;
  inc_apoc_w(r, s, t, now, &w2, &w4);
  return (1.0 - w2 - w4) * s->plain + w2 * s->plain2 + w4 * s->plain4;
}
double plain_of(const Row* r, const St* s, int t, double now) { return inc_arm(r, t, plain_of_a(r, s, t, now)); }

double dcs(const Row* r, const St* s, double now) {
  double value = 31.0 + 0.75 * r->agi + r->damage;
  if (now < s->spree_until) value = value + value * 0.30;  /* DCS_Other_Damage_Sources: B016 */
  return value;
}

double crit_of(const Row* r, const St* s, double now) {
  double chance = r->crit;
  if (TM(r, T_SURP) && now < s->ambush_until) chance += 15.0;  /* CriticalStrike_ChanceBonus under B02E */
  return chance;
}

/* PreDamage_Increase of one instance before armour (expected crit) */
double amount_of(const Row* r, St* s, int kind, double raw, double pot_scale, int t, double when, double inc,
                 double chance, int vend) {
  if (kind == K_ENH) return raw;
  double amount = raw + r->potency * pot_scale;
  amount *= pool_at(r, s, t, when);
  if (kind == K_PHYS) {
    double bonus = 1.0 + r->phys_add + s->phys_learned;
    if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(when);
    amount *= bonus;
  } else if (kind == K_MAGIC) {
    double bonus = 1.0 + r->magic_add;
    if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(when);
    if (r->mask & S_TLUM) bonus += 0.05 + 0.005 * WMAST(r, s);
    amount *= bonus;
  } else if (kind == K_ATTACK) {
    amount *= inc;
  }
  if (r->glass) amount *= 1.15;
  double mult;
  if (kind == K_ATTACK) mult = 2.0 + r->rating;
  else if (kind == K_MAGIC && r->spell_crit) mult = r->spell_mult + r->rating;
  else return amount;
  double c = (100.0 <= chance) ? 100.0 : chance;
  c = ((0.0 >= c) ? 0.0 : c) / 100.0;
  if (r->mask & S_BOUNTY) {
    /* Bounty Hunter's Blades: + 15 (+ 40 on a Vendetta target) to a critical strike before the multiplier */
    double flat = vend ? 40.0 : 15.0;
    return amount * (1.0 + c * (mult - 1.0)) + c * flat * mult;
  }
  return amount * (1.0 + c * (mult - 1.0));
}

/* Coup de Grace (PreDamage_Heroes): an attack 7% / Physical Type 4% x Luck on the Vendetta target deals the
 * accumulated damage (ENHANCED) without consuming Vendetta; its damage feeds Vendetta (OnDamage_Heroes) */
void coup(const Row* r, St* s, double now, int attack, double count) {
  if (!TM(r, T_COUP) || s->vend_acc <= 0.0) return;
  double p = (attack ? s->coup_attack : s->coup_phys) * count;
  double dealt = s->vend_acc * s->taken_m[K_ENH] * p;
  add_src(s, N_COUP, dealt);
  if (s->direct) inc_bv(s, 0, now, p);
  s->vend_acc += s->feed * dealt;
}

/* one instance on target t (0: the Rogue's target, 1: any other on the Python path), added count times;
 * returns the dealt damage and whether it lands on the Vendetta target (the caller feeds Vendetta after
 * the damage the hit causes on the way) */
double hit_pre(const Row* r, St* s, int name, int kind, double raw, double pot_scale, double when, int t, double count,
               double inc, double chance, double tries, int* vend_out) {
  int vend = (t == 0) && vend_on(s, when);
  double amount = amount_of(r, s, kind, raw, pot_scale, t, when, inc, chance, vend);
  double dealt = amount * taken_of(r, s, kind, t, when);
  if (s->direct && kind != K_ENH) dealt *= INC_MALLET(r, kind == K_PLAIN);
  add_src(s, name, dealt * count);
  if (s->direct && kind != K_ENH) {
    inc_bv(s, t, when, count);
    if (kind == K_PHYS) inc_apoc(r, s, t, when, 0, count);
    if (kind == K_MAGIC) inc_apoc(r, s, t, when, 1, count);
    if (s->hp_on) inc_dealt(r, s, when, dealt, count);
  }
  if (vend) {
    double n = (tries < 0.0) ? count : tries;
    if (kind == K_ATTACK) coup(r, s, when, 1, n);
    else if (kind == K_PHYS) coup(r, s, when, 0, n);
  }
  *vend_out = vend;
  return dealt;
}
void feed_if(St* s, int vend, double dealt) {
  if (vend) s->vend_acc += s->feed * dealt;
}
double hit(const Row* r, St* s, int name, int kind, double raw, double pot_scale, double when, int t, double count) {
  int vend;
  /* a Magical Type hit (the Sulfuras splash) crits with a spell-crit item at the hero's chance */
  double chance = (kind == K_MAGIC) ? crit_of(r, s, when) : 0.0;
  double dealt = hit_pre(r, s, name, kind, raw, pot_scale, when, t, count, 1.0, chance, -1.0, &vend);
  feed_if(s, vend, dealt * count);
  return dealt;
}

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

/* one instance on every target (Fan of Knives, splashes); the direct path hits every dummy on its own */
void spread(const Row* r, St* s, int name, int kind, double raw, double pot_scale, double when, double count) {
  hit(r, s, name, kind, raw, pot_scale, when, 0, count);
  if (s->targets <= 1) return;
  if (!s->direct) { hit(r, s, name, kind, raw, pot_scale, when, 1, count * (double)(s->targets - 1)); return; }
  for (int t = 1; t < s->targets; t++) hit(r, s, name, kind, raw, pot_scale, when, t, count);
}

/* the direct path: an attack's on-hit item effects and lifesteal */
void attack_direct(const Row* r, St* s, double now, double n, double dealt, double chance, double power) {
  if (!s->direct || n <= 0.0) return;
  if (s->hp_on) attack_heal(r, s, now, dealt * n);
  inc_on_attack(r, s, 0, now, n, chance, 2.0 + r->rating, r->agi, power);
}

/* Attack_Increase: Phantom Assassin + 0.25 from behind, Dispatch B01Z + 0.40 + 0.01 x crit, Aruzal */
double attack_inc(const Row* r, const St* s, double when, int behind, int dispatch) {
  double inc = 1.0 + atk_inc(r, s, when);
  if (behind && TM(r, T_PHANTOM)) inc += 0.25;
  if (dispatch) inc += 0.40 + 0.01 * r->crit;
  if (INC_OFF && (r->mask & S_ARUZ) && target_hp(when) <= 0.25) inc += 0.18;
  return inc;
}

/* the Combat Rupture is a code attack: every on-attack item effect runs (inc_code_flush) */
void rupture_direct(const Row* r, St* s, double now, double n, double dealt, double chance) {
  if (!s->direct) { if (n == 1.0) ap_attack(&s->ap, now, chance); return; }
  if (n <= 0.0) return;
  { int oc = s->code_at; if (1) s->code_at = 1;
  inc_on_attack(r, s, 0, now, n, chance, 2.0 + r->rating, r->agi, dcs(r, s, now));
  s->code_at = oc; }
  inc_code(r, s, 0, now, n, chance, 2.0 + r->rating, dealt * n, 0);
}

double rupture_raw(const Row* r, const St* s, double now) {
  double raw = 10.0 + 2.25 * dcs(r, s, now);
  if (TM(r, T_DANCE)) raw *= 1.15;
  if (r->mask & S_SHIV) raw *= 1.25;
  if (SP_COMBAT && s->direct && (r->imask & I_SERA)) raw += 0.01 * s->hp_max;
  return raw;
}

/* the Combat Potency Rupture (cannot proc off itself) */
void rupture_leaf(const Row* r, St* s, double now, double count, int behind) {
  double raw = rupture_raw(r, s, now);
  if (SP_SUB) {
    hit(r, s, N_RUPT, K_PHYS, raw, 1.0, now, 0, count);
    damage_mana(r, s, count);
    return;
  }
  int dispatch = (now < s->strike_until) && (count == 1.0);
  if (dispatch) s->strike_until = -1.0;
  double chance = dispatch ? 100.0 : crit_of(r, s, now);
  double inc = attack_inc(r, s, now, behind, dispatch);
  int vend;
  double dealt = hit_pre(r, s, N_RUPT, K_ATTACK, raw, 1.0, now, 0, count, inc, chance, -1.0, &vend);
  feed_if(s, vend, dealt * count);
  damage_mana(r, s, count);
  rupture_direct(r, s, now, count, dealt, chance);
}

/* Rupture (A0JP trigger): 10 + 2.25 x DCS; Subtlety Physical Type, Combat a Pierce attack (it consumes Dispatch) */
void rupture(const Row* r, St* s, double now, double count, int behind) {
  double raw = rupture_raw(r, s, now);
  if (SP_SUB) {
    hit(r, s, N_RUPT, K_PHYS, raw, 1.0, now, 0, count);
    damage_mana(r, s, count);
    return;
  }
  int dispatch = (now < s->strike_until) && (count == 1.0);
  if (dispatch) s->strike_until = -1.0;
  double chance = dispatch ? 100.0 : crit_of(r, s, now);
  double inc = attack_inc(r, s, now, behind, dispatch);
  double c = (100.0 <= chance) ? 100.0 : chance;
  double share = ((0.0 >= c) ? 0.0 : c) / 100.0;
  int vend;
  double dealt = hit_pre(r, s, N_RUPT, K_ATTACK, raw, 1.0, now, 0, count, inc, chance, -1.0, &vend);
  if (TM(r, T_POT)) {
    double p = chance01(s->combat_p * (1.0 + 0.5 * share));
    rupture_leaf(r, s, now, count * p, behind);
  }
  feed_if(s, vend, dealt * count);
  damage_mana(r, s, count);
  rupture_direct(r, s, now, count, dealt, chance);
}

void fan(const Row* r, St* s, double now, int name, double scale, double count) {
  double raw = 70.0 * 1.0 + 0.75 * dcs(r, s, now);
  if (r->mask & S_BELT) raw *= 1.25;
  raw *= scale;
  spread(r, s, name, K_PHYS, raw, 1.0, now, count);
  damage_mana(r, s, (double)s->targets * count);
  if (TM(r, T_STORM)) {
    double q = 1.0;
    for (int k = 0; k < s->targets; k++) q *= 1.0 - s->storm_p;
    s->storm_acc += count * (1.0 - q);
  }
}

/* OnSpellcast_Heroes for the Rogue's panel spells */
void class_cast(const Row* r, St* s, double now) {
  if (TM(r, T_PARA) && vend_on(s, now)) {
    hit(r, s, N_PARA, K_PHYS, 25.0 + 0.40 * dcs(r, s, now), 1.0, now, 0, 1.0);
    damage_mana(r, s, 1.0);
  }
  if (TM(r, T_HIDDEN)) fan(r, s, now, N_HIDDEN, 0.5, s->hidden_p);
}

void cls_on_code(const Row* r, St* s, int t, double when, double own, double echo, double stab, double crit, double dealt) {
  (void)own; (void)crit; (void)dealt;
  /* Combat Potency (8%, 12% on a critical strike) and Coup de Grace of the echo and the stab (own: hit_pre, rupture) */
  double n = echo + stab;
  if (n <= 0.0) return;
  if (TM(r, T_POT)) rupture_leaf(r, s, when, n * chance01(s->combat_p * (1.0 + 0.5 * crit * stab / n)), 0);
  if (t == 0 && vend_on(s, when)) coup(r, s, when, 1, n);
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

double cast(const Row* r, St* s, int name, double now, double extra, double cost) {
#if REPORT
  if (s->nact < MAXA) { s->act_t[s->nact] = now; s->act_id[s->nact] = name; }
  s->nact++;
#endif
  if (s->direct) inc_cast(r, s, now, name);
  if (s->direct && s->hp_on) { s->tnow = now; cast_heal(r, s, now, cost); dinc_update(r, s); }
  if (r->mask & S_SULF) s->armed = 1;
  return now + (CAST_POINT + CAST_BACKSWING) + extra + r->cast_lock;
}

double attack_interval(const Row* r, St* s, double now) {
  double swing = 1.70 * ((r->mask & S_GALA) ? 1.20 : 1.0);
  if (s->direct && (r->imask & I_BHOWL)) swing *= 1.0 - (1.0 - hero_ratio(s, now)) * 0.30;
  double speed = r->aspd + ap_bonus(&s->ap, now);
  if (now < s->ambush_until) speed += 0.08 + 0.08 * 1.0;
  if (s->direct && (r->imask & I_BMASK)) speed += 0.28 * bm_active(s, now);
  speed = (-0.8 >= speed) ? -0.8 : speed;
  speed = (4.0 <= speed) ? 4.0 : speed;
  return swing / (1.0 + speed);
}

void release(const Row* r, St* s, double now) {
  /* ENHANCED: B04N (and the Marked armour) is removed before the damage */
  add_src(s, N_VEND, s->vend_acc * s->taken[K_ENH]);
  if (s->direct && s->vend_acc > 0.0) inc_bv(s, 0, now, 1.0);
  s->vend_acc = 0.0;
  s->vend_start = -1.0; s->vend_until = -1.0;
  if (TM(r, T_HAT)) {
    recover(r, s, now);
    gain_mana(r, s, 0.12 * r->mana_max);
  }
}

/* ---- incoming-layer hooks ---- */
void item_dmg(const Row* r, St* s, int name, double raw, int t, double when, int magical_type, double count) {
  const int na = s->noarm;  /* DAMAGE_TYPE_MAGIC: no armour */
  s->noarm = 0;
  if (count <= 0.0 || when >= FIGHT) return;
  double amount = raw / count + r->potency;
  amount *= pool_at(r, s, t, when);
  if (magical_type == 1) {
    double bonus = 1.0 + r->magic_add;
    if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(when);
    if (r->mask & S_TLUM) bonus += 0.05 + 0.005 * WMAST(r, s);
    amount *= bonus;
  } else if (magical_type == 2) {
    double bonus = 1.0 + r->phys_add + s->phys_learned;
    if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(when);
    amount *= bonus;
  }
  if (r->glass) amount *= 1.15;
  if (magical_type == 1 && r->spell_crit) {
    double chance = r->crit;
    double c = (100.0 <= chance) ? 100.0 : chance;
    c = ((0.0 >= c) ? 0.0 : c) / 100.0;
    double mult = r->spell_mult + r->rating;
    amount = amount * (1.0 + c * (mult - 1.0));
  }
  int k = (magical_type == 1) ? K_MAGIC : (magical_type == 2) ? K_PHYS : K_PLAIN;
  double tk = na ? 1.0 : (magical_type == 0) ? plain_of(r, s, t, when) : taken_of(r, s, k, t, when);
  double dealt = amount * tk * exec_factor(r, when) * INC_MALLET(r, magical_type == 0 && INC_HERO_PLAIN(name)) * count;
  if (dealt != 0.0) add_src(s, name, dealt);
  if (t == 0 && vend_on(s, when)) s->vend_acc += s->feed * dealt;
  if (INC_PROC_DMG(name)) inc_bv(s, t, when, count);
  damage_mana(r, s, count);
  if (s->hp_on) inc_dealt(r, s, when, dealt / count, count);
}
void cls_chill(const Row* r, St* s, int t, double when, double p) {
  inc_ice(r, s, t, when, p, 0);
  bmaybe(CH_ARGS(s, t), when, 4.0, p, p);
}
void cls_attacked(const Row* r, St* s, int j, double now, double m) { (void)r; (void)s; (void)j; (void)now; (void)m; }
void cls_taken(const Row* r, St* s, double now, double m, double axe) { (void)r; (void)s; (void)now; (void)m; (void)axe; }
/* Vanish I0QG (PreDamage_Reduce, an evaded attack): Stealth's cooldown ends and 10% max mana, once per 4 s
 * (Vanish_ResetTimer); the expected evasions are gathered until one whole evade */
void cls_evade(const Row* r, St* s, int j, double now, double evaded) {
  (void)j;
  if (!s->direct || !TM(r, T_VANISH) || now < s->vanish_ready) return;
  s->vanish_acc += evaded;
  if (s->vanish_acc >= 1.0) {
    s->vanish_acc = 0.0;
    s->vanish_ready = now + 4.0;
    s->nxt[B_STEALTH] = (s->nxt[B_STEALTH] <= now) ? s->nxt[B_STEALTH] : now;
    recover(r, s, now);
    gain_mana(r, s, 0.10 * r->mana_max);
  }
}
/* PreDamage_Reduce: Stealth A007 learned, the Rogue's hit chance x 0.70 */
double cls_hit(const Row* r, St* s, double now) { (void)r; (void)s; (void)now; return 0.70; }
/* hooks of the code attacks' item effects (inc_code_flush) */
double cls_dcs(const Row* r, const St* s, double when) { (void)s; (void)when; return dcs(r, s, when); }
double cls_enh(const Row* r, St* s, int t, double when) { return INC_ENH(taken_of(r, s, K_ENH, t, when)); }

double cls_primary(const Row* r) { return r->agi; }
void cls_lifesteal(const Row* r, St* s, double amount) { (void)r; (void)s; (void)amount; }
double cls_heal_flat(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
double cls_heal_mod(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
void cls_own_heal(const Row* r, St* s, double total) { (void)r; (void)s; (void)total; }

@INC_C2@

#if REPORT
double fight(const Row* r, int* status, St* keep) {
#else
double fight(const Row* r, int* status) {
#endif
  St s;
#if REPORT
  s.nact = 0;
#endif
  s.nord = 0; s.seen = 0UL;
  for (int id = 0; id < 10; id++) { s.seen |= 1UL << id; s.ord[s.nord++] = id; s.src[id] = 0.0; }
  s.status = 0; s.direct = !INC_OFF;
  s.lm = 1.0 + r->luck;
  const int targets = r->targets;
  s.targets = targets;
  const double lm = 1.0 + r->luck;
  /* armour: attacks take the item penetration and Find Weakness; Marked for Death - 4 on the Vendetta target */
  const double pen = r->armor_pen + (TM(r, T_FW) ? 5.0 : 0.0);
  const double marked = TM(r, T_MARKED) ? 4.0 : 0.0;
  for (int d = 0; d < 3; d++) {
    double a = 15.0 - 2.0 * (double)d;
    double t0 = armor_mult(a - pen);
    double t2 = armor_mult(a);
    double t1 = t2;
    if (!INC_OFF) {
      /* Iron Cleaver (Physical Type, 3; attacks have no type) / Voidseeker (Magical Type, 2) on top: m(A-p1) m(A-p2) / m(A) */
      if (r->mask & S_ICLV) { t1 = t1 / armor_mult(a) * armor_mult(a - 3.0); }
    }
    double t_mag = (!INC_OFF && (r->mask & S_VOID)) ? armor_mult(a) / armor_mult(a) * armor_mult(a - 2.0) : t2;
    double* tk = (d == 0) ? s.taken : (d == 1) ? s.tk2 : s.tk4;
    tk[K_ATTACK] = t0; tk[K_PHYS] = t1; tk[K_MAGIC] = t_mag; tk[K_PLAIN] = t2; tk[K_ENH] = INC_ENH(t2);
    if (d == 0) s.plain = t2; else if (d == 1) s.plain2 = t2; else s.plain4 = t2;
  }
  s.taken_m[K_ATTACK] = armor_mult(15.0 - pen - marked);
  s.taken_m[K_PHYS] = armor_mult(15.0 - marked);
  s.taken_m[K_MAGIC] = armor_mult(15.0 - marked);
  s.taken_m[K_PLAIN] = armor_mult(15.0 - marked);
  s.taken_m[K_ENH] = INC_ENH(armor_mult(15.0 - marked));
  if (!INC_OFF) {
    if (r->mask & S_ICLV) {
      s.taken_m[K_PHYS] = s.taken_m[K_PHYS] / armor_mult(15.0 - marked) * armor_mult(15.0 - marked - 3.0);
    }
    if (r->mask & S_VOID) s.taken_m[K_MAGIC] = armor_mult(15.0 - marked) / armor_mult(15.0 - marked) * armor_mult(15.0 - marked - 2.0);
  }
  s.phys_learned = SP_SUB ? 0.15 : 0.0;
  s.feed = 0.50 + 0.01 * r->mastery;
  s.combat_p = 0.08 * lm;
  s.coup_attack = chance01(0.07 * lm);
  s.coup_phys = chance01(0.04 * lm);
  s.hidden_p = chance01(0.35 * lm);
  s.storm_p = chance01(0.08 * lm);
  for (int t = 0; t < MAXT; t++) { s.ch_n[t] = 0; s.ch_t[t] = 0.0; s.ch_lo[t] = INFINITY; }
  s.mana = r->mana_max; s.mana_time = 0.0;
  s.armed = 0;
  s.vend_start = -1.0; s.vend_until = -1.0; s.vend_acc = 0.0;
  s.planning_until = -1.0; s.ambush_until = -1.0; s.spree_until = -1.0; s.strike_until = -1.0;
  s.stealth_pending = 0; s.behind_pending = 0; s.ruptured = 0; s.dance_pending = 0;
  s.storm_acc = 0.0; s.vanish_ready = 0.0; s.vanish_acc = 0.0;
  s.nxt[B_INSPECT] = TM(r, T_PLAN) ? 0.0 : FIGHT * 10.0;
  s.nxt[B_VEND] = 0.0; s.nxt[B_SSTEP] = 0.0; s.nxt[B_STEALTH] = 0.0; s.nxt[B_STRIKE] = 0.0; s.nxt[B_FOK] = 0.0;
  ap_init(&s.ap, GM(r, G_FREN) ? frenzy_chance(r->luck) : 0.0, (r->mask & S_SILM) ? SILENT_AS : 0.0,
          (r->mask & S_SILM) ? SILENT_DUR : 0.0);
  inc_init(r, &s, targets, 0, TM(r, T_VANISH) ? 1 : 0);
  s.bv_g = GM(r, G_BV) ? 1 : 0;
  s.bv_on = INC_BV_ON(r, s.bv_g);
#if INC_OFF
  s.hits_on = 0; s.hp_on = 0;
#endif
  const double strike_flat = TM(r, T_DIRTY) ? 1.0 : 0.0;
  const double stealth_flat = TM(r, T_DIRTY) ? 1.5 : 0.0;
  const double vendetta_flat = TM(r, T_MARKED) ? 6.0 : 0.0;
  const int sulf = (r->mask & S_SULF) != 0;
  double next_attack = 0.0, busy = 0.0;
  double next_pressure = (TM(r, T_VANISH) && !s.direct) ? 0.2 : FIGHT * 10.0;
  int hit_j = -1, hit_k = -1;
  int guard = 0;
  if (s.direct) inc_start(r, &s);
  while (1) {
    guard += 1;
    if (guard > 400000) break;
    if (s.status) break;
    if (s.direct) {
      inc_bv_flush(r, &s, r->agi, 0);
      if (X3(r, X3_I0SP)) {  /* Butterfly: the Luck grows */
        s.combat_p = 0.08 * s.lm;
        s.coup_attack = chance01(0.07 * s.lm);
        s.coup_phys = chance01(0.04 * s.lm);
        s.hidden_p = chance01(0.35 * s.lm);
        s.storm_p = chance01(0.08 * s.lm);
      }
      /* Chromatic Hourglass: Q = Shadowstep A04G */
      s.nxt[B_SSTEP] = inc_hourglass(r, &s, s.last_w, s.nxt[B_SSTEP], cooldown_of(9.0, r, 0.0));
    }
    double attack_at = (next_attack >= busy) ? next_attack : busy;
    double cast_at = FIGHT * 10.0;
    int choice = -1;
    if (!s.stealth_pending) {
      for (int b = 0; b < 6; b++) {
        double ready = s.nxt[b];
        if (b == B_INSPECT) ready = (ready >= s.planning_until) ? ready : s.planning_until;
        ready = (ready >= busy) ? ready : busy;
        if (ready < cast_at - 1e-9) { cast_at = ready; choice = b; }
      }
    }
    double release_at = (s.vend_until >= 0.0) ? s.vend_until : FIGHT * 10.0;
    double moment = attack_at;
    if (cast_at < moment) moment = cast_at;
    if (release_at < moment) moment = release_at;
    if (next_pressure < moment) moment = next_pressure;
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
    if (moment == release_at) { release(r, &s, moment); continue; }
    if (moment == next_pressure) {
      /* Vanish (PreDamage_Reduce): an evaded attack resets Stealth and restores 10% max mana, once per 4 s */
      if (moment >= s.vanish_ready) {
        s.vanish_acc += 0.30;
        if (s.vanish_acc >= 1.0) {
          s.vanish_acc = 0.0;
          s.vanish_ready = moment + 4.0;
          s.nxt[B_STEALTH] = (s.nxt[B_STEALTH] <= moment) ? s.nxt[B_STEALTH] : moment;
          recover(r, &s, moment);
          gain_mana(r, &s, 0.10 * r->mana_max);
        }
      }
      next_pressure += 0.2;
      continue;
    }
    if (cast_at <= attack_at && choice >= 0 && moment == cast_at) {
      double hit_t = moment + CAST_POINT;
      if (choice == B_INSPECT) {
        if (!pay(r, &s, 0.0, moment)) { s.nxt[choice] = moment + 0.25; continue; }
        busy = cast(r, &s, B_INSPECT, moment, 0.8, 0.0);
        s.planning_until = hit_t + 10.0;
        s.nxt[choice] = moment + cooldown_of(5.0, r, 0.0);
      } else if (choice == B_VEND) {
        if (!pay(r, &s, 0.0, moment)) { s.nxt[choice] = moment + 0.25; continue; }
        busy = cast(r, &s, B_VEND, moment, 0.4, 0.0);
        s.vend_start = hit_t; s.vend_until = hit_t + 4.45; s.vend_acc = 0.0;
        s.nxt[choice] = moment + cooldown_of(25.0, r, vendetta_flat);
        if (TM(r, T_HIDDEN)) fan(r, &s, hit_t, N_HIDDEN, 0.5, s.hidden_p);
      } else if (choice == B_SSTEP) {
        if (!pay(r, &s, 15.0, moment)) { s.nxt[choice] = moment + 0.25; continue; }
        busy = cast(r, &s, B_SSTEP, moment, 0.0, 15.0);
        class_cast(r, &s, hit_t);
        double raw = 10.0 + 90.0 * 1.0 + 1.40 * dcs(r, &s, hit_t);
        if (hit_t < s.ambush_until) {
          raw *= (TM(r, T_NIGHT) ? 1.45 : 1.15) + 0.05 * 1.0;
          if (!TM(r, T_SURP)) s.ambush_until = hit_t;
        }
        if (r->mask & S_SHAD) raw *= 1.25;
        if (!s.ruptured || s.dance_pending) {
          s.ruptured = 1; s.dance_pending = 0;
          rupture(r, &s, hit_t, 1.0, 0);
        }
        hit(r, &s, N_SSTEP, K_PHYS, raw, 1.0, hit_t, 0, 1.0);
        damage_mana(r, &s, 1.0);
        if (TM(r, T_SPREE)) s.spree_until = hit_t + 4.0;
        s.behind_pending = 1;
        s.nxt[choice] = moment + cooldown_of(9.0, r, 0.0);
      } else if (choice == B_STEALTH) {
        if (!pay(r, &s, 10.0, moment)) { s.nxt[choice] = moment + 0.25; continue; }
        busy = cast(r, &s, B_STEALTH, moment, 0.0, 10.0);
        class_cast(r, &s, hit_t);
        s.stealth_pending = 1;
        s.ambush_until = hit_t + 6.0;
        if (TM(r, T_DANCE)) s.dance_pending = 1;
        if (SP_SUB) s.nxt[B_SSTEP] = (s.nxt[B_SSTEP] <= moment) ? s.nxt[B_SSTEP] : moment;
        s.nxt[choice] = moment + cooldown_of(10.0, r, stealth_flat);
      } else if (choice == B_STRIKE) {
        if (!pay(r, &s, 18.0, moment)) { s.nxt[choice] = moment + 0.25; continue; }
        busy = cast(r, &s, B_STRIKE, moment, 0.0, 18.0);
        class_cast(r, &s, hit_t);
        s.strike_until = hit_t + 4.0;
        s.nxt[choice] = moment + cooldown_of(9.0, r, strike_flat);
      } else {
        if (!pay(r, &s, 15.0, moment)) { s.nxt[choice] = moment + 0.25; continue; }
        busy = cast(r, &s, B_FOK, moment, 0.0, 15.0);
        class_cast(r, &s, hit_t);
        fan(r, &s, hit_t, N_FOK, 1.0, 1.0);
        s.nxt[choice] = moment + cooldown_of(7.0, r, 0.0);
      }
      if (s.storm_acc >= 1.0) {
        s.storm_acc -= 1.0;
        s.nxt[B_FOK] = (s.nxt[B_FOK] <= busy) ? s.nxt[B_FOK] : busy;
      }
      next_attack = (next_attack >= busy) ? next_attack : busy;
      continue;
    }
    /* the auto attack */
    moment = attack_at;
    recover(r, &s, moment);
    double power = dcs(r, &s, moment);
    if (s.direct && (r->imask & I_SERA)) power += 0.01 * s.hp_max;  /* Blade of the Fallen Seraph */
    double raw = power + (s.stealth_pending ? 80.0 * 1.0 : 0.0);
    int behind = s.behind_pending;
    int dispatch = SP_COMBAT && moment < s.strike_until;
    if (dispatch) s.strike_until = -1.0;  /* removed at the crit roll (a sure crit) */
    double chance = dispatch ? 100.0 : crit_of(r, &s, moment);
    double inc = attack_inc(r, &s, moment, behind, dispatch);
    int auto_name = dispatch ? N_STRIKE : N_AUTO;
    int sinister = SP_SUB && moment < s.strike_until;
    if (sinister) s.strike_until = -1.0;
    int first_rupture = !s.ruptured || s.dance_pending;
    if (first_rupture) { s.ruptured = 1; s.dance_pending = 0; }
    double cc = (100.0 <= chance) ? 100.0 : chance;
    double share = ((0.0 >= cc) ? 0.0 : cc) / 100.0;
    int vend;
    double dealt = hit_pre(r, &s, auto_name, K_ATTACK, raw, r->attack_potency, moment, 0, INC_AUTO(r), inc, chance, 1.0, &vend);
    /* PreDamage_Heroes: Sinister Strike's B01A strike lands inside the attack's damage event; OnDamage_Heroes: Rupture
     * (first time / Shadow Dance) or Combat Potency, before the attack's Vendetta feed */
    /* Cheap Shot I049: the attack of Sinister Strike / Dispatch stuns 3 s */
    if (TM(r, (1u<<20)) && (sinister || dispatch)) inc_stunned(r, &s, 0, moment, 1.0, 0.0);
    if (sinister) {
      hit(r, &s, N_STRIKE, K_PHYS, 35.0 + 1.10 * power + 0.50 * r->agi, 1.0, moment, 0, 1.0);
      damage_mana(r, &s, 1.0);
    }
    if (first_rupture) rupture(r, &s, moment, 1.0, behind);
    else if (TM(r, T_POT)) rupture_leaf(r, &s, moment, chance01(s.combat_p * (1.0 + 0.5 * share)), behind);
    feed_if(&s, vend, dealt * INC_AUTO(r));
    if (s.direct) {
      attack_direct(r, &s, moment, INC_AUTO(r), dealt, chance, power);
      if (r->imask & I_SERA) {
        if (s.hp_on) hp_add(&s, -0.01 * s.hp_max);
        taken_event(r, &s, moment, 1.0, 0.0);
        if (s.hp_on) dinc_update(r, &s);
      }
      /* Frost Orb chills the attacked dummy (4 s), Ice Cleaver's Ice Nova (18% x Luck) every dummy */
      if (r->imask & I_FORB) { bsure(CH_ARGS(&s, 0), moment, 4.0); inc_ice(r, &s, 0, moment, 1.0, 0); }
      if (r->imask & I_ICLE) {
        double c = chance01(0.18 * s.lm);
        for (int t = 0; t < targets; t++) {
          if (c > 0.0) bmaybe(CH_ARGS(&s, t), moment, 4.0, c, c);
          inc_ice(r, &s, t, moment, c, 0);
        }
      }
    }
    s.stealth_pending = 0;
    s.behind_pending = 0;
    {
      double gain = r->attack_mana + r->attack_mana_pct * r->mana_max;
      if (r->attack_mana_crit != 0.0) {
        double c2 = (r->crit < 100.0) ? r->crit : 100.0;
        gain *= 1.0 + c2 / 100.0;
      }
      gain_mana(r, &s, gain);
    }
    damage_mana(r, &s, 1.0);
    if (r->mask & S_ORB) {
      spread(r, &s, N_SPLASH, K_PLAIN, 20.0 + 0.35 * r->agi, 1.0, moment, 1.0);
      damage_mana(r, &s, (double)targets);
    }
    if (sulf) {
      if (s.armed) {
        s.armed = 0;
        spread(r, &s, N_SULF, K_MAGIC, r->agi, 1.0, moment, 1.0);
        damage_mana(r, &s, (double)targets);
      }
      /* the echo: a copy of the white hit, DAMAGE_TYPE_ENHANCED (no Potency, pool, type or crit) */
      double echo = hit(r, &s, N_ECHO, K_ENH, dcs(r, &s, moment) * (0.10 * (1.0 + r->luck)), 0.0, moment, 0, 1.0);
      if (s.direct) { inc_bv(&s, 0, moment, 0.10 * (1.0 + r->luck)); inc_echo(r, &s, moment, chance, 2.0 + r->rating, echo); }
    }
    ap_attack(&s.ap, moment, chance);
    next_attack = moment + attack_interval(r, &s, moment);
  }
  if (s.status) { *status = s.status; return 0.0; }
  if (s.direct) inc_bv_flush(r, &s, r->agi, 1);
  double total = 0.0;
  for (int i = 0; i < s.nord; i++) total += s.src[s.ord[i]];
#if REPORT
  recover(r, &s, FIGHT);
  *keep = s;
#endif
  return total / FIGHT;
}

#define IDX(item, slots, leg, orb, amp) (((((long)(item) * 7 + (slots)) * 2 + (leg)) * 2 + (orb)) * 2 + (amp))

typedef struct {
  __global const long* dp0; __global const long* dp1; long count_without; long total;
  int npieces; __global const int* pkind; __global const int* pamp;
  __global const double* fold; __global const double* uniq; __global const ulong* pmask; __global const int* psrc;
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

/* rogue.stats_of(build) */
void sheet(Tab* T, Row* r, const int* chosen, uint tmask, uint gmask, const int* pts, int targets, int* group) {
  int first[6];
  double strength = T->base[1], agility = T->base[2], intel = T->base[0];
  double potency = 0.5 * (double)pts[7];
  double mastery = (double)pts[8];
  double damage = 0.0;
  double crit = (double)pts[6];
  double rating = 0.0, haste = 0.0, aspd = 0.0, magic_add = 0.0, phys_add = 0.0, mana_flat = 0.0, health_flat = INC_ESC_HP(pts);
  double armor_pen = 0.0, auto_pct = 1.0, attack_potency = 1.0, spell_mult = 1.50;
  int spell_crit = 0;
  double luck = 0.01 * (double)pts[9];
  haste += 0.01 * (double)pts[3];
  aspd += 0.02 * (double)pts[4];
  damage += 2.0 * (double)pts[5] + LVL_DAMAGE;
  mana_flat += 20.0 * (double)pts[1] + LVL_MANA;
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
      __global const double* ia = T->pinc + (long)p * NINC;
      INC_FOLD(r, ia);
    }
  }
  r->tmask = tmask; r->gmask = gmask; r->mask = mask;
  *group = (has_shop && has_drop) ? 3 : has_shop ? 1 : has_drop ? 2 : 0;
  if (TM(r, T_FW)) crit += 5.0;  /* Critical_Gain: CriticalStrike_ChanceFlat + 5 */
  if (GM(r, G_FORT)) agility += 4.0 + 2.0 * LEVEL;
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
  r->crit = crit; r->rating = rating; r->haste = haste; r->aspd = aspd;
  r->magic_add = magic_add; r->phys_add = phys_add; r->armor_pen = armor_pen;
  r->auto_pct = auto_pct; r->attack_potency = attack_potency;
  r->spell_crit = spell_crit; r->spell_mult = spell_mult;
  r->cd_temp = cd_temp; r->flat_cdr = flat_cdr; r->luck = luck; r->mana_max = mana_max; r->mana_regen = stat * 0.80;
  r->cast_lock = cast_lock; r->hp = hp;
  /* incoming layer: E005 armour 1 + 0.1 AGI + items (udef 1); Primalist Ring 0.5% Physical Type per HP regen */
  double regen_stat = inc_sheet_finish(r, hp);
  r->armor_hero = (1.0 + 0.1 * agility) + r->item_armor;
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
#define NSTAT 20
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
  }
}
#endif
"""
KERNEL = (KERNEL.replace("@INC_HEAD@", INC.INC_HEAD + "#define NINC %d\n" % INC.NINC + INC.spell_code("rogue"))
          .replace("@INC_ROW_FIELDS@", INC.INC_ROW_FIELDS).replace("@INC_ST_FIELDS@", INC.INC_ST_FIELDS)
          .replace("@INC_C1@", INC.INC_C1).replace("@INC_C2@", INC.INC_C2))
KERNEL = KERNEL.replace("#pragma OPENCL FP_CONTRACT OFF\n", "#pragma OPENCL FP_CONTRACT OFF\n" + AP.C, 1)

SPECIAL_BITS = {
    "I0BR": 0, "I07O": 1, "I0JO": 2, "I0QT": 3, "tlum": 4, "I0JA": 5, "I096": 6, "I03C": 7, "I00L": 8,
    "I00Y": 9, "I07P": 10, "I048": 11, "I0FW": 12, "I0AV": 13, "I0RA": 14, "I0RB": 15, "I0RC": 16, "I0R9": 17,
    "I0QN": 18, "I052": 19, "I07Y": 20, "I055": 21,
}
TALENT_BITS = {
    "I0JX": 0, "I0JU": 1, "I0QE": 2, "I0QF": 3, "I0JV": 4, "I0JS": 5, "I0JT": 6, "I0QG": 7, "I0IP": 8,
    "I0QC": 9, "I0JQ": 10, "I04V": 11, "I0JR": 12, "I0QD": 13, "I0JW": 14, "I0IR": 15, "I0IT": 16,
    # rogue.IGNORED_TALENTS: no effect on the fight
    "I049": 20, "I0MD": 21, "I0MC": 22,
}
GLYPH_BITS = {"I0H3": 20, "I0EN": 17, "I0H4": 18, "I0HB": 19, "I0H5": 16, "I0AV": 0, "I0JA": 1, "I07B": 2, "I0EK": 3, "I0HC": 4, "I0OF": 5, "I0EJ": 6, "I0GZ": 7, "I0H0": 8, "I0H6": 9}
NO_EFFECT = frozenset()
SPECS = {"subtlety": 0, "combat": 1}
# Part B (2026-12-23): every build runs the direct path (Stealth's 30% evasion and the items' hit factors decide the
# landed dummy hits); -DINC_OFF=1 replays the Part-A fixtures. Class reader of the layer: Vanish (evaded attacks).
INCOMING_TALENTS = frozenset({"I0QG"})
INCOMING_ITEMS = INC.INCOMING_ITEMS
MODEL_FIX_ITEMS = frozenset({"I07W", "I08P", "I06O", "I041", "I0DC", "ram1", "I0HH", "I09E", "I0HR", "I06K", "I07U",
                             "I07Y", "I055", "lgdh", "I08J", "I04F", "I0TM"})
MODEL_FIX_GLYPHS = frozenset({"I0H6"})

# Level-15 Rogue E005 (map 2.5.2c)
LEVEL = 15
BASE_STR = int(10 + (LEVEL - 1) * 1)
BASE_AGI = int(30 + (LEVEL - 1) * 3)
BASE_INT = int(10 + (LEVEL - 1) * 1)
BASE_HP = 250.0
WHITE_BASE = 31.0


def level_stats(LEVEL: int) -> list:
    """[INT, STR, AGI] of the hero's sheet without items at a level."""
    BASE_STR = int(10 + (LEVEL - 1) * 1)
    BASE_AGI = int(30 + (LEVEL - 1) * 3)
    BASE_INT = int(10 + (LEVEL - 1) * 1)
    return [float(BASE_INT), float(BASE_STR), float(BASE_AGI)]


SWING = 1.70
HERO_CLASS = "Rogue"
TALENT_NAMES = {
    "I0JX": "Phantom Assassin", "I0JU": "Find Weakness", "I0QE": "Shadow Dance", "I0QF": "Honor Among Thieves",
    "I0JV": "Combat Potency", "I0JS": "Paranoia", "I0JT": "Subterfuge", "I0QG": "Vanish", "I0IP": "Coup de Grace",
    "I0QC": "Nightstrike", "I0JQ": "Surprise Attack", "I04V": "Killing Spree", "I0JR": "Dirty Tricks",
    "I049": "Cheap Shot", "I0QD": "Hidden Blades", "I0JW": "Marked for Death", "I0IR": "Elaborate Planning",
    "I0IT": "Shuriken Storm",
}
IGNORED_TALENTS = frozenset({"I049", "I0MD", "I0MC"})
_HEALTH_LINE = re.compile(r"^\+\s*(\d+)\s+Health\s*$", re.I | re.M)
STRIKE = {"subtlety": "Sinister Strike", "combat": "Dispatch"}
LAYER_SOURCES = ("Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard", "Bloodlord's Regalia",
                 "Ice Cleaver", "Dark Ranger's Longbow", "Saberclaws", "Glyph of Blood Violence", "Sigil of Al'ar",
                 "Black Raven", "Signet of the Swarm", "Signet of the Swarm (DISEASE)", "Crown of the Scourgelord",
                 "Sinister Deathblade")


def rogue_tables(space, items, sources) -> dict:
    """class_cl.character_tables with the agility primary fold and the rogue per-piece columns."""
    from sunken_sim import shadow
    from sunken_sim.stacking import stack_fields

    t = C.character_tables(space, items, sources, SPECIAL_BITS, TALENT_BITS, GLYPH_BITS, NO_EFFECT,
                           [*level_stats(C.hero_level()), float(BASE_HP)], "Rogue")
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
        ]
    t["fold"] = np.ascontiguousarray(fold.reshape(-1))
    t["pal"] = np.ascontiguousarray(pal.reshape(-1))
    t.update(INC.inc_tables(space, items))
    return t


class RogueCL(C.ExactCL):
    hero = "rogue"
    PYTHON = False  # sunken_sim.rogue fight model removed 2026-12-23 (Part A): fixtures + report mode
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
                 "magic_add", "phys_add", "hp", "mana_max", "mana_regen", "galactic", "cd_temp", "flat_cdr", "armor_pen")
    NSRC, MAXA = 34, 160

    @property
    def SOURCE_NAMES(self):  # noqa: N802 - the class attribute of the other engines
        return ("Автоатака", STRIKE[self.spec], "Shadowstep", "Fan of Knives", "Rupture", "Vendetta", "Paranoia",
                "Hidden Blades", "Coup de Grace", "Всплеск огня", "Sulfuras", "Sulfuras (удар)", *LAYER_SOURCES) + INC.EX_SOURCES

    @property
    def ACTION_NAMES(self):  # noqa: N802
        return ("Inspect", "Vendetta", "Shadowstep", "Stealth", STRIKE[self.spec], "Fan of Knives")

    @staticmethod
    def module():
        raise RuntimeError("rogue: the Python fight model was removed (2026-12-23)")

    def tables(self, space, items, sources):
        return rogue_tables(space, items, sources)

    def timeline_key(self, build):
        # rogue.simulate has no fight cache: every trial is scored on its own points
        from dataclasses import fields

        return tuple((f.name, getattr(build, f.name)) for f in fields(build) if f.name.endswith("_points"))


oracle = C.oracle
parity = C.parity
parity_full = C.parity_full
random_builds = C.random_builds
self_check = C.self_check
