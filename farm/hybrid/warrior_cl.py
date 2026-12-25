"""Exact float64 OpenCL kernel for Warrior fights (Protection, Arms, Fury).

One work-item scores one fight: unrank the six items (or take explicit pieces), fold the sheet like
the removed ``sunken_sim.warrior.stats_of`` (strength primary, Titan's Grip stats, typed adds, luck and health from
tooltips) and run ``warrior.simulate`` (the 2026-12-18 rework on the map's triggers) with its Ledger sums in
insertion order: Enrage as an expiry buff (expected mass), Double Time on the previous ability's cooldown,
Slaughterhouse on critical strikes, Demolish on Physical Type spells, the Whirlwind cleave as an ENHANCED share of
the dealt attack damage. ``warrior.simulate`` has no timeline cache, so every row is its own fight. The Python model was removed on 2026-12-18
after bit-exact parity (bare scan, talents / glyphs / ESC points, every item, reports, top-150 refine):
farm/hybrid/fixtures/warrior.json holds the frozen fights.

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
/* spec: 0 protection, 1 arms, 2 fury */
#ifndef SPEC
#define SPEC 1
#endif
/* REPORT 1: the report kernel also keeps the final fight state (sources in Ledger order, casts, mana) */
#ifndef REPORT
#define REPORT 0
#endif
/* INC_OFF 1: the removed sunken_sim.warrior (no incoming hits, no hero health, no direct path) */
#ifndef INC_OFF
#define INC_OFF 0
#endif
#define MAXA 160
#define SP_PROT (SPEC == 0)
#define SP_ARMS (SPEC == 1)
#define SP_FURY (SPEC == 2)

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
#define S_WWI  (1UL<<14)   /* I0NX: Whirlwind x 1.25 */
#define S_BTI  (1UL<<15)   /* I0NY: Bloodthirst's strike x 1.50 */
#define S_SUNI (1UL<<16)   /* I0NQ: Sunder Armor's penetration */
#define S_SILM (1UL<<17)
#define S_VOID (1UL<<18)   /* Voidseeker Hood I07Y: Magical Type damage ignores 2 armour */
#define S_ICLV (1UL<<19)   /* Iron Cleaver I055: Physical Type damage ignores 3 armour (attacks have no type) */
@INC_HEAD@

#define T_SHOCK (1u<<0)
#define T_RELENT (1u<<1)
#define T_PAIN (1u<<2)
#define T_TITAN (1u<<3)
#define T_SUNDER (1u<<4)
#define T_RAGE (1u<<5)
#define T_STORM (1u<<6)    /* Bladestorm I07G: the direct path (attacks against the warrior) */
#define T_SLAUGHTER (1u<<7)
#define T_DOUBLE (1u<<8)
#define T_BRUTAL (1u<<9)
#define T_WARCRY (1u<<10)
#define T_WMASTER (1u<<11)
#define T_DEMOLISH (1u<<12)
#define T_THIRST (1u<<13)  /* Thirst for Battle I0HI: the direct path (lifesteal) */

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

/* Ledger order: the 8 seeded sources, then first writes */
#define N_AUTO 0
#define N_BT 1
#define N_BTS 2
#define N_WW 3
#define N_CLEAVE 4
#define N_DEMO 5
#define N_SHOCK 6
#define N_SPLASH 7
#define N_SULF 8
#define N_ECHO 9
#define N_REFL 10
#define N_SUNS 11
#define N_SOD 12
#define N_EVADE 13
#define N_BLOOD 14
#define N_ICE 15
#define N_LBOW 16
#define N_SABER 17
#define N_BV 18
#define N_SIGIL 19
#define N_RAVEN 20
#define N_SWARM 21
#define N_SWARMD 22
#define N_SCOURGE 23
#define N_DBLADE 24
#define N_RAGE 25   /* unused source slot kept for the report layout */
#define N_SPARE 26

/* damage kinds (PreDamage_Increase / ArmorDamage_Increase) */
#define K_ATTACK 0  /* IsDamageAttack, no type: the auto attack, Bloodthirst's strike (ATTACK_TYPE_MELEE) */
#define K_PHYS 1    /* Physical Type spell: Whirlwind, Bloodthirst, Demoralizing Shout, Shockwave */
#define K_MAGIC 2   /* Magical Type spell: the Sulfuras splash */
#define K_PLAIN 3   /* untyped spell: the Fire Orb splash */

/* buttons (host ACTION_NAMES) */
#define B_SHOUT 0
#define B_WW 1
#define B_BT 2
#define B_DEMO 3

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
  double en_e[BS + 1], en_m[BS + 1]; int en_n; double en_t, en_lo;  /* Enrage B07F */
  double ch_e[MAXT][BS + 1], ch_m[MAXT][BS + 1]; int ch_n[MAXT]; double ch_t[MAXT], ch_lo[MAXT];  /* Chill */
  double ready[4];
  double mana, mana_time, lm, shout_until, demo_until, rage_next, er_t;
  double taken[4], plain, tk2[4], tk4[4], plain2, plain4;
  double enrage_p, enrage_dur, enrage_amp, relentless, cleave_p, double_p, slaughter, arms_mult;
  int last_cast, bt_flag, armed, status, direct, targets;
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

/* ---- expiry_buff._Buff (Enrage, Chill): the removed sunken_sim.warrior._Buff ---- */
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
#define EN_ARGS(s) (s)->en_e, (s)->en_m, &(s)->en_n, &(s)->en_t, &(s)->en_lo
#define EN_MASS(s, now) bmass((s)->en_e, (s)->en_m, (s)->en_n, (s)->en_t, (s)->en_lo, now)
#define CH_ARGS(s, t) (s)->ch_e[t], (s)->ch_m[t], &(s)->ch_n[t], &(s)->ch_t[t], &(s)->ch_lo[t]
#define CH_MASS(s, t, now) bmass((s)->ch_e[t], (s)->ch_m[t], (s)->ch_n[t], (s)->ch_t[t], (s)->ch_lo[t], now)

/* Ancient Voodoo Doll: the debuffs on dummy t the kernel tracks (Chill from items) */
double cls_buffs(const Row* r, St* s, int t, double now) {
  double n = ((r->imask & (I_FORB | I_ICLE)) || INC2(r, I2_COLD)) ? CH_MASS(s, t, now) : 0.0;
  if (now < s->demo_until) n += 1.0;  /* Demoralizing Shout: cripple A0M2 -> B07G 5 s */
  return n;
}

/* DamageIncrease_Amount: Brutality +0.25 below 40% target health (+ the layer's entries on the direct path) */
double pool_at(const Row* r, St* s, int t, double when) {
  double p = (TM(r, T_BRUTAL) && target_hp(when) < 0.40) ? 1.0 + 0.25 : 1.0;
  if (!s->direct) return p;
  if (!((r->imask & I_GIANT) || r->pool_flat != 0.0 || r->voodoo != 0.0 || s->dinc != 0.0)) return p;
  return p + (pool_of(r, s, t, when, 15.0) - 1.0);
}

/* the armour factor of kind k on dummy t (direct path: Apocalypse's faerie fires mix armour 13 / 11 in) */
double taken_of_a(const Row* r, const St* s, int k, int t, double now) {
  if (!s->direct || !(r->imask & I_APOC)) return s->taken[k];
  double w2, w4;
  inc_apoc_w(r, s, t, now, &w2, &w4);
  return (1.0 - w2 - w4) * s->taken[k] + w2 * s->tk2[k] + w4 * s->tk4[k];
}
double taken_of(const Row* r, const St* s, int k, int t, double now) { return inc_arm(r, t, taken_of_a(r, s, k, t, now)); }
double plain_of_a(const Row* r, const St* s, int t, double now) {
  if (!s->direct || !(r->imask & I_APOC)) return s->plain;
  double w2, w4;
  inc_apoc_w(r, s, t, now, &w2, &w4);
  return (1.0 - w2 - w4) * s->plain + w2 * s->plain2 + w4 * s->plain4;
}
double plain_of(const Row* r, const St* s, int t, double now) { return inc_arm(r, t, plain_of_a(r, s, t, now)); }

/* EnragedRegen_Damage: 0.10, x 1.5 below 40% health (direct path), x 1.5 with Berserker Rage (enrage_amp) */
double enr_amp(St* s) {
  if (s->direct && s->hp_on && hero_ratio(s, 0.0) < 0.40) return s->enrage_amp * 1.50;
  return s->enrage_amp;
}

/* AttackSpeed_Stat with Enrage on (e = 1) or off: Fury +0.15 (Attack_Speed_Tooltip), Battle Frenzy, crit AS */
double speed_of(const Row* r, St* s, double now, double e) {
  double speed = r->aspd + ap_bonus(&s->ap, now);
  if (SP_FURY) speed += 0.15 * e;
  speed = (-0.8 >= speed) ? -0.8 : speed;
  return (4.0 <= speed) ? 4.0 : speed;
}

double state_amount(const Row* r, St* s, int kind, double raw, double pot_scale, int t, double when, double e) {
  double amount = raw + r->potency * pot_scale;
  amount *= pool_at(r, s, t, when);
  if (kind == K_PHYS) {
    double bonus = 1.0 + r->phys_add;
    if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(when);
    amount *= bonus;
  } else if (kind == K_MAGIC) {
    double bonus = 1.0 + r->magic_add;
    if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(when);
    if (r->mask & S_TLUM) bonus += 0.05 + 0.005 * WMAST(r, s);
    amount *= bonus;
  } else if (kind == K_ATTACK) {
    double increase = 1.0 + s->relentless + atk_inc(r, s, when);
    if (TM(r, T_TITAN)) increase += speed_of(r, s, when, e);
    amount *= increase;
  }
  amount *= 1.0 + enr_amp(s) * e;
  if (r->glass) amount *= 1.15;
  double chance = r->crit + (SP_FURY ? 10.0 * e : 0.0);
  double mult;
  if (kind == K_ATTACK) mult = 2.0 + r->rating;
  else if (kind == K_PHYS && TM(r, T_DEMOLISH)) mult = 1.40 + r->rating;
  else if (kind == K_MAGIC && r->spell_crit) mult = r->spell_mult + r->rating;
  else return amount;
  double c = (100.0 <= chance) ? 100.0 : chance;
  c = ((0.0 >= c) ? 0.0 : c) / 100.0;
  /* Slaughterhouse: + 15 + 2 AGI to a critical strike before the multiplier */
  return amount * (1.0 + c * (mult - 1.0)) + c * s->slaughter * mult;
}

void damage_mana(const Row* r, St* s, double count) {
  if (r->damage_mana_pct != 0.0) {
    double v = s->mana + r->damage_mana_pct * r->mana_max * count;
    s->mana = (v < r->mana_max) ? v : r->mana_max;
  }
}

/* expected damage of one instance on dummy t (Enrage on with its mass), added count times */
double hit_one(const Row* r, St* s, int name, int kind, double raw, double pot_scale, int t, double when, double count) {
  double m = EN_MASS(s, when);
  double amount = state_amount(r, s, kind, raw, pot_scale, t, when, 0.0);
  if (m > 0.0) amount = (1.0 - m) * amount + m * state_amount(r, s, kind, raw, pot_scale, t, when, 1.0);
  double execute = exec_factor(r, when);
  double dealt = amount * taken_of(r, s, kind, t, when) * execute;
  if (s->direct) dealt *= INC_MALLET(r, kind == K_PLAIN);
  add_src(s, name, dealt * count);
  if (s->direct) {
    inc_bv(s, t, when, count);
    if (kind == K_PHYS) inc_apoc(r, s, t, when, 0, count);
    if (kind == K_MAGIC) inc_apoc(r, s, t, when, 1, count);
    if (s->hp_on) inc_dealt(r, s, when, dealt, count);
  }
  return dealt;
}

/* count instances spread over the dummies: the Python model adds them as one count on dummy 0 */
double hit(const Row* r, St* s, int name, int kind, double raw, double pot_scale, double when, int spread, double count) {
  if (!s->direct || !spread) return hit_one(r, s, name, kind, raw, pot_scale, 0, when, count);
  double d0 = 0.0;
  for (int t = 0; t < s->targets; t++) {
    double d = hit_one(r, s, name, kind, raw, pot_scale, t, when, count / (double)s->targets);
    if (t == 0) d0 = d;
  }
  return d0;
}

/* Every warrior attack: the Whirlwind cleave (ENHANCED share of the dealt damage, the other dummies) */
void attack_after(const Row* r, St* s, double dealt, double when) {
  if (s->targets > 1 && s->cleave_p > 0.0) {
    double ratio = 0.40 + ((s->ready[B_WW] > when) ? 0.10 : 0.0);
    if (!s->direct) {
      double amount = s->cleave_p * ratio * dealt * INC_ENH(s->plain);
      add_src(s, N_CLEAVE, amount * (double)(s->targets - 1));
    } else {
      for (int t = 1; t < s->targets; t++) {
        double amount = s->cleave_p * ratio * dealt * INC_ENH(plain_of(r, s, t, when));
        add_src(s, N_CLEAVE, amount);
        inc_bv(s, t, when, s->cleave_p);
      }
    }
    damage_mana(r, s, s->cleave_p * (double)(s->targets - 1));
  }
}

double dcs(const Row* r, const St* s, double now) {
  double value = 25.0 + 0.75 * r->str + r->damage;
  if (now < s->shout_until) {
    if (TM(r, T_WARCRY)) value += 15.0 + 20.0 * 1.0;
    else value += 10.0 + 15.0 * 1.0;
  }
  return value;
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

double cooldown_of(double base, const Row* r) {
  double v = (base * r->cd_temp - (r->flat_cdr + inc_flat(r, base))) / (1.0 + r->haste);
  return (v > 0.5) ? v : 0.5;
}

/* Cooldown from the press; Double Time at the effect: 20% x Luck, the previous ability's cooldown ends */
double cast(const Row* r, St* s, int name, double now, double base_cd, double cost) {
#if REPORT
  if (s->nact < MAXA) { s->act_t[s->nact] = now; s->act_id[s->nact] = name; }
  s->nact++;
#endif
  if (s->direct) inc_cast(r, s, now, name);
  if (s->direct && s->hp_on) { s->tnow = now; cast_heal(r, s, now, cost); dinc_update(r, s); }
  if (r->mask & S_SULF) s->armed = 1;
  double cd = cooldown_of(base_cd, r);
  s->ready[name] = now + cd;
  if (s->double_p > 0.0) {
    double effect = now + CAST_POINT;
    int last = s->last_cast;
    if (last >= 0 && s->ready[last] > effect) s->ready[last] = s->ready[last] - s->double_p * (s->ready[last] - effect);
    s->last_cast = name;
  }
  return now + (CAST_POINT + CAST_BACKSWING) + r->cast_lock;
}

double attack_interval(const Row* r, St* s, double now) {
  double swing = 1.85 * ((r->mask & S_GALA) ? 1.20 : 1.0);
  if (s->direct && (r->imask & I_BHOWL)) swing *= 1.0 - (1.0 - hero_ratio(s, now)) * 0.30;
  if (TM(r, T_TITAN)) return swing;  /* Attack_Speed_Tooltip: the cooldown stays at the base */
  double m = SP_FURY ? EN_MASS(s, now) : 0.0;
  double speed = speed_of(r, s, now, 0.0);
  double bm = (s->direct && (r->imask & I_BMASK)) ? 0.28 * bm_active(s, now) : 0.0;
  if (m > 0.0 || bm != 0.0) {
    double v = speed + 0.15 * m;
    if (bm != 0.0) v += bm;
    v = (-0.8 >= v) ? -0.8 : v;
    speed = (4.0 <= v) ? 4.0 : v;
  }
  return swing / (1.0 + speed);
}

/* Enraged Regeneration's regeneration while Enrage is up: 0.75% max HP per second (x 1.5 below 40% health, x 1.5 with
 * Berserker Rage) in the hero's HealthRegen_Sum: Titan's Breastplate disables it, Cursed Skull turns it into damage */
void enrage_regen(const Row* r, St* s, double t) {
  double dt = t - s->er_t;
  s->er_t = t;
  if (!s->hp_on || dt <= 0.0 || (r->imask & I_TITAN)) return;
  double m = EN_MASS(s, t);
  if (m <= 0.0) return;
  double rate = 0.0075 * s->hp_max;
  if (hero_ratio(s, t) < 0.40) rate *= 1.50;
  if (TM(r, T_RAGE)) rate *= 1.50;
  hp_add(s, ((r->imask & I_CSKULL) ? -rate : rate) * m * dt);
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
    double bonus = 1.0 + r->phys_add;
    if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(when);
    amount *= bonus;
  }
  double m = EN_MASS(s, when);
  amount *= 1.0 + enr_amp(s) * m;
  if (r->glass) amount *= 1.15;
  if (magical_type == 1 && r->spell_crit) {
    double chance = r->crit + (SP_FURY ? 10.0 * m : 0.0);
    double c = (100.0 <= chance) ? 100.0 : chance;
    c = ((0.0 >= c) ? 0.0 : c) / 100.0;
    double mult = r->spell_mult + r->rating;
    amount = amount * (1.0 + c * (mult - 1.0)) + c * s->slaughter * mult;
  }
  int k = (magical_type == 1) ? K_MAGIC : (magical_type == 2) ? K_PHYS : K_PLAIN;
  double tk = na ? 1.0 : (magical_type == 0) ? plain_of(r, s, t, when) : taken_of(r, s, k, t, when);
  double dealt = amount * tk * exec_factor(r, when) * INC_MALLET(r, magical_type == 0 && INC_HERO_PLAIN(name)) * count;
  if (dealt != 0.0) add_src(s, name, dealt);
  if (INC_PROC_DMG(name)) inc_bv(s, t, when, count);
  damage_mana(r, s, count);
  if (s->hp_on) inc_dealt(r, s, when, dealt / count, count);
}
void cls_chill(const Row* r, St* s, int t, double when, double p) {
  inc_ice(r, s, t, when, p, 0);
  bmaybe(CH_ARGS(s, t), when, 4.0, p, p);
}
/* Bladestorm I07G (PreDamage_Enemies, attacks against the warrior): Whirlwind's remaining cooldown - 0.20 s */
void cls_attacked(const Row* r, St* s, int j, double now, double m) {
  (void)j;
  if (!s->direct || m <= 0.0) return;
  if (TM(r, T_STORM) && s->ready[B_WW] > now) {
    double v = s->ready[B_WW] - 0.20 * m;
    s->ready[B_WW] = (v > now) ? v : now;
  }
}
/* Enraged Regeneration: any damage the warrior takes, 6% x Luck (PreDamage_Enemies Func012... 1==1 block) */
void cls_taken(const Row* r, St* s, double now, double m, double axe) {
  (void)r; (void)axe;
  if (!s->direct || m <= 0.0) return;
  double p = chance01(0.06 * s->lm) * ((m < 1.0) ? m : 1.0);
  if (p > 0.0) bmaybe(EN_ARGS(s), now, s->enrage_dur, p, p);
}
void cls_evade(const Row* r, St* s, int j, double now, double evaded) { (void)r; (void)s; (void)j; (void)now; (void)evaded; }
double cls_hit(const Row* r, St* s, double now) { (void)r; (void)s; (void)now; return 1.0; }
/* hooks of the code attacks' item effects (inc_code_flush) */
double cls_dcs(const Row* r, const St* s, double when) { (void)s; (void)when; return dcs(r, s, when); }
double cls_enh(const Row* r, St* s, int t, double when) { return INC_ENH(plain_of(r, s, t, when)); }

double cls_primary(const Row* r) { return r->str; }
void cls_lifesteal(const Row* r, St* s, double amount) { (void)r; (void)s; (void)amount; }
double cls_heal_flat(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
double cls_heal_mod(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
void cls_own_heal(const Row* r, St* s, double total) { (void)r; (void)s; (void)total; }

@INC_C2@

/* Thirst for Battle I0HI: Lifesteal_Flat + 5 + 2% max HP on every attack (a lifesteal heal, below full health) */
void thirst_flat(const Row* r, St* s, double now) {
  if (TM(r, T_THIRST) && s->hp_on && hero_ratio(s, now) < 1.0) heal_plain(s, 5.0 + 0.02 * s->hp_max);
}

void cls_on_code(const Row* r, St* s, int t, double when, double own, double echo, double stab, double crit, double dealt) {
  (void)own; (void)crit; (void)dealt;
  /* the echo and the stab: the Whirlwind cleave, Enrage, Thirst for Battle's flat heal (Bloodthirst's strike: fight) */
  double n = echo + stab;
  if (n <= 0.0) return;
  if (s->targets > 1 && s->cleave_p > 0.0) {
    double ratio = 0.40 + ((s->ready[B_WW] > when) ? 0.10 : 0.0);
    for (int u = 0; u < s->targets; u++) {
      if (u == t) continue;
      add_src(s, N_CLEAVE, s->cleave_p * ratio * dealt * INC_ENH(plain_of(r, s, u, when)));
      inc_bv(s, u, when, s->cleave_p * n);
    }
    damage_mana(r, s, s->cleave_p * n * (double)(s->targets - 1));
  }
  if (s->enrage_p > 0.0) { double q = chance01(s->enrage_p * n); bmaybe(EN_ARGS(s), when, s->enrage_dur, q, q); }
  if (TM(r, T_THIRST) && s->hp_on && hero_ratio(s, when) < 1.0) heal_plain(s, (5.0 + 0.02 * s->hp_max) * n);
  damage_mana(r, s, echo);
}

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
  for (int id = 0; id < 8; id++) { s.seen |= 1UL << id; s.ord[s.nord++] = id; s.src[id] = 0.0; }
  s.status = 0; s.direct = !INC_OFF;
  s.lm = 1.0 + r->luck;
  const int targets = r->targets;
  s.targets = targets;
  const double lm = 1.0 + r->luck;
  /* ArmorDamage_Increase: items and Sunder (+4 Fury / +2) on attacks; Sunder on Physical Type (+4 Arms / +2) */
  const int sunder = TM(r, T_SUNDER) || (r->mask & S_SUNI);
  const double sunder_attack = sunder ? (SP_FURY ? 4.0 : 2.0) : 0.0;
  const double sunder_phys = sunder ? (SP_ARMS ? 4.0 : 2.0) : 0.0;
  for (int d = 0; d < 3; d++) {
    double a = 15.0 - 2.0 * (double)d;
    double t0 = armor_mult(a - (r->armor_pen + sunder_attack));
    double t1 = armor_mult(a - sunder_phys);
    double t2 = armor_mult(a);
    if (!INC_OFF) {
      /* Iron Cleaver (Physical Type, 3; attacks have no type) / Voidseeker (Magical Type, 2) on top: m(A-p1) m(A-p2) / m(A) */
      if (r->mask & S_ICLV) { t1 = t1 / armor_mult(a) * armor_mult(a - 3.0); }
    }
    double t_mag = (!INC_OFF && (r->mask & S_VOID)) ? armor_mult(a) / armor_mult(a) * armor_mult(a - 2.0) : t2;
    double* tk = (d == 0) ? s.taken : (d == 1) ? s.tk2 : s.tk4;
    tk[K_ATTACK] = t0; tk[K_PHYS] = t1; tk[K_MAGIC] = t_mag; tk[K_PLAIN] = t2;
    if (d == 0) s.plain = t2; else if (d == 1) s.plain2 = t2; else s.plain4 = t2;
  }
  s.enrage_p = chance01((TM(r, T_TITAN) ? 0.30 : 0.10) * lm);
  s.enrage_dur = TM(r, T_RAGE) ? 6.0 : 4.0;
  s.enrage_amp = 0.10 * (TM(r, T_RAGE) ? 1.50 : 1.0);
  s.relentless = TM(r, T_RELENT) ? chance01(0.25 * lm) * 0.80 : 0.0;
  s.cleave_p = chance01((30.0 + 5.0 * 1.0) / 100.0 * lm);
  s.double_p = TM(r, T_DOUBLE) ? chance01(0.20 * lm) : 0.0;
  s.slaughter = TM(r, T_SLAUGHTER) ? 15.0 + 2.0 * r->agi : 0.0;
  {
    double mm = TM(r, T_WMASTER) ? 1.40 : 1.00;
    s.arms_mult = SP_ARMS ? (1.0 + (0.10 + 0.006 * r->mastery) * mm) : 1.0;
  }
  s.en_n = 0; s.en_t = 0.0; s.en_lo = INFINITY;
  for (int t = 0; t < MAXT; t++) { s.ch_n[t] = 0; s.ch_t[t] = 0.0; s.ch_lo[t] = INFINITY; }
  s.ready[B_SHOUT] = 0.0; s.ready[B_WW] = 0.0; s.ready[B_BT] = 0.0; s.ready[B_DEMO] = SP_ARMS ? 0.0 : FIGHT;
  s.last_cast = -1; s.bt_flag = 0; s.armed = 0; s.shout_until = -1.0; s.demo_until = -1.0;
  s.rage_next = (!INC_OFF && TM(r, T_RAGE)) ? 1.0 : FIGHT; s.er_t = 0.0;
  s.mana = r->mana_max; s.mana_time = 0.0;
  ap_init(&s.ap, GM(r, G_FREN) ? frenzy_chance(r->luck) : 0.0, (r->mask & S_SILM) ? SILENT_AS : 0.0,
          (r->mask & S_SILM) ? SILENT_DUR : 0.0);
  /* the hits always matter: Enraged Regeneration (6% x Luck per damage taken), its damage below 40% health */
  inc_init(r, &s, targets, 1, 1);
  s.bv_g = GM(r, G_BV) ? 1 : 0;
  s.bv_on = INC_BV_ON(r, s.bv_g);
#if INC_OFF
  s.hits_on = 0; s.hp_on = 0;
#endif
  const double shout_cd = 10.0 - (SP_PROT ? 2.0 : 0.0);
  const double demo_cd = 10.0 - (SP_PROT ? 2.0 : 0.0);
  const int sulf = (r->mask & S_SULF) != 0;
  int hit_j = -1, hit_k = -1;
  double next_attack = 0.0, busy = 0.0;
  int guard = 0;
  if (s.direct) inc_start(r, &s);
  while (1) {
    guard += 1;
    if (guard > 200000) break;
    if (s.status) break;
    if (s.direct) {
      inc_bv_flush(r, &s, r->str, 0);
      if (X3(r, X3_I0SP)) {  /* Butterfly: the Luck grows */
        s.enrage_p = chance01((TM(r, T_TITAN) ? 0.30 : 0.10) * s.lm);
        s.relentless = TM(r, T_RELENT) ? chance01(0.25 * s.lm) * 0.80 : 0.0;
        s.cleave_p = chance01((30.0 + 5.0 * 1.0) / 100.0 * s.lm);
        s.double_p = TM(r, T_DOUBLE) ? chance01(0.20 * s.lm) : 0.0;
      }
      /* Chromatic Hourglass: Q = Bloodthirst A0CS */
      s.ready[B_BT] = inc_hourglass(r, &s, s.last_w, s.ready[B_BT], cooldown_of(6.0, r));
    }
    double moment = next_attack;
    if (s.ready[B_BT] < moment) moment = s.ready[B_BT];
    if (s.ready[B_WW] < moment) moment = s.ready[B_WW];
    if (s.ready[B_SHOUT] < moment) moment = s.ready[B_SHOUT];
    if (s.ready[B_DEMO] < moment) moment = s.ready[B_DEMO];
    double next_inc = FIGHT;
    if (s.direct && (s.hits_on || s.hp_on)) next_inc = inc_next(&s, targets, &hit_j, &hit_k);
    if (s.rage_next < next_inc) next_inc = s.rage_next;
    if (next_inc < moment) {
      if (next_inc >= FIGHT) break;
      s.tnow = next_inc;
      if (s.hp_on) { enrage_regen(r, &s, next_inc); regen_adv(r, &s, next_inc); }
      if (next_inc == s.rage_next) {
        /* Berserker Rage I08M: every 1 s in combat while at >= 10% health the warrior takes 5 + 5 x level (magic) */
        s.rage_next += 1.0;
        if (!s.hp_on || hero_ratio(&s, next_inc) >= 0.10) {
          if (s.hp_on) hp_add(&s, -(5.0 + 5.0 * LEVEL));
          taken_event(r, &s, next_inc, 1.0, 0.0);
          if (s.hp_on) dinc_update(r, &s);
        }
        continue;
      }
      inc_event(r, &s, next_inc, hit_j, hit_k, targets);
      continue;
    }
    if (moment >= FIGHT) break;
    if (s.direct) { s.tnow = moment; if (s.hp_on) { enrage_regen(r, &s, moment); regen_adv(r, &s, moment); } }
    if (moment < busy) {
      if (moment == next_attack) next_attack = busy;
      else if (moment == s.ready[B_BT]) s.ready[B_BT] = busy;
      else if (moment == s.ready[B_WW]) s.ready[B_WW] = busy;
      else if (moment == s.ready[B_SHOUT]) s.ready[B_SHOUT] = busy;
      else if (moment == s.ready[B_DEMO]) s.ready[B_DEMO] = busy;
      continue;
    }
    /* Priority: Battle Shout (keep up) > Whirlwind > Bloodthirst > Demoralizing Shout (Arms) */
    if (moment == s.ready[B_SHOUT]) {
      if (!pay(r, &s, 10.0, moment)) { s.ready[B_SHOUT] = moment + 0.25; continue; }
      s.shout_until = moment + CAST_POINT + 4.0;
      busy = cast(r, &s, B_SHOUT, moment, shout_cd, 10.0);
      next_attack = (next_attack >= busy) ? next_attack : busy;
      continue;
    }
    if (moment == s.ready[B_WW]) {
      if (!pay(r, &s, 15.0, moment)) { s.ready[B_WW] = moment + 0.25; continue; }
      double hit_t = moment + CAST_POINT;
      double raw = (65.0 * 1.0 - 10.0) + 0.75 * dcs(r, &s, hit_t);
      if (TM(r, T_PAIN)) raw += 0.50 * r->str;
      raw *= s.arms_mult;
      if (r->mask & S_WWI) raw *= 1.25;
      busy = cast(r, &s, B_WW, moment, 8.0, 15.0);
      hit(r, &s, N_WW, K_PHYS, raw, 1.0, hit_t, 1, (double)targets);
      damage_mana(r, &s, (double)targets);
      next_attack = (next_attack >= busy) ? next_attack : busy;
      continue;
    }
    if (moment == s.ready[B_BT]) {
      if (!pay(r, &s, 10.0, moment)) { s.ready[B_BT] = moment + 0.25; continue; }
      double hit_t = moment + CAST_POINT;
      double raw = 75.0 * 1.0 + 0.50 * dcs(r, &s, hit_t) + 0.05 * r->hp;
      if (TM(r, T_PAIN)) raw += 0.75 * r->str;
      raw *= s.arms_mult;
      busy = cast(r, &s, B_BT, moment, 6.0, 10.0);
      hit(r, &s, N_BT, K_PHYS, raw, 1.0, hit_t, 0, 1.0);
      damage_mana(r, &s, 1.0);
      if (s.direct && s.hp_on) {
        /* Bloodthirst heals the warrior 60 x rank - 20 + 0.5 DCS + 8% missing health (Healing Type, own) */
        s.tnow = hit_t;
        heal_ht(r, &s, (60.0 * 1.0 - 20.0) + (0.50 * dcs(r, &s, hit_t) + 0.08 * (s.hp_max - s.hp_health)), 1);
        dinc_update(r, &s);
      }
      if (TM(r, T_SHOCK)) {
        /* Shockwave: 0.15 x Bloodthirst_Damage, a line through the target: every dummy (they stand together) */
        hit(r, &s, N_SHOCK, K_PHYS, 0.15 * raw, 1.0, hit_t, 1, (double)targets);
        damage_mana(r, &s, (double)targets);
      }
      s.bt_flag = 1;
      next_attack = (next_attack >= busy) ? next_attack : busy;
      continue;
    }
    if (moment == s.ready[B_DEMO]) {
      if (!pay(r, &s, 10.0, moment)) { s.ready[B_DEMO] = moment + 0.25; continue; }
      double hit_t = moment + CAST_POINT;
      double raw = 20.0 + 0.25 * dcs(r, &s, hit_t) + 0.05 * r->hp;
      busy = cast(r, &s, B_DEMO, moment, demo_cd, 10.0);
      s.demo_until = hit_t + 5.0;
      if (TM(r, (1u<<25))) for (int t = 0; t < targets; t++) inc_stunned(r, &s, t, hit_t, 1.0, 0.0);  /* Hellscream I0FC: stun 0.5 s */
      hit(r, &s, N_DEMO, K_PHYS, raw, 1.0, hit_t, 1, (double)targets);
      damage_mana(r, &s, (double)targets);
      next_attack = (next_attack >= busy) ? next_attack : busy;
      continue;
    }
    if (moment == next_attack) {
      recover(r, &s, moment);
      double power = dcs(r, &s, moment);
      if (s.direct && (r->imask & I_SERA)) power += 0.01 * s.hp_max;  /* Blade of the Fallen Seraph */
      double crit_now = r->crit + (SP_FURY ? 10.0 * EN_MASS(&s, moment) : 0.0);
      int attacks = 1;
      if (s.bt_flag) {
        /* PreDamage_Heroes: the next warrior attack deals Bloodthirst's strike first (ATTACK_TYPE_MELEE attack) */
        s.bt_flag = 0;
        double extra = 20.0 + 20.0 * 1.0 + 0.75 * dcs(r, &s, moment);
        if (SP_FURY) extra += 15.0 + 2.0 * r->mastery;
        if (r->mask & S_BTI) extra *= 1.50;
        if (s.direct && (r->imask & I_SERA)) extra += 0.01 * s.hp_max;
        double dealt = hit(r, &s, N_BTS, K_ATTACK, extra, r->attack_potency, moment, 0, 1.0);
        damage_mana(r, &s, 1.0);
        attack_after(r, &s, dealt, moment);
        if (s.direct) {
          if (s.hp_on) thirst_flat(r, &s, moment);
          { int oc = (&s)->code_at; if (1) (&s)->code_at = 1;
          inc_on_attack(r, &s, 0, moment, 1.0, crit_now, 2.0 + r->rating, r->str, dcs(r, &s, moment));
          (&s)->code_at = oc; }
          inc_code(r, &s, 0, moment, 1.0, crit_now, 2.0 + r->rating, dealt, 0);  /* its on-attack item effects */
        } else ap_attack(&s.ap, moment, crit_now);
        attacks = 2;
      }
      double dealt = hit(r, &s, N_AUTO, K_ATTACK, power, r->attack_potency, moment, 0, INC_AUTO(r));
      {
        double gain = r->attack_mana + r->attack_mana_pct * r->mana_max;
        if (r->attack_mana_crit != 0.0) {
          double cc = (r->crit < 100.0) ? r->crit : 100.0;
          gain *= 1.0 + cc / 100.0;
        }
        double mv = s.mana + gain;
        s.mana = (mv < r->mana_max) ? mv : r->mana_max;
      }
      damage_mana(r, &s, 1.0);
      attack_after(r, &s, dealt, moment);
      if (s.direct) {
        if (s.hp_on) { attack_heal(r, &s, moment, dealt * INC_AUTO(r)); thirst_flat(r, &s, moment); }
        inc_on_attack(r, &s, 0, moment, INC_AUTO(r), crit_now, 2.0 + r->rating, r->str, power);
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
      if (r->mask & S_ORB) {
        hit(r, &s, N_SPLASH, K_PLAIN, 20.0 + 0.35 * r->str, 1.0, moment, 1, (double)targets);
        damage_mana(r, &s, (double)targets);
      }
      if (sulf) {
        if (s.armed) {
          s.armed = 0;
          hit(r, &s, N_SULF, K_MAGIC, r->str, 1.0, moment, 1, (double)targets);
          damage_mana(r, &s, (double)targets);
        }
        /* the echo: DAMAGE_TYPE_ENHANCED, no Potency, no pool, no type, no crit */
        double execute = exec_factor(r, moment);
        double echo = dcs(r, &s, moment) * INC_ENH(plain_of(r, &s, 0, moment)) * execute * (0.10 * (1.0 + r->luck));
        add_src(&s, N_ECHO, echo);
        if (s.direct) { inc_bv(&s, 0, moment, 0.10 * (1.0 + r->luck)); inc_echo(r, &s, moment, crit_now, 2.0 + r->rating, echo); }
      }
      ap_attack(&s.ap, moment, crit_now);
      /* Enrage: the dummy's bloodlust lands after the attacks of this moment (one try per attack instance) */
      if (s.enrage_p > 0.0)
        for (int k = 0; k < attacks; k++) bmaybe(EN_ARGS(&s), moment, s.enrage_dur, s.enrage_p, s.enrage_p);
      next_attack = moment + attack_interval(r, &s, moment);
      continue;
    }
    break;
  }
  if (s.status) { *status = s.status; return 0.0; }
  if (s.direct) inc_bv_flush(r, &s, r->str, 1);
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

/* warrior.stats_of(build) */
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
      if (u[10] > 0.0) { r->ex_thr[nexec] = u[9]; r->ex_pct[nexec] = u[10]; nexec++; }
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
  if (TM(r, T_TITAN)) { strength += 4.0 + LEVEL; agility += 4.0 + LEVEL; }
  if (TM(r, T_WMASTER)) mastery += 10.0;
  if (TM(r, T_DEMOLISH)) crit += 5.0;
  if (GM(r, G_FORT)) strength += 4.0 + 2.0 * LEVEL;
  if (GM(r, G_SUPR)) mastery += 20.0;
  if (GM(r, G_ANIM)) { crit += 12.0; rating += 0.15; }
  if (GM(r, G_MIND)) haste += 0.07;
  if (GM(r, G_UNSL) && !(mask & S_UNSI)) { magic_add += 0.18; phys_add += 0.18; }
  double agility_speed = 0.004 * agility;
  agility_speed = (1.0 <= agility_speed) ? 1.0 : agility_speed;
  double asum = aspd + agility_speed;
  asum = (-0.8 >= asum) ? -0.8 : asum;
  aspd = (4.0 <= asum) ? 4.0 : asum;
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
  /* incoming layer: O00F armour 4 + 0.1 AGI + items (udef 4); Primalist Ring 0.4% Physical Type per HP regen (STR hero) */
  double regen_stat = inc_sheet_finish(r, hp);
  r->armor_hero = (4.0 + 0.1 * agility) + r->item_armor;
  if (!INC_OFF && (r->imask & I_PRIM)) r->phys_add += 0.004 * regen_stat;
  if (!INC_OFF && TM(r, T_THIRST)) r->lifesteal += 0.08;  /* Thirst for Battle (AfterDamage_Global) */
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
KERNEL = (KERNEL.replace("@INC_HEAD@", INC.INC_HEAD + "#define NINC %d\n" % INC.NINC + INC.spell_code("warrior"))
          .replace("@INC_ROW_FIELDS@", INC.INC_ROW_FIELDS).replace("@INC_ST_FIELDS@", INC.INC_ST_FIELDS)
          .replace("@INC_C1@", INC.INC_C1).replace("@INC_C2@", INC.INC_C2))
KERNEL = KERNEL.replace("#pragma OPENCL FP_CONTRACT OFF\n", "#pragma OPENCL FP_CONTRACT OFF\n" + AP.C, 1)

SPECIAL_BITS = {
    "I0BR": 0, "I07O": 1, "I0JO": 2, "I0QT": 3, "tlum": 4, "I0JA": 5, "I096": 6, "I03C": 7, "I00L": 8,
    "I00Y": 9, "I07P": 10, "I048": 11, "I0FW": 12, "I0AV": 13, "I0NX": 14, "I0NY": 15, "I0NQ": 16,
    "I0QN": 17, "I07Y": 18, "I055": 19,
}
TALENT_BITS = {
    "I0I2": 0, "I01I": 1, "I02U": 2, "I07J": 3, "I0IU": 4, "I08M": 5, "I07G": 6, "I0O1": 7, "I0I7": 8,
    "I07I": 9, "I0FO": 10, "I0GR": 11, "I08I": 12, "I0HI": 13,
    # warrior.IGNORED_TALENTS: no effect on the fight
    "I0MD": 20, "I0MC": 21, "I0FJ": 22, "I08K": 23, "I0O2": 24, "I0FC": 25,
}
GLYPH_BITS = {"I0H3": 20, "I0EN": 17, "I0H4": 18, "I0HB": 19, "I0H5": 16, "I0AV": 0, "I0JA": 1, "I07B": 2, "I0EK": 3, "I0HC": 4, "I0OF": 5, "I0EJ": 6, "I0GZ": 7, "I0H0": 8, "I0H6": 9}
NO_EFFECT = frozenset()
SPECS = {"protection": 0, "arms": 1, "fury": 2}
# Part B (2026-12-18): every build runs the direct path (Enraged Regeneration: 6% x Luck on every damage the warrior
# takes, x 1.5 below 40% health); -DINC_OFF=1 replays the Part-A fixtures. Class readers of the layer: Bladestorm
# (attacks against the warrior), Berserker Rage (self-damage every second), Thirst for Battle (lifesteal), Bloodthirst's
# heal, the Enrage regeneration.
INCOMING_TALENTS = frozenset({"I07G", "I08M", "I0HI"})
INCOMING_ITEMS = INC.INCOMING_ITEMS
MODEL_FIX_ITEMS = frozenset({"I07W", "I08P", "I06O", "I041", "I0DC", "ram1", "I0HH", "I09E", "I0HR", "I06K", "I07U",
                             "I07Y", "I055", "lgdh", "I08J"})
MODEL_FIX_GLYPHS = frozenset({"I0H6"})

# Level-15 Warrior O00F (map 2.5.2c)
LEVEL = 15
BASE_STR = int(30 + (LEVEL - 1) * 3.0)
BASE_AGI = int(12 + (LEVEL - 1) * 1.2)
BASE_INT = int(8 + (LEVEL - 1) * 0.8)
BASE_HP = 300.0
WHITE_BASE = 25.0


def level_stats(LEVEL: int) -> list:
    """[INT, STR, AGI] of the hero's sheet without items at a level."""
    BASE_STR = int(30 + (LEVEL - 1) * 3.0)
    BASE_AGI = int(12 + (LEVEL - 1) * 1.2)
    BASE_INT = int(8 + (LEVEL - 1) * 0.8)
    return [float(BASE_INT), float(BASE_STR), float(BASE_AGI)]


SWING = 1.85
HERO_CLASS = "Warrior"
TALENT_NAMES = {
    "I0I2": "Shockwave", "I0HI": "Thirst for Battle", "I01I": "Relentless Strikes", "I02U": "Pain Train",
    "I07J": "Titan's Grip", "I0IU": "Sunder Armor", "I08M": "Berserker Rage", "I07G": "Bladestorm",
    "I0O1": "Slaughterhouse", "I0I7": "Double Time", "I07I": "Brutality", "I0FO": "Warcry", "I0FC": "Hellscream",
    "I0FJ": "Tenacity", "I0GR": "Weapons Master", "I08I": "Demolish", "I08K": "Battle Scars", "I0O2": "Living Shield",
}
IGNORED_TALENTS = frozenset({"I0MD", "I0MC", "I0FJ", "I08K", "I0O2", "I0FC"})
_HEALTH_LINE = re.compile(r"^\+\s*(\d+)\s+Health\s*$", re.I | re.M)


def warrior_tables(space, items, sources) -> dict:
    """class_cl.character_tables with the strength primary fold and the warrior per-piece columns."""
    from sunken_sim import shadow
    from sunken_sim.stacking import stack_fields

    t = C.character_tables(space, items, sources, SPECIAL_BITS, TALENT_BITS, GLYPH_BITS, NO_EFFECT,
                           [*level_stats(C.hero_level()), float(BASE_HP)], "Warrior")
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
        ]
    t["fold"] = np.ascontiguousarray(fold.reshape(-1))
    t["pal"] = np.ascontiguousarray(pal.reshape(-1))
    t.update(INC.inc_tables(space, items))
    return t


class WarriorCL(C.ExactCL):
    hero = "warrior"
    PYTHON = False  # sunken_sim.warrior fight model removed 2026-12-18 (Part A): fixtures + report mode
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
    SOURCE_NAMES = ("Автоатака", "Bloodthirst", "Bloodthirst (удар)", "Whirlwind", "Whirlwind (cleave)",
                    "Demoralizing Shout", "Shockwave", "Всплеск огня", "Sulfuras", "Sulfuras (удар)",
                    "Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard",
                    "Bloodlord's Regalia", "Ice Cleaver", "Dark Ranger's Longbow", "Saberclaws",
                    "Glyph of Blood Violence", "Sigil of Al'ar", "Black Raven", "Signet of the Swarm",
                    "Signet of the Swarm (DISEASE)", "Crown of the Scourgelord", "Sinister Deathblade", "-", "-") + INC.EX_SOURCES
    ACTION_NAMES = ("Battle Shout", "Whirlwind", "Bloodthirst", "Demoralizing Shout")
    STAT_KEYS = ("str", "agi", "int", "damage", "potency", "mastery", "crit", "rating", "haste", "attack_speed", "luck",
                 "magic_add", "phys_add", "hp", "mana_max", "mana_regen", "galactic", "cd_temp", "flat_cdr", "armor_pen")
    NSRC, MAXA = 34, 160

    @staticmethod
    def module():
        raise RuntimeError("warrior: the Python fight model was removed (2026-12-18)")

    def tables(self, space, items, sources):
        return warrior_tables(space, items, sources)

    def timeline_key(self, build):
        # warrior.simulate has no fight cache: every trial is scored on its own points
        from dataclasses import fields

        return tuple((f.name, getattr(build, f.name)) for f in fields(build) if f.name.endswith("_points"))


oracle = C.oracle
parity = C.parity
parity_full = C.parity_full
random_builds = C.random_builds
self_check = C.self_check
