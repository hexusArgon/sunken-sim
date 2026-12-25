"""Exact float64 OpenCL kernel for Siren fights (Sharpshooter, Watershaper, Seagrace).

One work-item scores one fight: unrank the six items (or take explicit pieces), fold the sheet like
the removed ``sunken_sim.siren.stats_of`` (agility primary, typed adds, luck / health / Pet Damage stat lines) and run
``siren._simulate`` (the 2026-12-23 rework on the map's triggers) for the four policies (Liquid Arrows on / off, Song on /
off), keeping the best: Tidal Shot missiles, Liquid Arrows, Sea Elementals with their mana, the Mirror Image and the
Siren's pierce hit behind it, Snake Bite's armour as an expected debuff, Ledger sums in insertion order.

The Python model was removed on 2026-12-23 after bit-exact parity. -DINC_OFF=1 replays it; the default adds the incoming-hit layer (farm/hybrid/incoming_cl.py) and the item
effects of the direct path (Part B). Host side: farm.hybrid.class_cl.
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
/* spec: 0 sharpshooter, 1 watershaper, 2 seagrace */
#ifndef SPEC
#define SPEC 0
#endif
/* REPORT 1: the report kernel also keeps the final fight state (sources in Ledger order, casts, mana) */
#ifndef REPORT
#define REPORT 0
#endif
/* INC_OFF 1: the removed sunken_sim.siren (no incoming hits, no hero health, no direct path) */
#ifndef INC_OFF
#define INC_OFF 0
#endif
#define MAXA 160
#define SP_SHARP (SPEC == 0)
#define SP_SHAPER (SPEC == 1)
#define SP_GRACE (SPEC == 2)
#define MAXU 24   /* live Sea Elementals */
#define MAXM 16   /* Tidal Shot missiles in flight */
#define CLS_SUMMONS 1  /* Sea Elementals and the image: Dinokeeper's Warmace, Shugi's Swimsuit */
#define CLS_SUMMON_SRC (1UL<<5 | 1UL<<6 | 1UL<<7 | 1UL<<27 | 1UL<<28)  /* the summons' ledger ids (Dinokeeper's Rod) */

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
#define S_VEST (1UL<<14)   /* Vest of the Tides I0RE: elementals + 15 mana, + 25 max mana */
#define S_BOW (1UL<<15)    /* Bow of the Sea Witch I0RD: attacks fire a Tidal Shot, 10% x Luck */
#define S_BAND (1UL<<16)   /* Maelstrom Band I0RG: Reflection_Bonus 1.25 */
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
@INC_HEAD@
#define CLS_DCS_ST(r, s, d) (s)->power += (d)

#define T_SEAF (1u<<0)
#define T_ELSHOT (1u<<1)
#define T_GORGON (1u<<2)
#define T_HWATER (1u<<3)
#define T_SNAKE (1u<<4)
#define T_REFLECT (1u<<5)
#define T_SOOTHE (1u<<6)
#define T_NEPT (1u<<7)
#define T_CORAL (1u<<8)
#define T_FUEL (1u<<9)
#define T_EMPOW (1u<<10)
#define T_CONJURE (1u<<11)
#define T_FLOW (1u<<12)
#define T_STRING (1u<<13)
#define T_VIPER (1u<<14)
#define T_QUIVER (1u<<15)
#define T_LORD (1u<<16)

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
#define N_TIDAL 1
#define N_WAVE 2
#define N_LA 3
#define N_GAZE 4
#define N_ELEM 5
#define N_IMAGE 6
#define N_MIRS 7
#define N_SNAKE 8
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
#define N_DINO 27
#define N_SWIM 28

/* damage kinds (PreDamage_Increase / ArmorDamage_Increase) */
#define K_ATTACK 0  /* IsDamageAttack: the auto attack, the Siren's pierce hit behind an image attack */
#define K_PHYS 1    /* Physical Type (items only) */
#define K_MAGIC 2   /* Magical Type spell (ATTACK_TYPE_NORMAL = Spells) */
#define K_PLAIN 3   /* untyped spell: the Fire Orb splash; summons */
#define K_ENH 4     /* DAMAGE_TYPE_ENHANCED: no armour (INC_OFF: once more) (the Sulfuras echo) */

/* buttons (host ACTION_NAMES) */
#define B_MIRROR 0
#define B_ELEM 1
#define B_TIDAL 2
#define B_SONG 3
#define B_GAZE 4

typedef struct {
  double str, agi, intel, potency, mastery, damage, crit, rating, haste, aspd;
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
  double sn_e[BS + 1], sn_m[BS + 1]; int sn_n; double sn_t, sn_lo;  /* Snake Bite B06F on the Siren's target */
  double nxt[5];
  double mana, mana_time, lm;
  double taken[5], tk2[5], tk4[5], tk6[5];
  double power, icy_flat, reflection, mirror_part, fletcher_dur, song_dur, song_as, song_mana, neptulon, core_add, la_cost;
  double wave_p, snake_p, bow_p, bow_acc;
  double fletcher_until, song_until, msong_until, freeze_until, heal_power0;
  double u_next[MAXU], u_end[MAXU], u_mana[MAXU], u_cap[MAXU], u_swing[MAXU], u_song[MAXU], u_msong[MAXU];
  int u_hits[MAXU], nu;
  double m_next, m_end, m_song, m_msong; int m_on;  /* the image e00M */
  double p_at[MAXM]; int p_copy[MAXM], np;
  int shot, la_count, victims, use_la;  /* shot: B05F */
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
#define SN_ARGS(s) (s)->sn_e, (s)->sn_m, &(s)->sn_n, &(s)->sn_t, &(s)->sn_lo
#define SN_MASS(s, now) bmass((s)->sn_e, (s)->sn_m, (s)->sn_n, (s)->sn_t, (s)->sn_lo, now)
#define CH_MASS(s, t, now) bmass((s)->ch_e[t], (s)->ch_m[t], (s)->ch_n[t], (s)->ch_t[t], (s)->ch_lo[t], now)

double pool_owner(const Row* r, const St* s) {
  /* DamageIncrease entries read from the owner's items: they count for the Siren's summons too (Giantsbane by the
   * target's armour, Crimson Fury / Immortal Gladiator's Mask at <= 40% hero health) */
  double d = 0.0;
  if (!s->direct) return d;
  if (r->imask & I_GIANT) d += (0.03 / 4.0) * 15.0;
  if (s->hp_on && 100.0 * (s->hp_health / s->hp_max) <= 40.0) {
    if (r->imask & I_CRIM) d += 0.15;
    if (r->imask & I_IGM) d += 0.15;
  }
  return d;
}

/* Ancient Voodoo Doll: the debuffs on dummy t the kernel tracks (Chill, Snake Bite's B06F, the Stone Gaze freeze B011) */
double cls_buffs(const Row* r, St* s, int t, double now) {
  (void)r;
  double n = CH_MASS(s, t, now);
  if (t == 0) n += SN_MASS(s, now);
  if (now <= s->freeze_until) n += 1.0;
  return n;
}

/* the armour factor of kind k on dummy t: Snake Bite's faerie fire (- 2 on dummy 0, expected share w); direct path:
 * Apocalypse's faerie fires (- 2 / - 4) on top */
double taken_of_a(const Row* r, const St* s, int k, int t, double now) {
  double w = (t == 0) ? SN_MASS(s, now) : 0.0;
  if (!s->direct || !(r->imask & I_APOC)) {
    if (w > 0.0) return (1.0 - w) * s->taken[k] + w * s->tk2[k];
    return s->taken[k];
  }
  double w2, w4;
  inc_apoc_w(r, s, t, now, &w2, &w4);
  double w0 = 1.0 - w2 - w4;
  return w0 * (1.0 - w) * s->taken[k] + (w2 * (1.0 - w) + w0 * w) * s->tk2[k]
       + (w4 * (1.0 - w) + w2 * w) * s->tk4[k] + w4 * w * s->tk6[k];
}
double taken_of(const Row* r, const St* s, int k, int t, double now) { return inc_arm(r, t, taken_of_a(r, s, k, t, now)); }

double icy(const Row* r, const St* s, int t, double now) {
  (void)r;
  return (s->icy_flat != 0.0) ? s->icy_flat * CH_MASS(s, t, now) : 0.0;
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

double magic_bonus(const Row* r, St* s, double now) {
  double bonus = 1.0 + r->magic_add;
  if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(now);
  if (r->mask & S_TLUM) bonus += 0.05 + 0.005 * WMAST(r, s);
  return bonus;
}

double crit_now(const Row* r, const St* s, double now) {
  return r->crit + ((TM(r, T_CORAL) && now < s->fletcher_until) ? 10.0 : 0.0);
}
double crit_mult(const Row* r, const St* s, double now, double mult) {
  double chance = r->crit;
  if (TM(r, T_CORAL) && now < s->fletcher_until) { chance += 10.0; mult += 0.18; }
  double c = (100.0 <= chance) ? 100.0 : chance;
  c = ((0.0 >= c) ? 0.0 : c) / 100.0;
  return 1.0 + c * (mult - 1.0);
}

/* expected damage of one instance of the Siren on dummy t, added count times */
double hit(const Row* r, St* s, int name, int kind, double raw, double pot_scale, double now, int t, double count) {
  if (now >= FIGHT) return 0.0;
  if (kind == K_ENH) {
    double e = raw * INC_ENH(taken_of(r, s, kind, t, now));
    add_src(s, name, e * count);
    return e;
  }
  double amount = raw + r->potency * pot_scale + icy(r, s, t, now);
  if (s->direct) amount *= pool_of(r, s, t, now, 15.0);
  if (kind == K_MAGIC) amount *= magic_bonus(r, s, now);
  else if (kind == K_ATTACK && INC_OFF) { if ((r->mask & S_ARUZ) && target_hp(now) <= 0.25) amount *= 1.18; }
  else if (kind == K_ATTACK) amount *= 1.0 + atk_inc(r, s, now);
  if (r->glass) amount *= 1.15;
  if (s->direct) amount *= INC_MALLET(r, kind == K_PLAIN);
  if (kind == K_ATTACK) amount *= crit_mult(r, s, now, 2.0 + r->rating);
  else if (kind == K_MAGIC && r->spell_crit) amount *= crit_mult(r, s, now, r->spell_mult + r->rating);
  double dealt = amount * taken_of(r, s, kind, t, now);
  add_src(s, name, dealt * count);
  damage_mana(r, s, count);
  if (s->direct) {
    inc_bv(s, t, now, count);
    if (kind == K_MAGIC) inc_apoc(r, s, t, now, 1, count);
    if (s->hp_on) inc_dealt(r, s, now, dealt, count);
  }
  return dealt;
}

/* a summon's damage: Potency (Predaplant Thorn x 2 on attacks), Pet Damage, the DamageIncrease entries of the owner,
 * Glass Cannon, the summon crit on attacks. unit: elemental index, -2 the image, -1 the Snake Bite dummy (max life 1:
 * no OnDamage / per-damage effects) */
double summon_hit(const Row* r, St* s, int name, double raw, double now, int t, int attack, double chance, double inc,
                  double count, int unit) {
  if (now >= FIGHT) return 0.0;
  double amount = raw * inc_hive(r, s, now) + r->potency * (attack ? r->attack_potency : 1.0) + icy(r, s, t, now);
  amount *= 1.0 + r->pet_damage + inc_pet_bonus(r, s);
  double pool = 1.0 + inc;
  if (r->mask & S_MOTW) pool += 0.18;
  pool += r->x_sum;  /* Progenitor Orb, Void Hunter */
  if (attack) pool += (r->mask & S_REXX) ? 0.50 : 0.0;
  if (s->direct) pool += pool_owner(r, s);
  amount *= pool;
  if (r->glass) amount *= 1.15;
  if (s->direct) amount *= INC_MALLET(r, 0) * inc_x_smul(r, attack);
  if (attack) {
    double c = (100.0 <= chance) ? 100.0 : chance;
    c = ((0.0 >= c) ? 0.0 : c) / 100.0;
    amount *= 1.0 + c * (1.0 + r->summon_rating);
  }
  double dealt = amount * taken_of(r, s, K_PLAIN, t, now);
  add_src(s, name, dealt * count);
  if ((r->mask & S_SKYF) && unit != -1) {
    recover(r, s, now);
    gain_mana(r, s, 0.01 * dealt * (1.0 + 0.01 * (r->mana_max / 25.0)) * count);
    if (unit >= 0) {
      double v = s->u_mana[unit] + 0.0015 * r->mana_max * count;
      s->u_mana[unit] = (v < s->u_cap[unit]) ? v : s->u_cap[unit];
    }
  }
  if (s->direct && unit != -1) {
    inc_bv_summon(s, t, now, count);
    if (attack) inc_swim(r, s, t, now, count);
  }
  return dealt;
}

/* Healing Type heal of the Siren on herself (Liquid Arrows in Seagrace, Song of the Siren) */
void own_heal(const Row* r, St* s, double amount) {
  if (s->hp_on) heal_ht(r, s, amount, 1);
}

/* w = expected attacks (1: a whole one) */
void liquid_arrows_w(const Row* r, St* s, double now, int t, int elemental, double w) {
  double cost = s->la_cost * (elemental ? 0.40 : 1.0) * w;
  if (cost > 0.0) {
    recover(r, s, now);
    if (s->mana < cost) return;
    s->mana -= cost;
  }
  if (TM(r, T_QUIVER) && now < s->fletcher_until) {
    if (w >= 1.0) bsure(CH_ARGS(s, t), now, 4.0); else bmaybe(CH_ARGS(s, t), now, 4.0, w, w);
    if (s->direct) inc_ice(r, s, t, now, w, 0);
  }
  double raw = 10.0 + 10.0 * 1.0 + 0.40 * r->agi + 0.40 * r->intel;
  if (now < s->fletcher_until) raw *= 1.0 + ((TM(r, T_SEAF) ? 0.40 : 0.10) + 0.05 * 1.0);
  if (elemental) raw *= 0.40;
  if (SP_GRACE) { own_heal(r, s, 0.60 * raw * w); return; }
  hit(r, s, N_LA, K_MAGIC, raw, 1.0, now, t, w);
}
void liquid_arrows(const Row* r, St* s, double now, int t, int elemental) { liquid_arrows_w(r, s, now, t, elemental, 1.0); }

void push_tidal(St* s, double at, int copy) {
  if (s->np >= MAXM) { if (!s->status) s->status = 6; return; }
  s->p_at[s->np] = at; s->p_copy[s->np] = copy; s->np++;
}

int summons_up(const St* s, double now) {
  if (s->m_on && now < s->m_end) return 1;
  for (int i = 0; i < s->nu; i++) if (now < s->u_end[i]) return 1;
  return 0;
}

/* an attack of the Siren on dummy 0 (auto attack or image pierce hit) with every on-attack effect */
void siren_attack(const Row* r, St* s, double now, double raw, int name, double scale) {
  if (s->shot) {
    s->shot = 0;
    push_tidal(s, now + 525.0 / 1300.0, 0);
    if (SP_SHARP && s->m_on && now < s->m_end) push_tidal(s, now + 525.0 / 1300.0, 1);
  } else if (r->mask & S_BOW) {
    s->bow_acc += s->bow_p;
    if (s->bow_acc >= 1.0 - 1e-9) { s->bow_acc -= 1.0; push_tidal(s, now + 525.0 / 1300.0, 0); }
  }
  if (s->use_la) liquid_arrows(r, s, now, 0, 0);
  if (TM(r, T_SNAKE)) {
    summon_hit(r, s, N_SNAKE, 30.0 + 0.50 * r->agi + 1.50 * s->power, now, 0, 0, 0.0, 0.0, s->snake_p, -1);
    bmaybe(SN_ARGS(s), now, 4.0, s->snake_p, s->snake_p);
  }
  double chance = crit_now(r, s, now);
  double dealt = hit(r, s, name, K_ATTACK, raw, r->attack_potency, now, 0, scale);
  recover(r, s, now);
  double gain = r->attack_mana + r->attack_mana_pct * r->mana_max;
  if (r->attack_mana_crit != 0.0) {
    double c2 = (r->crit < 100.0) ? r->crit : 100.0;
    gain *= 1.0 + c2 / 100.0;
  }
  gain_mana(r, s, gain);
  if (s->direct) {
    double mult = 2.0 + r->rating + ((TM(r, T_CORAL) && now < s->fletcher_until) ? 0.18 : 0.0);
    double c = (100.0 <= chance) ? 100.0 : chance;
    c = ((0.0 >= c) ? 0.0 : c) / 100.0;
    if (s->hp_on) attack_heal(r, s, now, dealt * scale);
    inc_on_attack(r, s, 0, now, 1.0, chance, mult, r->agi, s->power);
    inc_longbow(r, s, now, 0, 1.0, c, s->power, s->targets);
    if (summons_up(s, now)) inc_dino(r, s, 0, now, 1.0);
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
    double echo = hit(r, s, N_ECHO, K_ENH, s->power * (0.10 * (1.0 + r->luck)), 0.0, now, 0, 1.0);
    if (s->direct) { inc_bv(s, 0, now, 0.10 * (1.0 + r->luck)); inc_echo(r, s, now, chance, 2.0 + r->rating, echo); }
  }
  ap_attack(&s->ap, now, chance);
}

void cls_on_code(const Row* r, St* s, int t, double when, double own, double echo, double stab, double crit, double dealt) {
  (void)own; (void)crit; (void)dealt;
  /* the echo and the stab: Liquid Arrows, Snake Bite, the bow's Tidal Shot chance */
  double n = echo + stab;
  if (n <= 0.0) return;
  if (r->mask & S_BOW) {
    s->bow_acc += s->bow_p * n;
    if (s->bow_acc >= 1.0 - 1e-9) { s->bow_acc -= 1.0; push_tidal(s, when + 525.0 / 1300.0, 0); }
  }
  if (s->use_la) liquid_arrows_w(r, s, when, t, 0, n);
  if (TM(r, T_SNAKE)) {
    double q = s->snake_p * n;
    summon_hit(r, s, N_SNAKE, 30.0 + 0.50 * r->agi + 1.50 * s->power, when, t, 0, 0.0, 0.0, q, -1);
    if (t == 0) bmaybe(SN_ARGS(s), when, 4.0, chance01(q), chance01(q));
  }
  damage_mana(r, s, echo);
}

void spawn_elemental(const Row* r, St* s, double now, double life, int lord) {
  if (s->nu >= MAXU) { if (!s->status) s->status = 5; return; }
  int i = s->nu++;
  s->u_next[i] = now; s->u_end[i] = now + life;
  s->u_mana[i] = (r->mask & S_VEST) ? 15.0 : 0.0;
  s->u_cap[i] = 100.0 + ((r->mask & S_MOTW) ? 40.0 : 0.0) + (SP_SHAPER ? 5.0 + r->mastery : 0.0) + ((r->mask & S_VEST) ? 25.0 : 0.0);
  s->u_swing[i] = lord ? 1.0 : 1.3; s->u_hits[i] = lord ? 3 : 2;
  s->u_song[i] = -1.0; s->u_msong[i] = -1.0;
}

/* Attack_Speed_Tooltip of a summon: the item entries; the songs only with Flow of the Ocean */
double summon_interval(const Row* r, const St* s, double now, double swing, double song, double msong) {
  double speed = r->summon_speed;
  if (TM(r, T_FLOW)) {
    if (now < song) speed += s->song_as;
    if (now < msong) speed += s->mirror_part * s->song_as;
  }
  return swing / (1.0 + speed);
}

void tidal_shot(const Row* r, St* s, double now, int copy) {
  recover(r, s, now);
  double raw = 80.0 * 1.0 + 2.0 * r->agi;
  if (TM(r, T_EMPOW)) raw += 0.40 * s->mana;
  if (SP_SHARP) raw *= 1.0 + (0.10 + 0.01 * WMAST(r, s));
  if (copy) raw *= 0.30 * s->reflection;
  if (TM(r, T_CONJURE)) {
    int n = 0;
    for (int i = 0; i < s->nu; i++) if (s->u_end[i] > now) n++;
    if (n < 3) spawn_elemental(r, s, now, (10.0 + (TM(r, T_FUEL) ? 4.0 : 0.0)) / 2.0, 0);
  }
  if (TM(r, T_ELSHOT)) {
    int n = 0;
    for (int i = 0; i < s->nu; i++) if (s->u_end[i] > now) n++;
    if (n > 0) {
      /* a random elemental dies: low-discrepancy pick instead of a die roll */
      double x = 0.5 + (double)s->victims * 0.6180339887498949;
      s->victims++;
      int pick = (int)((x - (double)(int)x) * (double)n);
      for (int i = 0; i < s->nu; i++) if (s->u_end[i] > now) { if (pick == 0) { s->u_end[i] = now; break; } pick--; }
      raw *= 1.35;
    }
  }
  hit(r, s, N_TIDAL, K_MAGIC, raw, 1.0, now, 0, 1.0);
  s->fletcher_until = now + s->fletcher_dur;
  if (SP_SHARP)
    for (int t = 0; t < s->targets; t++) hit(r, s, N_WAVE, K_MAGIC, 0.40 * raw, 1.0, now, t, s->wave_p);
}

void elemental_attack(const Row* r, St* s, double now, int e) {
  const double bounce[3] = {1.0, 0.65, 0.65 * 0.65};
  double raw = 11.0 + 1.0 + (double)(int)(0.15 * s->power);
  int n = (s->u_hits[e] < s->targets) ? s->u_hits[e] : s->targets;
  for (int k = 0; k < n; k++) {
    if (s->use_la) {
      s->la_count++;
      if (s->la_count == 3) { s->la_count = 0; liquid_arrows(r, s, now, k, 1); }
    }
    summon_hit(r, s, N_ELEM, raw * bounce[k], now, k, 1, r->summon_crit + s->neptulon, 0.005 * s->u_mana[e], 1.0, e);
    double v = s->u_mana[e] + s->core_add;
    s->u_mana[e] = (v < s->u_cap[e]) ? v : s->u_cap[e];
  }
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
  return now + (CAST_POINT + CAST_BACKSWING) + r->cast_lock;
}

double attack_interval(const Row* r, St* s, double now) {
  double swing = 1.70 * ((r->mask & S_GALA) ? 1.20 : 1.0);
  if (TM(r, T_STRING) && now < s->fletcher_until) swing *= 0.88;  /* AS_Base_Reduction */
  if (s->direct && (r->imask & I_BHOWL)) swing *= 1.0 - (1.0 - hero_ratio(s, now)) * 0.30;
  double speed = r->aspd + ap_bonus(&s->ap, now);
  if (now < s->song_until) speed += s->song_as;
  if (now < s->msong_until) speed += s->mirror_part * s->song_as;
  if (s->direct && (r->imask & I_BMASK)) speed += 0.28 * bm_active(s, now);
  speed = (-0.8 >= speed) ? -0.8 : speed;
  speed = (4.0 <= speed) ? 4.0 : speed;
  return swing / (1.0 + speed);
}

/* the Stone Gaze freeze (Trig_Freeze): dummy j does not attack before `until` */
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
  double amount = raw / count + r->potency + icy(r, s, t, when);
  amount *= pool_of(r, s, t, when, 15.0);
  if (magical_type == 1) amount *= magic_bonus(r, s, when);
  else if (magical_type == 2) {
    double bonus = 1.0 + r->phys_add;
    if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(when);
    amount *= bonus;
  }
  if (r->glass) amount *= 1.15;
  if (magical_type == 1 && r->spell_crit) amount *= crit_mult(r, s, when, r->spell_mult + r->rating);
  int k = (magical_type == 1) ? K_MAGIC : (magical_type == 2) ? K_PHYS : K_PLAIN;
  double dealt = amount * (na ? 1.0 : taken_of(r, s, k, t, when)) * INC_MALLET(r, magical_type == 0 && INC_HERO_PLAIN(name)) * count;
  if (dealt != 0.0) add_src(s, name, dealt);
  if (INC_PROC_DMG(name)) inc_bv(s, t, when, count);
  damage_mana(r, s, count);
  if (s->hp_on) inc_dealt(r, s, when, dealt / count, count);
}
void cls_chill(const Row* r, St* s, int t, double when, double p) {
  inc_ice(r, s, t, when, p, 0);
  bmaybe(CH_ARGS(s, t), when, 4.0, p, p);
}
/* the summon with the most max life: the image (the Siren's max HP) or an elemental (125 + 0.40 x max mana) */
int biggest_summon(const Row* r, const St* s, double now) {
  int e = -1;
  for (int i = 0; i < s->nu; i++) if (now < s->u_end[i] && (e < 0 || s->u_hits[i] > s->u_hits[e])) e = i;
  if (s->m_on && now < s->m_end) {
    double hp = (125.0 + 0.40 * r->mana_max) * ((e >= 0 && s->u_hits[e] == 3) ? 1.2 : 1.0);
    if (e < 0 || r->hp >= hp) return -2;
  }
  return e;
}
/* Dinokeeper's Warmace: that summon attacks for 1.6 x DCS (an image attack brings the Siren's pierce hit) */
void cls_dino(const Row* r, St* s, int t, double when, double w) {
  int e = biggest_summon(r, s, when);
  if (e == -1) return;
  if (e == -2) {
    hit(r, s, N_MIRS, K_ATTACK, 0.5 * s->power, r->attack_potency, when, t, w);
    summon_hit(r, s, N_DINO, 1.6 * s->power, when, t, 1, r->summon_crit + ((r->mask & S_MOTW) ? 7.0 : 0.0), 0.0, w, -2);
  } else {
    summon_hit(r, s, N_DINO, 1.6 * s->power, when, t, 1, r->summon_crit + s->neptulon, 0.005 * s->u_mana[e], w, e);
    double v = s->u_mana[e] + s->core_add * w;
    s->u_mana[e] = (v < s->u_cap[e]) ? v : s->u_cap[e];
  }
}
void cls_swim(const Row* r, St* s, int t, double when, double w) {
  int e = -2;
  for (int i = 0; i < s->nu; i++) if (when < s->u_end[i]) { e = i; break; }
  summon_hit(r, s, N_SWIM, 75.0, when, t, 0, 0.0, (e >= 0) ? 0.005 * s->u_mana[e] : 0.0, w, e);
}
void cls_attacked(const Row* r, St* s, int j, double now, double m) { (void)r; (void)s; (void)j; (void)now; (void)m; }
void cls_taken(const Row* r, St* s, double now, double m, double axe) { (void)r; (void)s; (void)now; (void)m; (void)axe; }
void cls_evade(const Row* r, St* s, int j, double now, double evaded) { (void)r; (void)s; (void)j; (void)now; (void)evaded; }
double cls_hit(const Row* r, St* s, double now) { (void)r; (void)s; (void)now; return 1.0; }
/* hooks of the code attacks' item effects (inc_code_flush) */
double cls_dcs(const Row* r, const St* s, double when) { (void)s; (void)when; return s->power; }
double cls_enh(const Row* r, St* s, int t, double when) { return INC_ENH(taken_of(r, s, K_ENH, t, when)); }

double cls_primary(const Row* r) { return r->agi; }
void cls_lifesteal(const Row* r, St* s, double amount) { (void)r; (void)s; (void)amount; }
double cls_heal_flat(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
double cls_heal_mod(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
void cls_own_heal(const Row* r, St* s, double total) { (void)r; (void)s; (void)total; }

@INC_C2@

/* siren._simulate for one policy */
void fight_policy(Row* r, St* sp, int use_la, int use_song) {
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
  const double lm = 1.0 + r->luck;
  for (int d = 0; d < 4; d++) {
    double a = 15.0 - 2.0 * (double)d;
    double t0 = armor_mult(a - r->armor_pen);
    double t2 = armor_mult(a);
    double t1 = t2;
    if (!INC_OFF && (r->mask & S_ICLV)) {
      /* Iron Cleaver (Physical Type, 3; attacks have no type) / Voidseeker (Magical Type, 2) on top: m(A-p1) m(A-p2) / m(A) */
      t1 = armor_mult(a - 3.0);
    }
    double t_mag = (!INC_OFF && (r->mask & S_VOID)) ? armor_mult(a - 2.0) : t2;
    double* tk = (d == 0) ? s.taken : (d == 1) ? s.tk2 : (d == 2) ? s.tk4 : s.tk6;
    tk[K_ATTACK] = t0; tk[K_PHYS] = t1; tk[K_MAGIC] = t_mag; tk[K_PLAIN] = t2; tk[K_ENH] = INC_ENH(t2);
  }
  s.power = 28.0 + 0.75 * r->agi + r->damage;
  s.reflection = (TM(r, T_REFLECT) || (r->mask & S_BAND)) ? 1.25 : 1.0;
  s.mirror_part = TM(r, T_REFLECT) ? 0.75 : 0.50;
  s.fletcher_dur = TM(r, T_STRING) ? 6.0 : 3.5;
  s.song_dur = TM(r, T_SOOTHE) ? 8.0 : 6.0;
  s.song_as = 0.10 + 0.05 * 1.0;
  s.song_mana = (1.0 * 1.0 + 0.005 * r->mana_max) * (TM(r, T_SOOTHE) ? 1.5 : 1.0);
  s.icy_flat = TM(r, T_QUIVER) ? (SP_GRACE ? 0.005 : 0.01) * r->mana_max : 0.0;
  s.neptulon = TM(r, T_NEPT) ? 10.0 + 0.20 * r->intel : 0.0;
  s.core_add = (3.0 + (TM(r, T_FUEL) ? 1.0 : 0.0)) * (1.0 + (TM(r, T_NEPT) ? chance01((r->summon_crit + s.neptulon) / 100.0) : 0.0));
  s.la_cost = TM(r, T_VIPER) ? 0.0 : 1.0 + 1.0 * 1.0;
  s.wave_p = chance01(0.25 * lm);
  s.snake_p = chance01(0.25 * lm);
  s.bow_p = chance01(0.10 * lm);
  s.bow_acc = 0.5;
  for (int t = 0; t < MAXT; t++) { s.ch_n[t] = 0; s.ch_t[t] = 0.0; s.ch_lo[t] = INFINITY; }
  s.sn_n = 0; s.sn_t = 0.0; s.sn_lo = INFINITY;
  s.mana = r->mana_max; s.mana_time = 0.0;
  s.armed = 0; s.shot = 0; s.la_count = 0; s.victims = 0; s.use_la = use_la;
  s.fletcher_until = -1.0; s.song_until = -1.0; s.msong_until = -1.0; s.freeze_until = -1.0;
  s.nu = 0; s.np = 0; s.m_on = 0; s.m_next = 0.0; s.m_end = -1.0; s.m_song = -1.0; s.m_msong = -1.0;
  ap_init(&s.ap, GM(r, G_FREN) ? frenzy_chance(r->luck) : 0.0, (r->mask & S_SILM) ? SILENT_AS : 0.0,
          (r->mask & S_SILM) ? SILENT_DUR : 0.0);
  inc_init(r, &s, targets, 0, 0);
  s.bv_g = GM(r, G_BV) ? 1 : 0;
  s.bv_on = INC_BV_ON(r, s.bv_g);
#if INC_OFF
  s.hits_on = 0; s.hp_on = 0;
#endif
  s.heal_power0 = r->heal_power;
  const double base_cd[5] = {25.0, 10.0, 5.0, 10.0, 15.0};
  const double cost[5] = {0.0, 25.0, 15.0, 10.0, 30.0};
  const double FAR_AT = FIGHT * 10.0;
  for (int b = 0; b < 5; b++) s.nxt[b] = 0.0;
  double next_attack = 0.0, busy = 0.0, tick_next = 1.0, clock = 0.0;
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
        s.wave_p = chance01(0.25 * s.lm);
        s.snake_p = chance01(0.25 * s.lm);
        s.bow_p = chance01(0.10 * s.lm);
      }
      /* Chromatic Hourglass: Q = Tidal Shot A0ER */
      s.nxt[B_TIDAL] = inc_hourglass(r, &s, s.last_w, s.nxt[B_TIDAL], cooldown_of(5.0, r, 0.0));
      /* Healing Waters: + 5% Healing Power + 2% of the current mana (Healing_Power_Tooltip) */
      if (s.hp_on && TM(r, T_HWATER)) r->heal_power = s.heal_power0 + (5.0 + (double)(int)(0.02 * s.mana)) / 100.0;
    }
    double attack_at = (next_attack >= busy) ? next_attack : busy;
    attack_at = (attack_at >= clock) ? attack_at : clock;
    double cast_at = FAR_AT;
    int choice = -1;
    for (int b = 0; b < 5; b++) {
      if ((b == B_TIDAL && s.shot) || (b == B_SONG && !use_song)) continue;
      double ready = s.nxt[b];
      ready = (ready >= busy) ? ready : busy;
      ready = (ready >= clock) ? ready : clock;
      if (ready < cast_at - 1e-9) { cast_at = ready; choice = b; }
    }
    int c = 0;
    for (int i = 0; i < s.nu; i++) {
      if (!(s.u_end[i] > clock)) continue;
      if (c != i) {
        s.u_next[c] = s.u_next[i]; s.u_end[c] = s.u_end[i]; s.u_mana[c] = s.u_mana[i]; s.u_cap[c] = s.u_cap[i];
        s.u_swing[c] = s.u_swing[i]; s.u_song[c] = s.u_song[i]; s.u_msong[c] = s.u_msong[i]; s.u_hits[c] = s.u_hits[i];
      }
      c++;
    }
    s.nu = c;
    double pending_at = (s.np > 0) ? s.p_at[0] : FAR_AT;
    double unit_at = FAR_AT;
    int unit = -1;
    for (int i = 0; i < s.nu; i++)
      if (s.u_next[i] < s.u_end[i] && s.u_next[i] < unit_at) { unit_at = s.u_next[i]; unit = i; }
    double mirror_at = (s.m_on && s.m_next < s.m_end) ? s.m_next : FAR_AT;
    double moment = attack_at;
    if (cast_at < moment) moment = cast_at;
    if (pending_at < moment) moment = pending_at;
    if (unit_at < moment) moment = unit_at;
    if (mirror_at < moment) moment = mirror_at;
    if (tick_next < moment) moment = tick_next;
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
    if (moment == pending_at) {
      int copy = s.p_copy[0];
      for (int i = 1; i < s.np; i++) { s.p_at[i - 1] = s.p_at[i]; s.p_copy[i - 1] = s.p_copy[i]; }
      s.np--;
      tidal_shot(r, &s, moment, copy);
      continue;
    }
    if (moment == tick_next) {
      /* the Siren's Mana_Regen stat pays 80% per second (0.2 every 0.25 s), Siren_Periodic the elementals in full */
      recover(r, &s, moment);
      if (moment < s.song_until) gain_mana(r, &s, 0.80 * s.song_mana);
      if (moment < s.msong_until) gain_mana(r, &s, 0.80 * s.mirror_part * s.song_mana);
      for (int i = 0; i < s.nu; i++) {
        double add = (moment < s.u_song[i]) ? s.song_mana : 0.0;
        if (moment < s.u_msong[i]) add += 0.50 * s.reflection * s.song_mana;
        double v = s.u_mana[i] + add;
        s.u_mana[i] = (v < s.u_cap[i]) ? v : s.u_cap[i];
      }
      if (s.hp_on) {
        double heal = 10.0 + 10.0 * 1.0 + 0.30 * r->intel + 0.20 * r->agi;
        if (moment < s.song_until) own_heal(r, &s, heal);
        if (moment < s.msong_until) own_heal(r, &s, 0.50 * s.reflection * heal);
        dinc_update(r, &s);
      }
      tick_next = moment + 1.0;
      continue;
    }
    if (unit >= 0 && moment == unit_at) {
      elemental_attack(r, &s, moment, unit);
      s.u_next[unit] = moment + summon_interval(r, &s, moment, s.u_swing[unit], s.u_song[unit], s.u_msong[unit]);
      continue;
    }
    if (moment == mirror_at) {
      /* PreDamage_Heroes: the Siren's pierce hit (0.5 DCS, NextDamageIsAttack) comes before the image's own damage */
      double mraw = 0.5 * s.power;
      if (s.direct && (r->imask & I_SERA)) mraw += 0.01 * s.hp_max;  /* a code attack: Blade of the Fallen Seraph */
      siren_attack(r, &s, moment, mraw, N_MIRS, 1.0);
      if (s.direct && (r->imask & I_SERA)) {
        if (s.hp_on) hp_add(&s, -0.01 * s.hp_max);
        taken_event(r, &s, moment, 1.0, 0.0);
        if (s.hp_on) dinc_update(r, &s);
      }
      summon_hit(r, &s, N_IMAGE, (double)(int)(0.5 * s.power) + 1.0, moment, 0, 1,
                 r->summon_crit + ((r->mask & S_MOTW) ? 7.0 : 0.0), 0.0, 1.0, -2);
      s.m_next = moment + summon_interval(r, &s, moment, 2.25, s.m_song, s.m_msong);
      if (s.hp_on) dinc_update(r, &s);
      continue;
    }
    if (choice >= 0 && cast_at <= attack_at) {
      if (!pay(r, &s, cost[choice], moment)) { s.nxt[choice] = moment + 0.25; continue; }
      double hit_t = moment + CAST_POINT;
      busy = cast(r, &s, choice, moment, cost[choice]);
      int image = s.m_on && hit_t < s.m_end;
      double flat = 0.0;
      if (choice == B_MIRROR) {
        s.m_on = 1; s.m_next = hit_t; s.m_end = hit_t + 15.0 + (TM(r, T_REFLECT) ? 3.0 : 0.0);
        s.m_song = -1.0; s.m_msong = -1.0;
      } else if (choice == B_ELEM) {
        double life = 10.0 + (TM(r, T_FUEL) ? 4.0 : 0.0);
        spawn_elemental(r, &s, hit_t, life, TM(r, T_LORD) ? 1 : 0);
        if (SP_SHAPER) {
          spawn_elemental(r, &s, hit_t, life, 0);
          if (image) for (int k = 0; k < 2; k++) spawn_elemental(r, &s, hit_t, life * (0.40 * s.reflection), 0);
        }
      } else if (choice == B_TIDAL) {
        s.shot = 1;
      } else if (choice == B_SONG) {
        s.song_until = hit_t + s.song_dur;
        if (SP_GRACE && image) s.msong_until = hit_t + s.song_dur;
        for (int i = 0; i < s.nu; i++) {
          s.u_song[i] = s.song_until;
          if (SP_GRACE && image) s.u_msong[i] = s.song_until;
        }
        if (image) { s.m_song = s.song_until; if (SP_GRACE) s.m_msong = s.song_until; }
      } else {
        flat = TM(r, T_GORGON) ? 3.0 : 0.0;
        for (int t = 0; t < targets; t++) hit(r, &s, N_GAZE, K_MAGIC, 90.0 + 1.45 * r->agi + 2.40 * r->intel, 1.0, hit_t, t, 1.0);
        if (s.direct) {
          s.freeze_until = hit_t + (TM(r, T_GORGON) ? 2.5 : 1.5);
          for (int t = 0; t < targets; t++) { inc_ice(r, &s, t, hit_t, 1.0, 1); hold_dummy(&s, t, s.freeze_until); }
        }
      }
      s.nxt[choice] = moment + cooldown_of(base_cd[choice], r, flat);
      next_attack = (next_attack >= busy) ? next_attack : busy;
      continue;
    }
    double power = s.power;
    if (s.direct && (r->imask & I_SERA)) power += 0.01 * s.hp_max;  /* Blade of the Fallen Seraph */
    siren_attack(r, &s, moment, power, N_AUTO, INC_AUTO(r));
    if (s.direct && (r->imask & I_SERA)) {
      if (s.hp_on) hp_add(&s, -0.01 * s.hp_max);
      taken_event(r, &s, moment, 1.0, 0.0);
    }
    if (s.hp_on) dinc_update(r, &s);
    next_attack = moment + attack_interval(r, &s, moment);
  }
  if (s.direct && !s.status) inc_bv_flush(r, &s, r->agi, 1);
  r->heal_power = s.heal_power0;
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
  for (int p = 0; p < 4; p++) {
    if (r->only >= 0 && p != r->only) continue;
    fight_policy(r, &s, p < 2 ? 0 : 1, (p & 1) ? 0 : 1);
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

/* siren.stats_of(build) */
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
  r->pet_damage = pet_damage;
  r->summon_crit = (GM(r, G_BEAST) || (mask & S_BEASTI)) ? 25.0 : 0.0;
  r->summon_rating = (mask & S_THORN) ? 0.20 : 0.0;
  r->summon_speed = ((mask & S_PACK) ? 0.25 : 0.0) + ((mask & S_HUNTM) ? 0.15 : 0.0);
  /* incoming layer: N03T armour 0.1 AGI + items (udef unset); Primalist Ring 0.5% Physical Type per HP regen */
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
KERNEL = (KERNEL.replace("@INC_HEAD@", INC.INC_HEAD + "#define NINC %d\n" % INC.NINC + INC.spell_code("siren"))
          .replace("@INC_ROW_FIELDS@", INC.INC_ROW_FIELDS).replace("@INC_ST_FIELDS@", INC.INC_ST_FIELDS)
          .replace("@INC_C1@", INC.INC_C1).replace("@INC_C2@", INC.INC_C2))
KERNEL = KERNEL.replace("#pragma OPENCL FP_CONTRACT OFF\n", "#pragma OPENCL FP_CONTRACT OFF\n" + AP.C, 1)

SPECIAL_BITS = {
    "I0BR": 0, "I07O": 1, "I0JO": 2, "I0QT": 3, "tlum": 4, "I0JA": 5, "I096": 6, "I03C": 7, "I00L": 8,
    "I00Y": 9, "I07P": 10, "I048": 11, "I0FW": 12, "I0AV": 13, "I0RE": 14, "I0RD": 15, "I0RG": 16, "I06B": 17,
    "I0QN": 18, "I052": 19, "I07Y": 20, "I055": 21, "I05W": 22, "I04A": 23, "I0GQ": 24, "I0NL": 25, "I0T2": 26,
    "I0OH": 27,
}
TALENT_BITS = {
    "I0M9": 0, "I0MV": 1, "I0OV": 2, "I0OY": 3, "I0MU": 4, "I0N1": 5, "I0OW": 6, "I0MX": 7, "I08G": 8, "I0MW": 9,
    "I0MZ": 10, "I0OX": 11, "I0MY": 12, "I0N0": 13, "I0OZ": 14, "I0AQ": 15, "I08F": 16,
    # no effect on the fight: Alluring Voice (disarm), pages
    "I08H": 20, "I0MD": 21, "I0MC": 22,
}
GLYPH_BITS = {"I0H3": 20, "I0EN": 17, "I0H4": 18, "I0HB": 19, "I0H5": 16, "I0AV": 0, "I0JA": 1, "I07B": 2, "I0EK": 3, "I0HC": 4, "I0OF": 5, "I0EJ": 6, "I0GZ": 7, "I0H0": 8, "I0H6": 9,
              "I0OH": 10}
NO_EFFECT = frozenset()
SPECS = {"sharpshooter": 0, "watershaper": 1, "seagrace": 2}
# Part B (2026-12-23): every build runs the direct path; -DINC_OFF=1 replays the Part-A fixtures. No class effect reads
# the hero's health or the incoming hits; the layer's items and Icy Quiver on the items' Chills do.
INCOMING_TALENTS = frozenset()
INCOMING_ITEMS = INC.INCOMING_ITEMS
MODEL_FIX_ITEMS = frozenset({"I07W", "I08P", "I06O", "I041", "I0DC", "ram1", "I0HH", "I09E", "I0HR", "I06K", "I07U",
                             "I07Y", "I055", "lgdh", "I08J", "I0P2", "I0FF", "I0NS", "I0CZ"})
MODEL_FIX_GLYPHS = frozenset({"I0H6"})

# Level-15 Siren N03T (map 2.5.2c)
LEVEL = 15
BASE_STR = int(9 + (LEVEL - 1) * 0.9)
BASE_AGI = int(26 + (LEVEL - 1) * 2.6)
BASE_INT = int(15 + (LEVEL - 1) * 1.5)
BASE_HP = 230.0
WHITE_BASE = 28.0


def level_stats(LEVEL: int) -> list:
    """[INT, STR, AGI] of the hero's sheet without items at a level."""
    BASE_STR = int(9 + (LEVEL - 1) * 0.9)
    BASE_AGI = int(26 + (LEVEL - 1) * 2.6)
    BASE_INT = int(15 + (LEVEL - 1) * 1.5)
    return [float(BASE_INT), float(BASE_STR), float(BASE_AGI)]


SWING = 1.70
HERO_CLASS = "Siren"
TALENT_NAMES = {
    "I0M9": "Seaflurry", "I0MV": "Elemental Shot", "I0OV": "Sight of the Gorgon", "I0OY": "Healing Waters",
    "I0MU": "Snake Bite", "I0N1": "Reflection", "I0OW": "Soothing Melody", "I0MX": "Gift of Neptulon",
    "I08G": "Coral Arrowheads", "I0MW": "Liquid Fuel", "I0MZ": "Empowered Shot", "I0OX": "Conjure Elemental",
    "I0MY": "Flow of the Ocean", "I0N0": "Enchanted String", "I0OZ": "Viper Sting", "I0AQ": "Icy Quiver",
    "I08F": "Hydraxian Waterlord", "I08H": "Alluring Voice",
}
IGNORED_TALENTS = frozenset({"I08H", "I0MD", "I0MC"})
_HEALTH_LINE = re.compile(r"^\+\s*(\d+)\s+Health\s*$", re.I | re.M)
_PET_LINE = re.compile(r"^\+\s*(\d+)%\s+Pet Damage\s*$", re.I | re.M)
LAYER_SOURCES = ("Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard", "Bloodlord's Regalia",
                 "Ice Cleaver", "Dark Ranger's Longbow", "Saberclaws", "Glyph of Blood Violence", "Sigil of Al'ar",
                 "Black Raven", "Signet of the Swarm", "Signet of the Swarm (DISEASE)", "Crown of the Scourgelord",
                 "Sinister Deathblade", "Dinokeeper's Warmace", "Shugi's Swimsuit")


def siren_tables(space, items, sources) -> dict:
    """class_cl.character_tables with the agility primary fold and the siren per-piece columns."""
    from sunken_sim import shadow
    from sunken_sim.stacking import stack_fields

    t = C.character_tables(space, items, sources, SPECIAL_BITS, TALENT_BITS, GLYPH_BITS, NO_EFFECT,
                           [*level_stats(C.hero_level()), float(BASE_HP)], "Siren")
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


class SirenCL(C.ExactCL):
    hero = "siren"
    POLICIES = {"sharpshooter": 4, "watershaper": 4, "seagrace": 4}
    PYTHON = False  # sunken_sim.siren fight model removed 2026-12-23 (Part A): fixtures + report mode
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

    SOURCE_NAMES = ("Автоатака", "Tidal Shot", "Crushing Wave", "Liquid Arrows", "Stone Gaze", "Sea Elemental",
                    "Mirror Image", "Mirror Image (Siren)", "Snake Bite", "Всплеск огня", "Sulfuras", "Sulfuras (удар)",
                    *LAYER_SOURCES) + INC.EX_SOURCES
    ACTION_NAMES = ("Mirror Image", "Sea Elemental", "Tidal Shot", "Song of the Siren", "Stone Gaze")

    @staticmethod
    def module():
        raise RuntimeError("siren: the Python fight model was removed (2026-12-23)")

    def tables(self, space, items, sources):
        return siren_tables(space, items, sources)

    def timeline_key(self, build):
        # siren.simulate has no fight cache: every trial is scored on its own points
        from dataclasses import fields

        return tuple((f.name, getattr(build, f.name)) for f in fields(build) if f.name.endswith("_points"))


oracle = C.oracle
parity = C.parity
parity_full = C.parity_full
random_builds = C.random_builds
self_check = C.self_check
