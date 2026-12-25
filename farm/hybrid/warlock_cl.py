"""Exact float64 OpenCL kernel for Warlock fights (Demonology, Destruction, Affliction).

One work-item scores one fight: unrank the six items (or take explicit pieces), fold the sheet like
the removed ``sunken_sim.warlock.stats_of`` (intellect primary, typed adds, luck / health / Pet Damage stat lines) and run
its ``_simulate`` (the 2026-12-23 rework on the map's triggers) for each policy of the spec, keeping the best: Haunt,
Agony and Drain Soul as distributions of expiry times, Immolate, Felguards and expected imps, Backdraft, Chaos Bolt,
Siphon Life, Life Tap, Ledger sums in insertion order.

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
/* spec: 0 demonology, 1 destruction, 2 affliction */
#ifndef SPEC
#define SPEC 0
#endif
/* REPORT 1: the report kernel also keeps the final fight state (sources in Ledger order, casts, mana) */
#ifndef REPORT
#define REPORT 0
#endif
/* INC_OFF 1: sunken_sim.warlock (no incoming hits, no hero health, no direct path) */
#ifndef INC_OFF
#define INC_OFF 0
#endif
#define MAXA 160
#define SP_DEMO (SPEC == 0)
#define SP_DEST (SPEC == 1)
#define SP_AFFL (SPEC == 2)
#define NDEM 40  /* live demons (imps: one entry per second with the expected mass) */
#define CLS_SUMMONS 1  /* demons: Dinokeeper's Warmace, Shugi's Swimsuit */
#define CLS_SUMMON_SRC (1UL<<6 | 1UL<<7 | 1UL<<16 | 1UL<<35 | 1UL<<36)  /* the summons' ledger ids (Dinokeeper's Rod) */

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
#define NSRC 44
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
#define S_GULD (1UL<<14)   /* Staff of Gul'dan I0TS */
#define S_SARG (1UL<<15)   /* Staff of Sargeras I0TT */
#define S_ASHEN (1UL<<16)  /* Ashen Mantle I0TU */
#define S_GAZE (1UL<<28)   /* Sinister Gaze I0TV */
#define S_SKULL (1UL<<29)  /* Skull of Mannoroth I0TW */
#define S_HOOD (1UL<<30)   /* Malefic Hood I0TX */
@INC_HEAD@
#define CLS_DCS_ST(r, s, d) (s)->dcs0 += (d)
#define CLS_CRIT_RAW 1

#define T_WGUARD (1u<<0)
#define T_DSOUL (1u<<1)
#define T_CHAOTIC (1u<<2)
#define T_INCIN (1u<<3)
#define T_LEECH (1u<<4)
#define T_GRASP (1u<<5)
#define T_HAVOC (1u<<6)
#define T_FURY (1u<<7)
#define T_CONSUM (1u<<8)
#define T_CREEP (1u<<9)
#define T_IMPLO (1u<<10)
#define T_RAIN (1u<<11)
#define T_GRIM (1u<<12)
#define T_CREM (1u<<13)
#define T_RAGE (1u<<14)
#define T_WITHER (1u<<15)
#define T_EMPOW (1u<<16)
#define T_ALLM (1u<<17)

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

/* Ledger order: the 17 seeded sources, then first writes */
#define N_AUTO 0
#define N_HAUNT 1
#define N_BURST 2
#define N_AGONY 3
#define N_IMMO 4
#define N_INCIN 5
#define N_FELG 6
#define N_IMP 7
#define N_BACK 8
#define N_BACKD 9
#define N_CHAOS 10
#define N_SIPHON 11
#define N_RAIN 12
#define N_HAVOC 13
#define N_RAGE 14
#define N_HOOD 15
#define N_BOLT 16
#define N_SPLASH 17
#define N_SULF 18
#define N_ECHO 19
#define N_REFL 20
#define N_SUNS 21
#define N_SOD 22
#define N_EVADE 23
#define N_BLOOD 24
#define N_ICE 25
#define N_LBOW 26
#define N_SABER 27
#define N_BV 28
#define N_SIGIL 29
#define N_RAVEN 30
#define N_SWARM 31
#define N_SWARMD 32
#define N_SCOURGE 33
#define N_DBLADE 34
#define N_DINO 35
#define N_SWIM 36

/* damage kinds (PreDamage_Increase / ArmorDamage_Increase) */
#define K_ATTACK 0  /* IsDamageAttack: the auto attack, Chaos Bolt; no damage type */
#define K_MAGIC 2   /* Magical Type spell (ATTACK_TYPE_NORMAL = Spells) */
#define K_PLAIN 3   /* untyped spell: Backdraft, the Fire Orb splash */
#define K_ENH 4     /* DAMAGE_TYPE_ENHANCED: no armour (INC_OFF: once more) (Havoc, Demon Rage, the Sulfuras echo) */

/* buttons (host ACTION_NAMES) */
#define B_FELG 0
#define B_WRATH 1
#define B_HAUNT 2
#define B_CB 3
#define B_SIPHON 4
#define B_TAP 5
#define TAP_VALUE (25.0 + 25.0 * LEVEL)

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
  double ha_e[MAXT][BS + 1], ha_m[MAXT][BS + 1]; int ha_n[MAXT]; double ha_t[MAXT], ha_lo[MAXT];  /* Haunt B00V */
  double ag_e[MAXT][BS + 1], ag_m[MAXT][BS + 1]; int ag_n[MAXT]; double ag_t[MAXT], ag_lo[MAXT];  /* Agony B08R */
  double ds_e[BS + 1], ds_m[BS + 1]; int ds_n; double ds_t, ds_lo;  /* Drain Soul B01L on the Warlock */
  double haunt_end[MAXT], wither[MAXT];
  double nxt[6], full_cd[6];
  double mana, mana_time, lm, hp;
  double white, dcs0, iint, dem_as, dem_crit, wrath_as;
  double imm_until, wrath_until, cb_until, sip_until, sip_at, sip_per, wave_at, wave_gap, imp_mass;
  double d_next[NDEM], d_die[NDEM], d_w[NDEM], d_raw[NDEM], d_wrath[NDEM], d_rev[NDEM], d_bolt[NDEM]; int d_kind[NDEM], d_n;
  int waves, casts;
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
#define HA_ARGS(s, t) (s)->ha_e[t], (s)->ha_m[t], &(s)->ha_n[t], &(s)->ha_t[t], &(s)->ha_lo[t]
#define AG_ARGS(s, t) (s)->ag_e[t], (s)->ag_m[t], &(s)->ag_n[t], &(s)->ag_t[t], &(s)->ag_lo[t]
#define DS_ARGS(s) (s)->ds_e, (s)->ds_m, &(s)->ds_n, &(s)->ds_t, &(s)->ds_lo
#define CH_MASS(s, t, now) bmass((s)->ch_e[t], (s)->ch_m[t], (s)->ch_n[t], (s)->ch_t[t], (s)->ch_lo[t], now)

double one(double m) { return (m < 1.0) ? m : 1.0; }
double haunted(const St* s, int t, double now) { return one(bmass(s->ha_e[t], s->ha_m[t], s->ha_n[t], s->ha_t[t], s->ha_lo[t], now)); }
double agonised(const St* s, int t, double now) { return one(bmass(s->ag_e[t], s->ag_m[t], s->ag_n[t], s->ag_t[t], s->ag_lo[t], now)); }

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

/* Ancient Voodoo Doll: the debuffs on dummy t the kernel tracks (Chill, Haunt, Agony, Immolate) */
double cls_buffs(const Row* r, St* s, int t, double now) {
  (void)r;
  return CH_MASS(s, t, now) + haunted(s, t, now) + agonised(s, t, now) + ((now < s->imm_until) ? 1.0 : 0.0);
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
/* Withered Soul: - 1 per Haunt application; Haunt: - 2 */
double taken_of_a(const Row* r, const St* s, double p1, double p2, int t, double now) {
  double a = 15.0 - s->wither[t];
  double m = haunted(s, t, now);
  if (m <= 0.0) return apoc_mult(r, s, a, p1, p2, t, now);
  return (1.0 - m) * apoc_mult(r, s, a, p1, p2, t, now) + m * apoc_mult(r, s, a - 2.0, p1, p2, t, now);
}
double taken_of(const Row* r, const St* s, double p1, double p2, int t, double now) { return inc_arm(r, t, taken_of_a(r, s, p1, p2, t, now)); }
double real_armor(const St* s, int t, double now) { return 15.0 - s->wither[t] - 2.0 * haunted(s, t, now); }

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

/* DCS: Demonwrath B033 + 35% */
double dcs(const St* s, double now) { return (now < s->wrath_until) ? s->dcs0 * 1.35 : s->dcs0; }

/* Destruction / Agent of Kil'jaeden: + 5 + 0.5 per Mastery; Demonic Empowerment: + 3 per summon */
double hero_crit(const Row* r, St* s, double now) {
  double chance = r->crit + ((SP_DEST || TM(r, T_ALLM)) ? 5.0 + 0.5 * WMAST(r, s) : 0.0);
  if (TM(r, T_EMPOW)) {
    double alive = 0.0;
    for (int i = 0; i < s->d_n; i++) if (s->d_die[i] > now) alive += s->d_w[i];
    chance += 3.0 * alive;
  }
  return chance;
}
double share01(double c) {
  c = (100.0 <= c) ? 100.0 : c;
  return ((0.0 >= c) ? 0.0 : c) / 100.0;
}
double crit_rating(const Row* r, const St* s, double now) {
  double b = r->rating;
  if (TM(r, T_CREM)) b += 0.15;
  if (TM(r, T_INCIN) && now < s->imm_until) b += 0.30;
  return b;
}
double crit_mult(const Row* r, St* s, double base, double now) {
  double mult = base + crit_rating(r, s, now);
  double c = share01(hero_crit(r, s, now));
  return 1.0 + c * (mult - 1.0);
}
double affli_flat(const St* s, int t, double now) { return SP_AFFL ? (5.0 + 0.07 * s->iint) * agonised(s, t, now) : 0.0; }
double mast_rate(const Row* r, St* s) { return (SP_AFFL || TM(r, T_ALLM)) ? 0.05 + 0.005 * WMAST(r, s) : 0.0; }

/* expected damage of one instance of the Warlock on dummy t, added count times */
double hit(const Row* r, St* s, int name, int kind, double raw, double pot_scale, double now, int t, double count, int chaos) {
  if (now >= FIGHT || count <= 0.0) return 0.0;
  if (kind == K_ENH) {
    double e = raw * INC_ENH(taken_of(r, s, 0.0, 0.0, t, now));
    add_src(s, name, e * count);
    if (s->direct && name != N_ECHO) inc_bv(s, t, now, count);
    return e;
  }
  double amount = raw + r->potency * pot_scale;
  if (SP_AFFL) amount += affli_flat(s, t, now);
  if (s->direct) amount *= pool_of(r, s, t, now, real_armor(s, t, now));
  if (kind == K_MAGIC) amount *= magic_bonus(r, s, now);
  else if (kind == K_ATTACK && INC_OFF) amount *= 1.0 + (((r->mask & S_ARUZ) && target_hp(now) <= 0.25) ? 0.18 : 0.0);
  else if (kind == K_ATTACK) amount *= 1.0 + atk_inc(r, s, now);
  if (r->glass) amount *= 1.15;
  if (s->direct) amount *= INC_MALLET(r, kind == K_PLAIN);
  if (chaos) amount *= 1.25;
  if (kind == K_ATTACK) amount *= crit_mult(r, s, 2.0, now);
  else if (kind == K_MAGIC && r->spell_crit) amount *= crit_mult(r, s, r->spell_mult, now);
  double p2 = INC_OFF ? 0.0 : (kind == K_MAGIC && (r->mask & S_VOID)) ? 2.0 : 0.0;
  double dealt = amount * taken_of(r, s, (kind == K_ATTACK) ? r->armor_pen : 0.0, p2, t, now);
  add_src(s, name, dealt * count);
  damage_mana(r, s, count);
  if (s->direct) {
    inc_bv(s, t, now, count);
    if (kind == K_MAGIC) inc_apoc(r, s, t, now, 1, count);
    if (s->hp_on) inc_dealt(r, s, now, dealt, count);
  }
  return dealt;
}

/* a demon's damage: Potency (Predaplant Thorn x 2 on attacks), Pet Damage, the DamageIncrease entries of the owner (inc =
 * Revel in Pain), Glass Cannon, Chaos, the summon crit on attacks */
double summon_hit(const Row* r, St* s, int name, double raw, double now, int t, double count, int attack, double inc, int chaos) {
  if (now >= FIGHT || count <= 0.0) return 0.0;
  double amount = raw * inc_hive(r, s, now) + r->potency * (attack ? r->attack_potency : 1.0);
  if (SP_AFFL) amount += affli_flat(s, t, now);
  amount *= 1.0 + r->pet_damage + inc_pet_bonus(r, s);
  double pool = 1.0 + inc;
  if (r->mask & S_MOTW) pool += 0.18;
  pool += r->x_sum;  /* Progenitor Orb, Void Hunter */
  if (attack) pool += (r->mask & S_REXX) ? 0.50 : 0.0;
  if (s->direct) pool += pool_owner(r, s, real_armor(s, t, now));
  amount *= pool;
  if (r->glass) amount *= 1.15;
  if (s->direct) amount *= INC_MALLET(r, 0) * inc_x_smul(r, attack);
  if (chaos) amount *= 1.25;
  if (attack) amount *= 1.0 + share01(s->dem_crit) * (1.0 + r->summon_rating);
  double dealt = amount * taken_of(r, s, 0.0, 0.0, t, now);
  add_src(s, name, dealt * count);
  if (r->mask & S_SKYF) {
    recover(r, s, now);
    gain_mana(r, s, 0.01 * dealt * (1.0 + 0.01 * (r->mana_max / 25.0)) * count);
  }
  if (s->direct) {
    inc_bv_summon(s, t, now, count);
    if (attack) inc_swim(r, s, t, now, count);
  }
  return dealt;
}

/* the Warlock's own Healing Type heals */
void own_heal(const Row* r, St* s, double amount) {
  if (s->direct) { heal_ht(r, s, amount, 1); return; }
  double v = s->hp + amount;
  s->hp = (v < r->hp) ? v : r->hp;
}

void malefic(const Row* r, St* s, int t, double now, double p) {
  if (r->mask & S_HOOD) hit(r, s, N_HOOD, K_MAGIC, 30.0 + 0.30 * s->iint, 1.0, now, t, p * chance01(0.33 * s->lm), 0);
}
void agony_apply(const Row* r, St* s, int t, double now, double p) {
  if (SP_DEST || p <= 0.0 || now >= FIGHT) return;  /* Destruction has no A0LI */
  bmaybe(AG_ARGS(s, t), now, 12.0, p, p);
  malefic(r, s, t, now, p);
}
double haunt_raw(const Row* r, const St* s, double now) {
  return (10.0 + 0.15 * s->iint) + (TM(r, T_DSOUL) ? 0.10 * dcs(s, now) : 0.0);
}
double creeping(const Row* r, const St* s, double now) { return TM(r, T_CREEP) ? 0.12 + 0.12 * dcs(s, now) / 100.0 : 0.0; }
/* Haunt_Apply with probability p */
void haunt_apply(const Row* r, St* s, int t, double now, double p) {
  if (p <= 0.0 || now >= FIGHT) return;
  if (TM(r, T_WITHER)) { double v = s->wither[t] + p; s->wither[t] = (v < 8.0) ? v : 8.0; }
  double again = p * haunted(s, t, now);
  if (again > 0.0) {
    hit(r, s, N_BURST, K_MAGIC, haunt_raw(r, s, now) * 10.0 * (1.0 + mast_rate(r, s) + creeping(r, s, now)), 1.0, now, t, again, 0);
    agony_apply(r, s, t, now, again);
  }
  bmaybe(HA_ARGS(s, t), now, 10.0, p, p);
  malefic(r, s, t, now, p);
}

double felguard_raw(const Row* r, const St* s, double now) {
  return 7.0 + (double)(int)(8.0 + 0.20 * dcs(s, now) + 0.02 * r->hp) + 1.0;
}
double imp_raw(const St* s, double now) { return 6.0 + (double)(int)(0.10 * dcs(s, now)) + 1.0; }
void spawn_demon(const Row* r, St* s, int felguard, double now, double w) {
  if (s->d_n >= NDEM) { if (!s->status) s->status = 5; return; }
  int i = s->d_n++;
  double life = felguard ? 12.0 * ((r->mask & S_SKULL) ? 1.2 : 1.0) : 10.0 + ((r->mask & S_SKULL) ? 1.2 : 0.0);
  s->d_kind[i] = felguard; s->d_next[i] = now; s->d_die[i] = now + life; s->d_w[i] = w;
  s->d_raw[i] = felguard ? felguard_raw(r, s, now) : imp_raw(s, now);
  s->d_wrath[i] = -1.0; s->d_rev[i] = 0.0; s->d_bolt[i] = now;
}
void drop_demon(St* s, int k) {
  s->d_n--;
  for (int i = k; i < s->d_n; i++) {
    s->d_kind[i] = s->d_kind[i + 1]; s->d_next[i] = s->d_next[i + 1]; s->d_die[i] = s->d_die[i + 1]; s->d_w[i] = s->d_w[i + 1];
    s->d_raw[i] = s->d_raw[i + 1]; s->d_wrath[i] = s->d_wrath[i + 1]; s->d_rev[i] = s->d_rev[i + 1]; s->d_bolt[i] = s->d_bolt[i + 1];
  }
}
/* Implosion: the chance x 0.75 per live imp (linear between whole imps), gathered for the next second */
void imp_roll(const Row* r, St* s, double now, double chance, double count) {
  if (!TM(r, T_IMPLO) || count <= 0.0 || now >= FIGHT) return;
  double n = s->imp_mass;
  for (int i = 0; i < s->d_n; i++) if (!s->d_kind[i] && s->d_die[i] > now) n += s->d_w[i];
  double factor = 1.0;
  while (n >= 1.0) { factor *= 0.75; n -= 1.0; }
  factor *= 1.0 - 0.25 * n;
  s->imp_mass += count * chance01(chance * factor * s->lm);
}

/* Backdraft_Damage around dummy t: full on it, half on the others within 200 */
void backdraft(const Row* r, St* s, double now, int t, double p, int hero) {
  if (p <= 0.0 || now >= FIGHT) return;
  double raw = 20.0 + 0.40 * dcs(s, now);
  if (r->mask & S_SARG) raw *= 1.25;
  for (int u = 0; u < s->targets; u++) {
    double part = (u == t) ? raw : raw / 2.0;
    if (hero) hit(r, s, N_BACK, K_PLAIN, part, 1.0, now, u, p, 0);
    else summon_hit(r, s, N_BACKD, part, now, u, p, 0, 0.0, 0);
  }
  if (SP_DEST && hero && s->nxt[B_CB] > now) {
    double v = s->nxt[B_CB] - 0.75 * p;
    s->nxt[B_CB] = (v > now) ? v : now;
  }
  imp_roll(r, s, now, 0.50, p);
}
void backdraft_on_attack(const Row* r, St* s, double now, int t, double crit_share, int hero, double weight) {
  if (SP_AFFL) return;  /* Siphon Life in place of A0QX */
  double chance = ((crit_share * 30.0 + (1.0 - crit_share) * 12.0) + 0.08 * dcs(s, now)) / 100.0;
  if (!hero) chance *= 0.5;
  if (TM(r, T_CREM)) chance *= 1.2;
  backdraft(r, s, now, t, chance01(chance * s->lm) * weight, hero);
}
/* Havoc: 12% of an attack of the Magic or Chaos type to every haunted enemy, ENHANCED */
void havoc(const Row* r, St* s, double now, double dealt, double count) {
  if (!TM(r, T_HAVOC)) return;
  for (int u = 0; u < s->targets; u++) hit(r, s, N_HAVOC, K_ENH, 0.12 * dealt, 0.0, now, u, haunted(s, u, now) * count, 0);
}
/* Demon Rage A09Z: 15% to the others, alone the target takes it itself */
void demon_rage(const Row* r, St* s, double now, int t, double dealt, double w) {
  if (!TM(r, T_RAGE)) return;
  for (int u = 0; u < s->targets; u++)
    if (u != t || s->targets == 1) hit(r, s, N_RAGE, K_ENH, 0.15 * dealt, 0.0, now, u, w, 0);
}

void demon_attack(const Row* r, St* s, int i, double now) {
  double w = s->d_w[i], inc = 0.50 * s->d_rev[i], swing;  /* Revel in Pain B08Y: the next damage of the demon */
  s->d_rev[i] = 0.0;
  agony_apply(r, s, 0, now, chance01(0.05 * s->lm) * w);
  if (!s->d_kind[i]) {
    double dealt = summon_hit(r, s, N_IMP, s->d_raw[i], now, 0, w, 1, inc, 0);
    havoc(r, s, now, dealt, w);
    swing = 1.35;
  } else {
    int chaos = TM(r, T_WGUARD) ? 1 : 0;
    double dealt = summon_hit(r, s, N_FELG, s->d_raw[i], now, 0, w, 1, inc, chaos);
    if (chaos) havoc(r, s, now, dealt, w);
    demon_rage(r, s, now, 0, dealt, w);
    swing = 1.5 * (TM(r, T_CONSUM) ? 1.20 : 1.0);
  }
  backdraft_on_attack(r, s, now, 0, share01(s->dem_crit), 0, w);
  double speed = r->summon_speed + ((SP_DEMO || TM(r, T_ALLM)) ? 0.08 + 0.006 * WMAST(r, s) : 0.0) + ((now < s->d_wrath[i]) ? s->wrath_as : 0.0);
  s->d_next[i] = now + swing / (1.0 + speed);
}

void haunt_tick(const Row* r, St* s, double now) {
  double raw = haunt_raw(r, s, now);
  for (int t = 0; t < s->targets; t++) {
    double m = haunted(s, t, now);
    if (m <= 0.0) continue;
    int n = (TM(r, T_GRASP) && t == 0 && now < s->sip_until) ? 2 : 1;
    for (int i = 0; i < n; i++) {
      hit(r, s, N_HAUNT, K_MAGIC, raw, 1.0, now, t, m, 0);
      agony_apply(r, s, t, now, m * chance01(0.20 * s->lm));
      if (TM(r, T_DSOUL)) bmaybe(DS_ARGS(s), now, 6.0, 0.0, m * chance01(0.12 * s->lm));
    }
  }
}
void agony_tick(const Row* r, St* s, double now) {
  double revels = 0.0;
  for (int t = 0; t < s->targets; t++) {
    double m = agonised(s, t, now);
    if (m <= 0.0) continue;
    hit(r, s, N_AGONY, K_MAGIC, 5.0 + 0.10 * s->iint, 1.0, now, t, m, 0);
    revels += m * chance01(0.20 * s->lm);
  }
  if (SP_DEMO && revels > 0.0) {  /* a random demon without the buff */
    double free = 0.0;
    for (int i = 0; i < s->d_n; i++) free += s->d_w[i] * (1.0 - s->d_rev[i]);
    if (free > 0.0)
      for (int i = 0; i < s->d_n; i++) {
        double v = s->d_rev[i] + revels * (1.0 - s->d_rev[i]) / free;
        s->d_rev[i] = (v < 1.0) ? v : 1.0;
      }
  }
}
void immolate_tick(const Row* r, St* s, double now) {
  if (now >= s->imm_until) return;
  double raw = 5.0 + 0.10 * dcs(s, now);
  for (int t = 0; t < s->targets; t++) {
    double count = 1.0 + chance01(r->crit / 100.0 * s->lm);
    if (TM(r, T_GRASP)) count += chance01(0.20 * s->lm) * agonised(s, t, now);
    hit(r, s, N_IMMO, K_MAGIC, raw, 1.0, now, t, count, 0);
  }
}
void siphon_tick(const Row* r, St* s, double now) {
  hit(r, s, N_SIPHON, K_MAGIC, (10.0 + 5.0 * LEVEL + 0.65 * s->iint) / 4.0, 1.0, now, 0, 1.0, 0);
  own_heal(r, s, (18.0 + 0.08 * r->hp) / 4.0);
  agony_apply(r, s, 0, now, chance01(0.05 * s->lm));
  if (TM(r, T_LEECH)) haunt_apply(r, s, 0, now, chance01(0.04 * s->lm));
  imp_roll(r, s, now, 0.20, 1.0);
}
void fire_wave(const Row* r, St* s, double now) {
  double raw = 5.0 + 0.20 * dcs(s, now);
  for (int t = 0; t < s->targets; t++) hit(r, s, N_RAIN, K_MAGIC, raw, 1.0, now, t, 1.0, 0);
  double v = now + 8.0;
  s->imm_until = (v > s->imm_until) ? v : s->imm_until;
  if (!SP_AFFL) {
    double p = chance01((5.0 + 0.20 * r->crit) / 100.0 * s->lm);
    for (int t = 0; t < s->targets; t++) backdraft(r, s, now, t, p, 1);
  }
}

int summons_up(const St* s, double now) { (void)now; return s->d_n > 0; }

/* Backdraft level 1: every attack of the Warlock heals it (Healing Type) */
void backdraft_heal(const Row* r, St* s, double now, double n) {
  if (!SP_AFFL && n > 0.0) {
    double a = 12.0 + (0.25 * dcs(s, now) + 0.015 * r->hp);
    if (s->direct) heal_mod(r, s, a, n, 1, 1, 1);
    else own_heal(r, s, a);
  }
}

void hero_attack(const Row* r, St* s, double now) {
  double chance = hero_crit(r, s, now);
  double c = share01(chance);
  agony_apply(r, s, 0, now, chance01(0.05 * s->lm));
  backdraft_heal(r, s, now, 1.0);
  /* Roar on the base damage only; Drain Soul A0R1 (5 + 5 x target level) is not in DCS */
  double raw = ((now < s->wrath_until) ? s->white * 1.35 : s->white) + r->damage;
  if (TM(r, T_DSOUL)) raw += (5.0 + 5.0 * LEVEL) * bmass(s->ds_e, s->ds_m, s->ds_n, s->ds_t, s->ds_lo, now);
  if (s->direct && (r->imask & I_SERA)) raw += 0.01 * s->hp_max;  /* Blade of the Fallen Seraph */
  double scale = INC_AUTO(r);
  double dealt = hit(r, s, N_AUTO, K_ATTACK, raw, r->attack_potency, now, 0, scale, 0);
  havoc(r, s, now, dealt, scale);
  backdraft_on_attack(r, s, now, 0, c, 1, 1.0);
  if (now < s->cb_until) {  /* the bolt: a code attack */
    s->cb_until = -1.0;
    backdraft_heal(r, s, now, 1.0);
    double bolt = (75.0 + 1.5 * dcs(s, now)) * (1.0 + 0.01 * r->crit);
    if (TM(r, T_CHAOTIC)) bolt *= 1.255;  /* 1 + 0.01 .. 0.50 */
    double cb = hit(r, s, N_CHAOS, K_ATTACK, bolt, r->attack_potency, now, 0, 1.0, 1);
    havoc(r, s, now, cb, 1.0);
    backdraft_on_attack(r, s, now, 0, c, 1, 1.0);
    if (s->direct) {
      double mult = 2.0 + crit_rating(r, s, now);
      { int oc = s->code_at; if (1) s->code_at = 1;
      inc_on_attack(r, s, 0, now, 1.0, chance, mult, r->intel, dcs(s, now));
      s->code_at = oc; }
      inc_longbow(r, s, now, 0, 1.0, c, dcs(s, now), s->targets);
      if (summons_up(s, now)) inc_dino(r, s, 0, now, 1.0);
      inc_code(r, s, 0, now, 1.0, chance, mult, cb, 0);
    }
  }
  recover(r, s, now);
  double gain = r->attack_mana + r->attack_mana_pct * r->mana_max;
  if (r->attack_mana_crit != 0.0) {
    double c2 = (r->crit_raw < 100.0) ? r->crit_raw : 100.0;
    gain *= 1.0 + c2 / 100.0;
  }
  gain_mana(r, s, gain);
  if (s->direct) {
    double mult = 2.0 + crit_rating(r, s, now);
    if (s->hp_on) attack_heal(r, s, now, dealt * scale);
    inc_on_attack(r, s, 0, now, 1.0, chance, mult, r->intel, dcs(s, now));
    inc_longbow(r, s, now, 0, 1.0, c, dcs(s, now), s->targets);  /* ranged */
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
    for (int t = 0; t < s->targets; t++) hit(r, s, N_SPLASH, K_PLAIN, 20.0 + 0.35 * r->intel, 1.0, now, t, 1.0, 0);
  if (r->mask & S_SULF) {
    if (s->armed) {
      s->armed = 0;
      for (int t = 0; t < s->targets; t++) hit(r, s, N_SULF, K_MAGIC, r->intel, 1.0, now, t, 1.0, 0);
    }
    /* the echo: a copy of the white hit, DAMAGE_TYPE_ENHANCED (no Potency, pool, type or crit) */
    double p = 0.10 * (1.0 + r->luck);
    double echo = hit(r, s, N_ECHO, K_ENH, dcs(s, now), 0.0, now, 0, p, 0);
    if (s->direct) { inc_bv(s, 0, now, p); inc_echo(r, s, now, chance, 2.0 + crit_rating(r, s, now), echo * p); }
  }
  ap_attack(&s->ap, now, 100.0 * c);
}

/* PreDamage_Heroes / OnDamage_Heroes of the echo and the stab (IsDamageAttack; the echo keeps the hero's Magic attack
 * type: Havoc). The echo never crits. */
void cls_on_code(const Row* r, St* s, int t, double when, double own, double echo, double stab, double crit, double dealt) {
  (void)own;
  double n = echo + stab;
  if (n > 0.0) {
    agony_apply(r, s, t, when, n * chance01(0.05 * s->lm));
    backdraft_heal(r, s, when, n);
    if (echo > 0.0) backdraft_on_attack(r, s, when, t, 0.0, 1, echo);
    if (stab > 0.0) backdraft_on_attack(r, s, when, t, crit, 1, stab);
    if (dealt > 0.0 && stab <= 0.0) havoc(r, s, when, dealt, 1.0);
  }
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
  return ((name == B_CB || name == B_TAP) ? now : now + (CAST_POINT + CAST_BACKSWING)) + r->cast_lock;
}

double attack_interval(const Row* r, St* s, double now) {
  double swing = 1.85 * ((r->mask & S_GALA) ? 1.20 : 1.0);
  if (s->direct && (r->imask & I_BHOWL)) swing *= 1.0 - (1.0 - hero_ratio(s, now)) * 0.30;
  double speed = r->aspd + ap_bonus(&s->ap, now);
  if (now < s->wrath_until) speed += s->wrath_as;
  if (s->direct && (r->imask & I_BMASK)) speed += 0.28 * bm_active(s, now);
  speed = (-0.8 >= speed) ? -0.8 : speed;
  speed = (4.0 <= speed) ? 4.0 : speed;
  return swing / (1.0 + speed);
}

/* ---- incoming-layer hooks ---- */
void item_dmg(const Row* r, St* s, int name, double raw, int t, double when, int magical_type, double count) {
  const int na = s->noarm;  /* DAMAGE_TYPE_MAGIC: no armour */
  s->noarm = 0;
  if (count <= 0.0 || when >= FIGHT) return;
  double amount = raw / count + r->potency;
  if (SP_AFFL) amount += affli_flat(s, t, when);
  amount *= pool_of(r, s, t, when, real_armor(s, t, when));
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
  if (INC_PROC_DMG(name)) inc_bv(s, t, when, count);
  damage_mana(r, s, count);
  if (s->hp_on) inc_dealt(r, s, when, dealt / count, count);
}
void cls_chill(const Row* r, St* s, int t, double when, double p) {
  inc_ice(r, s, t, when, p, 0);
  bmaybe(CH_ARGS(s, t), when, 4.0, p, p);
}
/* Dinokeeper's Warmace: the summon with the most max life attacks for 1.6 x DCS: a Felguard (200 + 35% of the hero's max
 * life), else an imp */
void cls_dino(const Row* r, St* s, int t, double when, double w) {
  if (!s->d_n) return;
  int k = 0;
  for (int i = 0; i < s->d_n; i++) if (s->d_kind[i]) { k = 1; break; }
  agony_apply(r, s, t, when, chance01(0.05 * s->lm) * w);
  double dealt = summon_hit(r, s, N_DINO, 1.6 * dcs(s, when), when, t, w, 1, 0.0, 0);
  if (k) demon_rage(r, s, when, t, dealt, w);
  backdraft_on_attack(r, s, when, t, share01(s->dem_crit), 0, w);
}
void cls_swim(const Row* r, St* s, int t, double when, double w) {
  summon_hit(r, s, N_SWIM, 75.0, when, t, w, 0, 0.0, 0);
}

void cls_attacked(const Row* r, St* s, int j, double now, double m) { (void)r; (void)s; (void)j; (void)now; (void)m; }
void cls_taken(const Row* r, St* s, double now, double m, double axe) { (void)r; (void)s; (void)now; (void)m; (void)axe; }
void cls_evade(const Row* r, St* s, int j, double now, double evaded) { (void)r; (void)s; (void)j; (void)now; (void)evaded; }
double cls_hit(const Row* r, St* s, double now) { (void)r; (void)s; (void)now; return 1.0; }
/* hooks of the code attacks' item effects (inc_code_flush) */
double cls_dcs(const Row* r, const St* s, double when) { (void)r; return dcs(s, when); }
double cls_enh(const Row* r, St* s, int t, double when) { return INC_ENH(taken_of(r, s, 0.0, 0.0, t, when)); }

double cls_primary(const Row* r) { return r->intel; }
void cls_lifesteal(const Row* r, St* s, double amount) { (void)r; (void)s; (void)amount; }
double cls_heal_flat(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
double cls_heal_mod(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
void cls_own_heal(const Row* r, St* s, double total) { (void)r; (void)s; (void)total; }

@INC_C2@

/* warlock._simulate for one policy: spread, tap (0 never, 1 when the mana fits, 2 on cooldown), siphon */
void fight_policy(Row* r, St* sp, int spread, int tap, int siphon) {
#define s (*sp)
#if REPORT
  s.nact = 0;
#endif
  s.nord = 0; s.seen = 0UL;
  for (int id = 0; id < 17; id++) { s.seen |= 1UL << id; s.ord[s.nord++] = id; s.src[id] = 0.0; }
  s.status = 0; s.direct = !INC_OFF;
  s.lm = 1.0 + r->luck;
  const int targets = r->targets;
  s.targets = targets;
  s.iint = (double)(int)r->intel;  /* GetHeroStatBJ */
  s.white = 18.0 + 0.75 * s.iint;
  s.dcs0 = s.white + r->damage;
  s.wrath_as = 0.15 + (TM(r, T_FURY) ? 0.20 : 0.0);
  s.dem_crit = r->summon_crit + ((r->mask & S_MOTW) ? 7.0 : 0.0);
  if (TM(r, T_EMPOW)) s.dem_crit += 10.0 + 0.25 * r->crit;
  for (int t = 0; t < MAXT; t++) {
    s.ch_n[t] = 0; s.ch_t[t] = 0.0; s.ch_lo[t] = INFINITY;
    s.ha_n[t] = 0; s.ha_t[t] = 0.0; s.ha_lo[t] = INFINITY;
    s.ag_n[t] = 0; s.ag_t[t] = 0.0; s.ag_lo[t] = INFINITY;
    s.haunt_end[t] = -1.0; s.wither[t] = 0.0;
  }
  s.ds_n = 0; s.ds_t = 0.0; s.ds_lo = INFINITY;
  s.mana = r->mana_max; s.mana_time = 0.0; s.hp = r->hp;
  s.armed = 0; s.imm_until = -1.0; s.wrath_until = -1.0; s.cb_until = -1.0; s.sip_until = -1.0; s.sip_at = 0.0; s.sip_per = 0.0;
  s.waves = 0; s.wave_at = 0.0; s.wave_gap = 0.0; s.imp_mass = 0.0; s.d_n = 0; s.casts = 0;
  ap_init(&s.ap, GM(r, G_FREN) ? frenzy_chance(r->luck) : 0.0, (r->mask & S_SILM) ? SILENT_AS : 0.0,
          (r->mask & S_SILM) ? SILENT_DUR : 0.0);
  inc_init(r, &s, targets, tap != 0, 0);
  s.bv_g = GM(r, G_BV) ? 1 : 0;
  s.bv_on = INC_BV_ON(r, s.bv_g);
#if INC_OFF
  s.hits_on = 0; s.hp_on = 0;
#endif
  const double base_cd[6] = {12.0, 6.0, 7.0, 12.0, 3.0, 4.0};
  const double cost[6] = {40.0, 40.0, 35.0, 40.0, 20.0, 0.0};
  const double FAR_AT = FIGHT * 10.0;
  for (int b = 0; b < 6; b++) { s.nxt[b] = 0.0; s.full_cd[b] = 0.0; }
  double next_attack = 0.0, busy = 0.0, clock = 0.0;
  double haunt_at = 1.0, agony_at = 1.0, imm_at = 1.0, flush_at = 1.0;
  int hit_j = -1, hit_k = -1;
  int guard = 0;
  if (s.direct) inc_start(r, &s);
  while (1) {
    guard += 1;
    if (guard > 400000) break;
    if (s.status) break;
    if (s.direct) {
      inc_bv_flush(r, &s, r->intel, 0);
      /* Chromatic Hourglass: Q = Haunt A0QW */
      s.nxt[B_HAUNT] = inc_hourglass(r, &s, s.last_w, s.nxt[B_HAUNT], cooldown_of(7.0, r, (r->mask & S_GAZE) ? 1.5 : 0.0));
    }
    double free_at = (busy >= clock) ? busy : clock;
    free_at = (free_at >= s.sip_until) ? free_at : s.sip_until;
    double attack_at = (next_attack >= free_at) ? next_attack : free_at;
    double cast_at = FAR_AT;
    int choice = -1;
    for (int b = 0; b < 6; b++) {
      if ((b == B_CB && !SP_DEST) || (b == B_SIPHON && !siphon) || (b == B_TAP && !tap)) continue;
      double ready = (s.nxt[b] >= free_at) ? s.nxt[b] : free_at;
      if (b == B_TAP) {
        double health = s.hp_on ? s.hp_health : s.hp;
        if (health - TAP_VALUE < 0.30 * r->hp) continue;
        double wait = ready - s.mana_time;
        double guess = s.mana + r->mana_regen * ((wait > 0.0) ? wait : 0.0);
        guess = (guess < r->mana_max) ? guess : r->mana_max;
        if (tap == 1 && guess > r->mana_max - 0.40 * TAP_VALUE) continue;
      }
      if (b == B_WRATH) {  /* again when it runs out or a Felguard lacks it */
        double due = s.wrath_until - 1.0;
        for (int i = 0; i < s.d_n; i++)
          if (s.d_kind[i] && s.d_die[i] > ready && s.d_wrath[i] < s.d_die[i]) {
            double a = s.d_next[i] - 0.5, w = s.d_wrath[i] - 1.0;
            a = (a >= w) ? a : w;
            if (a < due) due = a;
          }
        ready = (ready >= due) ? ready : due;
      }
      if (b == B_SIPHON && ready >= FIGHT - 0.5) continue;
      if (ready < cast_at - 1e-9) { cast_at = ready; choice = b; }
    }
    double unit_at = FAR_AT, bolt_at = FAR_AT;
    int unit = -1, bolt = -1;
    for (int i = 0; i < s.d_n; i++) {
      double at = (s.d_next[i] < s.d_die[i]) ? s.d_next[i] : s.d_die[i];
      if (at < unit_at) { unit_at = at; unit = i; }
      if ((r->mask & S_ASHEN) && s.d_bolt[i] < s.d_die[i] && s.d_bolt[i] < bolt_at) { bolt_at = s.d_bolt[i]; bolt = i; }
    }
    double wave = s.waves ? s.wave_at : FAR_AT;
    double sip = (s.sip_at <= s.sip_until + 1e-9) ? s.sip_at : FAR_AT;
    double moment = attack_at;
    if (cast_at < moment) moment = cast_at;
    if (unit_at < moment) moment = unit_at;
    if (bolt_at < moment) moment = bolt_at;
    if (wave < moment) moment = wave;
    if (sip < moment) moment = sip;
    if (haunt_at < moment) moment = haunt_at;
    if (agony_at < moment) moment = agony_at;
    if (imm_at < moment) moment = imm_at;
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
    if (moment == sip) {
      s.sip_at = moment + s.sip_per;
      siphon_tick(r, &s, moment);
      if (s.hp_on) dinc_update(r, &s);
      continue;
    }
    if (moment == wave) {
      s.waves--;
      s.wave_at = moment + s.wave_gap;
      fire_wave(r, &s, moment);
      continue;
    }
    if (moment == haunt_at) {
      haunt_tick(r, &s, moment);
      haunt_at = moment + 1.0 / (1.0 + mast_rate(r, &s) + creeping(r, &s, moment));
      continue;
    }
    if (moment == agony_at) {
      agony_tick(r, &s, moment);
      agony_at = moment + 1.0 / (1.0 + creeping(r, &s, moment));
      continue;
    }
    if (moment == imm_at) {
      immolate_tick(r, &s, moment);
      imm_at = moment + 1.5 / (1.0 + mast_rate(r, &s));
      continue;
    }
    if (moment == flush_at) {
      double weight = s.imp_mass;
      s.imp_mass = 0.0;
      if (weight > 1e-12) spawn_demon(r, &s, 0, moment, weight);
      flush_at = moment + 1.0;
      continue;
    }
    if (bolt >= 0 && moment == bolt_at) {
      s.d_bolt[bolt] = moment + 2.0;
      for (int t = 0; t < targets; t++)  /* Phoenix Fire: a random enemy */
        summon_hit(r, &s, N_BOLT, 10.0 + 0.10 * s.iint, moment, t, s.d_w[bolt] / (double)targets, 0, 0.0, 0);
      continue;
    }
    if (unit >= 0 && moment == unit_at) {
      if (s.d_die[unit] <= s.d_next[unit]) drop_demon(&s, unit);
      else demon_attack(r, &s, unit, moment);
      continue;
    }
    if (choice >= 0 && cast_at <= attack_at) {
      if (!pay(r, &s, cost[choice], moment)) { s.nxt[choice] = moment + 0.25; continue; }
      int instant = choice == B_CB || choice == B_TAP;  /* Absk, AOwk */
      double hit_t = instant ? moment : moment + CAST_POINT;
      busy = cast(r, &s, choice, moment, cost[choice]);
      s.full_cd[choice] = cooldown_of(base_cd[choice], r, (choice == B_HAUNT && (r->mask & S_GAZE)) ? 1.5 : 0.0);
      s.nxt[choice] = moment + s.full_cd[choice];
      if (choice == B_FELG) {
        s.imm_until = hit_t + 8.0;
        for (int t = 0; t < targets; t++) {
          if (TM(r, T_INCIN))
            hit(r, &s, N_INCIN, K_MAGIC, (5.0 + 0.10 * dcs(&s, hit_t)) * 8.0 * (1.0 + mast_rate(r, &s)), 1.0, hit_t, t, 1.0, 0);
          malefic(r, &s, t, hit_t, 1.0);
        }
        if (TM(r, T_RAIN)) {
          double speed = 0.5 * (r->aspd + ((hit_t < s.wrath_until) ? s.wrath_as : 0.0));
          s.waves = (int)(5.0 * (1.0 + speed) + 0.5);
          s.wave_gap = 1.0 / (1.0 + speed);
          s.wave_at = hit_t + s.wave_gap;
        }
        for (int i = 0; i < (SP_DEMO ? 2 : 1); i++) spawn_demon(r, &s, 1, hit_t, 1.0);
      } else if (choice == B_WRATH) {
        own_heal(r, &s, 0.60 * (200.0 + 1.00 * s.iint));
        /* Get_Felguard_AD_Scaling / Get_Imp_AD_Scaling run before the new B033 lands */
        double fel = felguard_raw(r, &s, hit_t), imp = imp_raw(&s, hit_t);
        for (int i = 0; i < s.d_n; i++) { s.d_wrath[i] = hit_t + 10.0; s.d_raw[i] = s.d_kind[i] ? fel : imp; }
        s.wrath_until = hit_t + 10.0;
      } else if (choice == B_HAUNT) {
        int target = 0;
        if (spread)
          for (int t = 0; t < targets; t++) {
            if (s.haunt_end[t] <= hit_t) { target = t; break; }
            if (s.haunt_end[t] < s.haunt_end[target]) target = t;
          }
        s.haunt_end[target] = hit_t + 10.0;
        haunt_apply(r, &s, target, hit_t, 1.0);
      } else if (choice == B_CB) {
        s.cb_until = moment + 4.0;
      } else if (choice == B_TAP) {
        if (s.hp_on) { hp_add(&s, -TAP_VALUE); dinc_update(r, &s); }
        if (s.direct) taken_event(r, &s, moment, 1.0, 0.0);  /* damage from negm: Seal of the Black Empire, Warlord's Battlemask */
        else s.hp -= TAP_VALUE;
        gain_mana(r, &s, 0.40 * TAP_VALUE);
        if (r->mask & S_GULD)
          for (int o = 0; o < B_TAP; o++)
            if (s.nxt[o] > moment) {
              double v = s.nxt[o] - 0.08 * s.full_cd[o];
              s.nxt[o] = (v > moment) ? v : moment;
            }
      } else {
        /* channelled until it is full or another ability is ready */
        s.sip_per = 0.25 / (1.0 + mast_rate(r, &s));
        double stop = hit_t + 6.0;
        for (int o = 0; o <= B_HAUNT; o++) {
          double when = s.nxt[o];
          if (o == B_WRATH) { double w = s.wrath_until - 1.0; when = (when >= w) ? when : w; }
          if (when > hit_t && when < stop) stop = when;
        }
        s.sip_until = (hit_t + s.sip_per >= stop) ? hit_t + s.sip_per : stop;
        s.sip_at = hit_t + s.sip_per;
      }
      s.casts++;
      if (TM(r, T_GRIM) && s.casts % 8 == 0) spawn_demon(r, &s, 1, hit_t, 1.0);
      next_attack = (next_attack >= busy) ? next_attack : busy;
      continue;
    }
    hero_attack(r, &s, moment);
    if (s.hp_on) dinc_update(r, &s);
    next_attack = moment + attack_interval(r, &s, moment);
  }
  if (s.direct && !s.status) inc_bv_flush(r, &s, r->intel, 1);
#if REPORT
  recover(r, &s, FIGHT);
#endif
#undef s
}

/* warlock.POLICIES: spread + 2 x tap + 6 x siphon */
#if SPEC == 0
#define NPOL 4
__constant int POLS[NPOL] = {4, 5, 0, 1};
#elif SPEC == 1
#define NPOL 3
__constant int POLS[NPOL] = {4, 5, 0};
#else
#define NPOL 4
__constant int POLS[NPOL] = {10, 11, 5, 4};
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
    fight_policy(r, &s, POLS[p] % 2, (POLS[p] % 6) / 2, POLS[p] / 6);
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

/* warlock.stats_of(build) */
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
  if (GM(r, G_FORT)) intel += 4.0 + 2.0 * LEVEL;  /* Acquire_Glyph: the primary attribute */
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
KERNEL = (KERNEL.replace("@INC_HEAD@", INC.INC_HEAD + "#define NINC %d\n" % INC.NINC + INC.spell_code("warlock"))
          .replace("@INC_ROW_FIELDS@", INC.INC_ROW_FIELDS).replace("@INC_ST_FIELDS@", INC.INC_ST_FIELDS)
          .replace("@INC_C1@", INC.INC_C1).replace("@INC_C2@", INC.INC_C2))
KERNEL = KERNEL.replace("#pragma OPENCL FP_CONTRACT OFF\n", "#pragma OPENCL FP_CONTRACT OFF\n" + AP.C, 1)

SPECIAL_BITS = {
    "I0BR": 0, "I07O": 1, "I0JO": 2, "I0QT": 3, "tlum": 4, "I0JA": 5, "I096": 6, "I03C": 7, "I00L": 8,
    "I00Y": 9, "I07P": 10, "I048": 11, "I0FW": 12, "I0AV": 13, "I0TS": 14, "I0TT": 15, "I0TU": 16, "I06B": 17,
    "I0QN": 18, "I052": 19, "I07Y": 20, "I055": 21, "I05W": 22, "I04A": 23, "I0GQ": 24, "I0NL": 25, "I0T2": 26,
    "I0OH": 27, "I0TV": 28, "I0TW": 29, "I0TX": 30,
}
TALENT_BITS = {
    "I0M2": 0, "I0LY": 1, "I0M4": 2, "I043": 3, "I0PJ": 4, "I0LX": 5, "I0M3": 6, "I0M1": 7, "I0LZ": 8,
    "I0PK": 9, "I040": 10, "I0TQ": 11, "I0M0": 12, "I0PM": 13, "I0PL": 14, "I0TR": 15, "I0PI": 16, "I0TP": 17,
    "I0MD": 21, "I0MC": 22,  # pages
}
GLYPH_BITS = {"I0H3": 20, "I0EN": 17, "I0H4": 18, "I0HB": 19, "I0H5": 16, "I0AV": 0, "I0JA": 1, "I07B": 2, "I0EK": 3, "I0HC": 4, "I0OF": 5, "I0EJ": 6, "I0GZ": 7, "I0H0": 8, "I0H6": 9,
              "I0OH": 10}
NO_EFFECT = frozenset()
SPECS = {"demonology": 0, "destruction": 1, "affliction": 2}
# every build runs the direct path; -DINC_OFF=1 replays the Part-A fixtures
INCOMING_TALENTS = frozenset()
INCOMING_ITEMS = INC.INCOMING_ITEMS
MODEL_FIX_ITEMS = frozenset({"I07W", "I08P", "I06O", "I041", "I0DC", "ram1", "I0HH", "I09E", "I0HR", "I06K", "I07U",
                             "I07Y", "I055", "lgdh", "I08J", "I0P2", "I0FF", "I0NS", "I0CZ"})
MODEL_FIX_GLYPHS = frozenset({"I0H6"})

# Level-15 Warlock O00A (map 2.5.2c), Attribute Bonus A0F6 rank 1: + 4 STR, + 4 INT
LEVEL = 15
BASE_STR = int(12 + (LEVEL - 1) * 1.2) + 4
WHITE_AGI = int(9 + (LEVEL - 1) * 0.9)
BASE_AGI = WHITE_AGI
BASE_INT = int(29 + (LEVEL - 1) * 2.9) + 4
BASE_HP = 230.0
WHITE_BASE = 18.0


def level_stats(LEVEL: int) -> list:
    """[INT, STR, AGI] of the hero's sheet without items at a level."""
    BASE_STR = int(12 + (LEVEL - 1) * 1.2) + 4
    WHITE_AGI = int(9 + (LEVEL - 1) * 0.9)
    BASE_AGI = WHITE_AGI
    BASE_INT = int(29 + (LEVEL - 1) * 2.9) + 4
    return [float(BASE_INT), float(BASE_STR), float(BASE_AGI)]


SWING = 1.85
HERO_CLASS = "Warlock"
TALENT_NAMES = {
    "I0M2": "Wrathguard", "I0LY": "Drain Soul", "I0M4": "Chaotic Energies", "I043": "Incinerate",
    "I0PJ": "Soul Leech", "I0LX": "Malefic Grasp", "I0M3": "Havoc", "I0M1": "Demonic Fury",
    "I0LZ": "Consumption", "I0PK": "Acceleration", "I040": "Implosion", "I0TQ": "Rain of Fire",
    "I0M0": "Grimoire of Service", "I0PM": "Cremation", "I0PL": "Demon Rage", "I0TR": "Withered Soul",
    "I0PI": "Demonic Empowerment", "I0TP": "Mastery of All",
}
IGNORED_TALENTS = frozenset({"I0MD", "I0MC"})
_HEALTH_LINE = re.compile(r"^\+\s*(\d+)\s+Health\s*$", re.I | re.M)
_PET_LINE = re.compile(r"^\+\s*(\d+)%\s+Pet Damage\s*$", re.I | re.M)
LAYER_SOURCES = ("Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard", "Bloodlord's Regalia",
                 "Ice Cleaver", "Dark Ranger's Longbow", "Saberclaws", "Glyph of Blood Violence", "Sigil of Al'ar",
                 "Black Raven", "Signet of the Swarm", "Signet of the Swarm (DISEASE)", "Crown of the Scourgelord",
                 "Sinister Deathblade", "Dinokeeper's Warmace", "Shugi's Swimsuit")


def warlock_tables(space, items, sources) -> dict:
    """class_cl.character_tables with the intellect primary fold and the class per-piece columns."""
    from sunken_sim import shadow
    from sunken_sim.stacking import stack_fields

    t = C.character_tables(space, items, sources, SPECIAL_BITS, TALENT_BITS, GLYPH_BITS, NO_EFFECT,
                           [*level_stats(C.hero_level()), float(BASE_HP)], "Warlock")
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


class WarlockCL(C.ExactCL):
    hero = "warlock"
    POLICIES = {"demonology": 4, "destruction": 3, "affliction": 4}
    PYTHON = False  # sunken_sim.warlock removed 2026-12-23 (Part A): fixtures + report mode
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
    NSRC, MAXA = 44, 160

    SOURCE_NAMES = ("Автоатака", "Haunt", "Haunt (повтор)", "Agony", "Immolate", "Incinerate", "Felguard", "Imp", "Backdraft",
                    "Backdraft (демоны)", "Chaos Bolt", "Siphon Life", "Rain of Fire", "Havoc", "Demon Rage", "Malefic Hood",
                    "Firebolt", "Всплеск огня", "Sulfuras", "Sulfuras (удар)", *LAYER_SOURCES) + INC.EX_SOURCES
    ACTION_NAMES = ("Summon Felguard", "Demonwrath", "Haunt", "Chaos Bolt", "Siphon Life", "Life Tap")

    @staticmethod
    def module():
        raise RuntimeError("warlock: the Python fight model was removed (2026-12-23)")

    def tables(self, space, items, sources):
        return warlock_tables(space, items, sources)

    def timeline_key(self, build):
        # warlock.simulate has no fight cache: every trial is scored on its own points
        from dataclasses import fields

        return tuple((f.name, getattr(build, f.name)) for f in fields(build) if f.name.endswith("_points"))


oracle = C.oracle
parity = C.parity
parity_full = C.parity_full
random_builds = C.random_builds
self_check = C.self_check
