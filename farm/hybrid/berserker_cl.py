"""Exact float64 OpenCL kernel for Berserker fights (Headhunter, Poison, Fury).

One work-item scores one fight: unrank the six items, fold the sheet like
the removed ``sunken_sim.berserker.stats_of`` (agility primary, Blood Fury agility from
health, Gift of the Blood God, Hemotoxin, typed adds, luck and health from
tooltips) and run the fight of the removed ``berserker.simulate`` with its Ledger sums in insertion order.

``berserker.simulate`` has no timeline cache, so every row is its own fight.
Two library calls of the sim are not computed on the device:

* ``x ** y`` (Python ``float.__pow__``, the host libm ``pow``) in the Surge of
  Toxins proc chances: looked up by the exact (base, exponent) bits in a table
  that the host fills with its own ``**``; a miss returns status 7 and the
  host adds the value and runs the rows again (like the Priest ``math.exp``);
* the hero health table of ``pressure.hero_hp_ratio`` is replayed exactly on
  the device (91 every 0.2 s, +50 % every 1 s, 0.01 s sampling).
Host side: farm.hybrid.class_cl.
"""

from __future__ import annotations

import numpy as np

from farm.hybrid import attack_procs_cl as AP
from farm.hybrid import class_cl as C
from farm.hybrid import incoming_cl as INC

NPAL = 13
POW_MISS = 7
MAX_POW_ROUNDS = 8

KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

#ifndef TALENTS
#define TALENTS 1
#endif
/* spec: 0 headhunter, 1 poison, 2 fury */
#ifndef SPEC
#define SPEC 0
#endif
/* REPORT 1: the report kernel also keeps the final fight state (sources in Ledger order, casts, mana) */
#ifndef REPORT
#define REPORT 0
#endif
#define MAXA 64
#define SP_HEAD (SPEC == 0)
#define SP_POISON (SPEC == 1)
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
#define MAXP 16
#define VK 24
#define NSRC 32
#ifndef LEVEL
#define LEVEL 15.0  /* the build option of farm.hybrid.class_cl.level_opts */
#endif
#define TROPHIES 200.0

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
#define S_VENOM (1UL<<14)
#define S_FANAT (1UL<<15)
#define S_SILM (1UL<<16)
#define S_VOID (1UL<<17)   /* Voidseeker Hood I07Y: Magical Type damage ignores 2 armour */
#define S_ICLV (1UL<<18)   /* Iron Cleaver I055: Physical Type damage ignores 3 armour */
@INC_HEAD@
#define CLS_INT_HERO 0
#define CLS_AGI_HERO 1
#define CLS_AXE(s) chance01(0.10 * (s)->lm)  /* Axe Mastery on self-damage */

#define T_AXE (1u<<0)
#define T_DAMBALA (1u<<1)
#define T_BERSERK (1u<<2)
#define T_EXEC (1u<<3)
#define T_DEADLY (1u<<4)
#define T_BOMB (1u<<5)
#define T_BONE (1u<<6)
#define T_CRAZE (1u<<7)
#define T_LEECH (1u<<8)
#define T_BLADES (1u<<9)
#define T_BHUNT (1u<<10)
#define T_SNAKE (1u<<11)
#define T_WOUND (1u<<12)
#define T_HEMO (1u<<13)
#define T_GIFT (1u<<14)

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
#define N_SACK 1
#define N_SKULL 2
#define N_VA 3
#define N_SURGE 4
#define N_SNAKE 5
#define N_AXE 6
#define N_SPLASH 7
#define N_SULF 8
#define N_ECHO 9
#define N_REFL 10
#define N_SUNS 11
#define N_SOD 12
#define N_EVADE 13
#define N_BLOOD 14
#define N_ICE 15
#define N_LBOW 16  /* Dark Ranger's Longbow arrows */
#define N_SABER 17  /* Saberclaws I06K dummy */
#define N_BV 18  /* Glyph of Blood Violence I0H6 */
#define N_SIGIL 19  /* Sigil of Al'ar I09E */
#define N_RAVEN 20  /* Black Raven I0HR */
#define N_SWARM 21  /* Signet of the Swarm I07W periodic */
#define N_SWARMD 22  /* Signet of the Swarm DISEASE proc */
#define N_SCOURGE 23  /* Crown of the Scourgelord I041 */
#define N_DBLADE 24  /* Sinister Deathblade ram1 */
/* armour penetration kinds (ArmorDamage_Increase): none, Magical Type, Physical Type, attack (+ Physical Type) */
#define PK_NONE 0
#define PK_MAG 1
#define PK_PHYS 2
#define PK_ATK 3
#define NCH 64

typedef struct {
  double str, agi, intel, potency, mastery, damage, crit, rating, haste, aspd;
  double magic_add, phys_add, hemo, armor_pen, auto_pct, attack_potency, cd_temp, flat_cdr;
  double luck, mana_max, mana_regen, cast_lock, hp;
  double cast_refund, cast_refund_flat, cast_refund_mastery, attack_mana, attack_mana_pct, attack_mana_crit, damage_mana_pct;
  double ex_thr[MAXE], ex_pct[MAXE];
  double spell_mult;
@INC_ROW_FIELDS@  int nexec, targets, glass, spell_crit;
  uint tmask, gmask;
  ulong mask;
} Row;

typedef struct {
  __global const ulong* pkb; __global const ulong* pke; __global const double* pv; int np;
} PowT;

typedef struct {
  double src[NSRC]; int ord[NSRC]; int nord; ulong seen;
  const PowT* powt;
  double va_e[MAXT][VK], va_m[MAXT][VK]; int va_n[MAXT];
  double surge_p[MAXT], surge_at[MAXT];
  double ch_t[MAXT][NCH], ch_q[MAXT][NCH]; int ch_n[MAXT];
  double pend[MAXP]; int npend;
  double mana, mana_time, lm;
@INC_ST_FIELDS@
  double bz_end, bz_stacks;              /* Berserk B03J window and stacks */
  int armed, status;
  ulong miss_b, miss_e;
  AP ap;
#if REPORT
  double act_t[MAXA]; int act_id[MAXA]; int nact;
#endif
} St;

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

/* host-Python x ** y, looked up by the exact bits of (x, y) */
double inc_pow(double x, double y);
double pow_lookup(const PowT* P, St* s, double x, double y) {
  if (s->xr->x_any) return inc_pow(x, y);  /* the timed item buffs make too many exponents for the host's table */
  ulong kb = as_ulong(x), ke = as_ulong(y);
  int lo = 0, hi = P->np;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (P->pkb[mid] < kb || (P->pkb[mid] == kb && P->pke[mid] < ke)) lo = mid + 1; else hi = mid;
  }
  if (lo < P->np && P->pkb[lo] == kb && P->pke[lo] == ke) return P->pv[lo];
  if (!s->status) { s->status = 7; s->miss_b = kb; s->miss_e = ke; }
  return 0.5;
}

#define CLS_ON_CODE 1
@INC_C1@

/* Venomous Axes buff per target: expiry points with probabilities (see sunken_sim/berserker.py). */
double va_mass(const St* s, int i, double now) {
  double total = 0.0;
  for (int k = 0; k < s->va_n[i]; k++)
    if (now < s->va_e[i][k]) total += s->va_m[i][k];
  return total;
}

void va_apply(St* s, int i, double now) {
  s->va_e[i][0] = now + 4.0; s->va_m[i][0] = 1.0; s->va_n[i] = 1;
}

/* Venomous Axes on dummy i with probability q (a share of an attack) */
void va_apply_p(St* s, int i, double now, double q) {
  int n = 0;
  if (q > 1.0) q = 1.0;
  for (int k = 0; k < s->va_n[i]; k++)
    if (now < s->va_e[i][k]) { s->va_e[i][n] = s->va_e[i][k]; s->va_m[i][n] = s->va_m[i][k] * (1.0 - q); n++; }
  if (n && s->va_e[i][n - 1] == now + 4.0) { s->va_m[i][n - 1] += q; s->va_n[i] = n; return; }
  if (n >= VK) {  /* full: the lightest entry joins the next one */
    int j = 0;
    for (int k = 1; k < n - 1; k++) if (s->va_m[i][k] < s->va_m[i][j]) j = k;
    s->va_m[i][j + 1] += s->va_m[i][j];
    for (int k = j; k < n - 1; k++) { s->va_e[i][k] = s->va_e[i][k + 1]; s->va_m[i][k] = s->va_m[i][k + 1]; }
    n--;
  }
  s->va_e[i][n] = now + 4.0; s->va_m[i][n] = q; s->va_n[i] = n + 1;
}

double armor_mult(St* s, double armor) {
  if (armor > 0.0) return 1.0 - (armor * 0.04) / (1.0 + 0.04 * armor);
  if (armor < 0.0) return 2.0 - pow(1.0 - 0.04, -armor);  /* shadow.armor_taken */
  return 1.0;
}

/* ArmorDamage_Increase / CalculateArmorPenetration: p1 = item armour penetration, only for DAMAGE_TYPE_NORMAL with
 * an attack type other than Spells (the hero's attacks and Axe Mastery, ATTACK_TYPE_MELEE); p2 = Voidseeker Hood
 * (Magical Type) / Iron Cleaver (Physical Type) on top: amount x m(A-p1) x m(A-p2) / m(A). Spells
 * (ATTACK_TYPE_NORMAL = Spells) and ENHANCED damage: no item penetration. A = the target's armour (Wound -3). */
double pen_taken(St* s, double armor, double p1, double p2) {
  if (p2 <= 0.0) return armor_mult(s, armor - p1);
  double m = (p1 > 0.0) ? armor_mult(s, armor - p1) : armor_mult(s, armor);
  return m / armor_mult(s, armor) * armor_mult(s, armor - p2);
}

double taken_at(const Row* r, St* s, int i, double now, int kind, double armor) {
  double p1 = (kind == PK_ATK) ? r->armor_pen : 0.0;
  double p2 = (kind == PK_MAG) ? ((r->mask & S_VOID) ? 2.0 : 0.0)
            : (kind == PK_PHYS || (INC_OFF && kind == PK_ATK)) ? ((r->mask & S_ICLV) ? 3.0 : 0.0) : 0.0;
  if (TM(r, T_WOUND)) {
    double p = va_mass(s, i, now);
    if (p > 0.0) {
      double base = inc_arm(r, i, pen_taken(s, armor, p1, p2)) * pool_of(r, s, i, now, armor);
      double low = inc_arm(r, i, pen_taken(s, armor - 3.0, p1, p2)) * pool_of(r, s, i, now, armor - 3.0);
      return (1.0 - p) * base + p * low;
    }
  }
  double pool = pool_of(r, s, i, now, armor);
  if (pool == 1.0) return inc_arm(r, i, pen_taken(s, armor, p1, p2));
  return inc_arm(r, i, pen_taken(s, armor, p1, p2)) * pool;
}

/* real armour 15; Apocalypse's faerie fires mix the -2 / -4 armour states in */
double taken_for(const Row* r, St* s, int i, double now, int kind) {
  if (!(r->imask & I_APOC)) return taken_at(r, s, i, now, kind, 15.0);
  double w2, w4;
  inc_apoc_w(r, s, i, now, &w2, &w4);
  return (1.0 - w2 - w4) * taken_at(r, s, i, now, kind, 15.0) + w2 * taken_at(r, s, i, now, kind, 13.0)
         + w4 * taken_at(r, s, i, now, kind, 11.0);
}

/* the plain armour (INC_OFF: also of the ENHANCED Sulfuras echo) */
double armor_at(const Row* r, St* s, int i, double now, double armor) {
  if (TM(r, T_WOUND)) {
    double p = va_mass(s, i, now);
    if (p > 0.0) {
      double base = armor_mult(s, armor) * 1.0;
      double low = armor_mult(s, armor - 3.0) * 1.0;
      return (1.0 - p) * base + p * low;
    }
  }
  return armor_mult(s, armor);
}

double armor_for_a(const Row* r, St* s, int i, double now) {
  if (!(r->imask & I_APOC)) return armor_at(r, s, i, now, 15.0);
  double w2, w4;
  inc_apoc_w(r, s, i, now, &w2, &w4);
  return (1.0 - w2 - w4) * armor_at(r, s, i, now, 15.0) + w2 * armor_at(r, s, i, now, 13.0)
         + w4 * armor_at(r, s, i, now, 11.0);
}
double armor_for(const Row* r, St* s, int i, double now) { return inc_arm(r, i, armor_for_a(r, s, i, now)); }

/* Chill (buff Bfro, 4 s) per dummy from Frost Orb / Ice Nova: only the Ancient Voodoo Doll counts it */
void chill_add(St* s, int i, double now, double p) {
  if (p <= 0.0) return;
  int n = 0;
  for (int k = 0; k < s->ch_n[i]; k++)
    if (s->ch_t[i][k] + 4.0 > now) { s->ch_t[i][n] = s->ch_t[i][k]; s->ch_q[i][n] = s->ch_q[i][k]; n++; }
  s->ch_n[i] = n;
  if (n > 0 && s->ch_t[i][n - 1] == now) { s->ch_q[i][n - 1] *= 1.0 - p; return; }
  if (n >= NCH) { if (!s->status) s->status = 2; return; }
  s->ch_t[i][n] = now; s->ch_q[i][n] = 1.0 - p; s->ch_n[i] = n + 1;
}
double chill_mass(St* s, int i, double now) {
  double q = 1.0;
  for (int k = 0; k < s->ch_n[i]; k++) if (s->ch_t[i][k] + 4.0 > now) q *= s->ch_q[i][k];
  return 1.0 - q;
}

/* untyped damage: Glass Cannon (The Staff of Galactic Fury I0QT raises only Magical / Physical Type damage; INC_OFF: all) */
double gen_mult(const Row* r, double when) {
  double bonus = 1.0;
  if (INC_OFF && (r->mask & S_SULG)) bonus += 0.13 + 0.25 * target_hp(when);
  if (r->glass) bonus *= 1.15;
  return bonus;
}

/* Magical Type: one additive bonus (items + I0QT), Glass Cannon */
double magic_mult(const Row* r, double when) {
  if (INC_OFF) return (1.0 + r->magic_add) * gen_mult(r, when);
  double bonus = 1.0 + r->magic_add;
  if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(when);
  return r->glass ? bonus * 1.15 : bonus;
}

double physical(const Row* r, double when) {
  double bonus = 1.0 + r->phys_add + r->hemo;
  if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(when);
  if (r->glass) bonus *= 1.15;
  return bonus;
}

void finish(const Row* r, St* s, int name, double raw, int index, double when, double count, double pot_coeff, int kind) {
  double execute = exec_factor(r, when);
  double scale = taken_for(r, s, index, when, kind) * (SP_FURY ? 0.85 : 1.0) * count * INC_MALLET(r, kind == PK_NONE);
  double weight = raw * scale, coeff = pot_coeff * scale;
  double dealt = (weight + r->potency * coeff) * execute;
  add_src(s, name, dealt);
  inc_dealt(r, s, when, dealt, count);
  if (kind == PK_PHYS || (INC_OFF && kind == PK_ATK)) inc_apoc(r, s, index, when, 0, count);  /* Physical Type damage */
  if (name != N_SURGE) inc_bv(s, index, when, count);  /* Surge of Toxins is DAMAGE_TYPE_DISEASE */
}

void surge_proc(St* s, int i, double when, double chance) {
  if (when - s->surge_at[i] > 5.0) s->surge_p[i] = 0.0;
  s->surge_p[i] = 1.0 - (1.0 - s->surge_p[i]) * (1.0 - chance01(chance));
  s->surge_at[i] = when;
}

void poison_spec_proc(const PowT* P, St* s, int i, double when, double events) {
  if (SP_POISON && events > 0.0) {
    double chance = 1.0 - pow_lookup(P, s, 1.0 - chance01(0.03 * s->lm), events);
    surge_proc(s, i, when, chance);
  }
}

void surge_consume(const Row* r, St* s, int i, double when) {
  if (when - s->surge_at[i] > 5.0) s->surge_p[i] = 0.0;
  if (s->surge_p[i] <= 0.0) return;
  double raw = 15.0 * LEVEL + 2.5 * r->agi;
  double g = gen_mult(r, when);
  finish(r, s, N_SURGE, raw * g, i, when, s->surge_p[i], g, PK_NONE);
  s->surge_p[i] = 0.0;
}

double dcs(const Row* r) {
  double value = 30.0 + 0.75 * r->agi + r->damage;
  value += TROPHIES;
  if (TM(r, T_CRAZE)) value += (INC_OFF || (LEVEL > 5.5 && LEVEL < 10.5)) ? 30.0 : (LEVEL < 5.5) ? 15.0 : 45.0;  /* A0KA rank 2 / 3 / 4 at levels 1-5 / 6-10 / 11+ */
  return value;
}

double attack_crit(const Row* r, St* s, double when) {
  double chance = r->crit;
  if (TM(r, T_BONE)) chance += 10.0 + 0.5 * (100.0 * (1.0 - hero_ratio(s, when)));
  return chance;
}

double attack_hit(const Row* r, St* s, int name, double raw, double when, double potency_scale, int index, double count) {
  double amount = raw;
  double increase = 1.0;
  if (SP_HEAD) increase += 0.12;
  if (TM(r, T_EXEC) && target_hp(when) <= 0.40) increase += 0.35;
  increase += atk_inc(r, s, when);
  amount *= increase;
  double chance = attack_crit(r, s, when);
  double mult = 2.0 + r->rating;
  if (SP_HEAD) mult += 0.10 + 0.008 * MAST(r, s);
  double cf = crit_factor(chance, mult);
  double expected = amount * cf;
  double pot_coeff = potency_scale * increase * cf;
  { int oc = s->code_at; if (name == N_AXE) s->code_at = 1;
  inc_on_attack(r, s, index, when, count, chance, mult, r->agi, dcs(r));
  s->code_at = oc; }
  if (TM(r, T_BHUNT)) {
    double c1 = (100.0 <= chance) ? 100.0 : chance;
    double share = ((0.0 >= c1) ? 0.0 : c1) / 100.0;
    expected += share * (15.0 + 0.05 * r->hp) * mult;
  }
  /* an attack has no damage type: no Physical Type bonus (INC_OFF: the removed model gave it) */
  double ph = INC_OFF ? physical(r, when) : gen_mult(r, when);
  double had = (s->seen & (1UL << name)) ? s->src[name] : 0.0;
  finish(r, s, name, expected * ph, index, when, count, pot_coeff * ph, PK_ATK);
  if (name == N_AXE) inc_code(r, s, index, when, count, chance, mult, s->src[name] - had, 0);
  /* Dark Ranger's Longbow: the ranged auto attack (O005; Fury O01R is melee) and the throwing axes (code attacks) */
  if ((r->imask & I_LBOW) && (name == N_AXE || (name == N_AUTO && !SP_FURY))) {
    double c1 = (100.0 <= chance) ? 100.0 : chance;
    inc_longbow(r, s, when, index, count, count * (((0.0 >= c1) ? 0.0 : c1) / 100.0), dcs(r), r->targets);
  }
  return 0.0;
}

void va_tick(const Row* r, const PowT* P, St* s, int index, double now, double w, int refresh) {
  double calls = 1.0;
  if (TM(r, T_DEADLY)) calls += chance01(0.30 * s->lm);
  if (TM(r, T_WOUND)) calls += chance01(0.30 * s->lm);
  if (TM(r, T_LEECH)) calls += chance01(0.30 * s->lm);
  double scale = TM(r, T_DAMBALA) ? 0.25 : 0.15;
  double raw = 10.0 * 1.0 + scale * dcs(r);
  double coeff = crit_factor(r->crit * s->lm, 1.5 + r->rating);
  raw *= coeff;
  if (TM(r, T_DEADLY)) {
    double deadly = 1.0 + 0.005 * 100.0 * (1.0 - target_hp(now));
    raw *= deadly;
    coeff *= deadly;
  }
  double ticks = 1.0;
  if (SP_POISON) ticks += chance01((5.0 + 0.5 * MAST(r, s)) / 100.0);
  double typed = TM(r, T_HEMO) ? physical(r, now) : gen_mult(r, now);
  finish(r, s, N_VA, raw * typed, index, now, calls * ticks * w, coeff * typed, TM(r, T_HEMO) ? PK_PHYS : PK_NONE);
  if (X5(r, X5_I0U3)) inc_stunned(r, s, index, now, calls * ticks * w * chance01(0.05 * s->lm), 1.0);  /* Darkspear Vestment */
  if (!SP_POISON) surge_proc(s, index, now, (1.0 - pow_lookup(P, s, 1.0 - chance01(0.02 * s->lm), calls)) * w);
  else if (INC_OFF) poison_spec_proc(P, s, index, now, calls * ticks * w);
  /* w = the chance that the axes are on: calls x ticks events with it (a fixed exponent for the host's pow table) */
  else surge_proc(s, index, now, w * (1.0 - pow_lookup(P, s, 1.0 - chance01(0.03 * s->lm), calls * ticks)));
  if (refresh && TM(r, T_DAMBALA)) {
    double d = chance01(0.20 * s->lm);
    double keep = 1.0 - d;
    if (TM(r, T_DEADLY)) keep *= 1.0 - chance01(0.30 * s->lm) * d;
    if (TM(r, T_WOUND)) keep *= 1.0 - chance01(0.30 * s->lm) * d;
    if (TM(r, T_LEECH)) keep *= 1.0 - chance01(0.30 * s->lm) * d;
    double q = 1.0 - keep;
    double alive = now - 1e-9;
    int n = 0;
    for (int k = 0; k < s->va_n[index]; k++) {
      if (alive < s->va_e[index][k]) {
        s->va_e[index][n] = s->va_e[index][k];
        s->va_m[index][n] = s->va_m[index][k] * (1.0 - q);
        n++;
      }
    }
    if (n >= VK) {
      if (INC_OFF) { if (!s->status) s->status = 8; return; }
      s->va_m[index][n - 1] += q * w; s->va_n[index] = n; return;  /* full: joins the newest entry */
    }
    s->va_e[index][n] = now + 4.0;
    s->va_m[index][n] = q * w;
    s->va_n[index] = n + 1;
  }
}

void recover(const Row* r, St* s, double now) {
  if (now > s->mana_time && s->mana < r->mana_max) {
    double v = s->mana + r->mana_regen * (now - s->mana_time);
    s->mana = (v < r->mana_max) ? v : r->mana_max;
  }
  s->mana_time = now;
}

int pay(const Row* r, St* s, double cost, double now) {
  recover(r, s, now);
  if (s->mana < cost) return 0;
  s->mana -= cost;
  double back = cost * r->cast_refund + r->cast_refund_flat + r->cast_refund_mastery * MAST(r, s);
  double v = s->mana + back;
  s->mana = (v < r->mana_max) ? v : r->mana_max;
  return 1;
}

void damage_mana(const Row* r, St* s, double count) {
  if (r->damage_mana_pct != 0.0) {
    double v = s->mana + r->damage_mana_pct * r->mana_max * count;
    s->mana = (v < r->mana_max) ? v : r->mana_max;
  }
}

double cooldown_of(double base, const Row* r) {
  double v = (base * r->cd_temp - (r->flat_cdr + inc_flat(r, base))) / (1.0 + r->haste);
  return (v > 0.5) ? v : 0.5;
}

/* Berserk (I0A2): the first damage taken without buff B03J casts it (6 s, stacks 0); every later damage
 * instance while it lasts adds a stack: +12% attack speed, +3% (Fury 2%) per stack. */
double berserk_speed(const Row* r, St* s, double now) {
  if (!TM(r, T_BERSERK) || now >= s->bz_end) return 0.0;
  double per = SP_FURY ? 0.02 : 0.03;
  return 0.12 + per * s->bz_stacks;
}

void axe_hit(const Row* r, St* s, double now, double count) {
  attack_hit(r, s, N_AXE, 20.0 + 1.25 * dcs(r) + ((!INC_OFF && (r->imask & I_SERA)) ? 0.01 * r->hp : 0.0), now, r->attack_potency, 0, count);
}

/* Class effects of one damage instance taken (PreDamage_Enemies): Axe Mastery, Berserk. */
void cls_taken(const Row* r, St* s, double now, double m, double axe) {
  if (TM(r, T_AXE) && axe > 0.0) axe_hit(r, s, now, INC_OFF ? m * axe : inc_lock(s, 2, now, m * axe));  /* AxeMastery_Timer: 0.2 s */
  if (TM(r, T_BERSERK)) {
    if (now < s->bz_end) s->bz_stacks += m;
    else { s->bz_end = now + 6.0; s->bz_stacks = 0.0; }
  }
}

/* Damage of an incoming-hit effect on dummy i: magical = 1 Magical Type (Sunstrider), 2 Physical Type (Blood
 * Violence with Amplifying Bracers I0P1), else untyped. */
void item_dmg(const Row* r, St* s, int name, double raw, int i, double when, int magical, double count) {
  const int na = s->noarm;  /* DAMAGE_TYPE_MAGIC: no armour */
  s->noarm = 0;
  /* PreDamage_Increase: + Potency per instance */
  double v = (raw + r->potency * count) * ((magical == 2) ? physical(r, when) : (magical == 1 && !INC_OFF) ? magic_mult(r, when) : gen_mult(r, when))
             * (na ? 1.0 : taken_for(r, s, i, when, (magical == 1) ? PK_MAG : (magical == 2) ? PK_PHYS : PK_NONE))
             * exec_factor(r, when) * (SP_FURY ? 0.85 : 1.0) * INC_MALLET(r, magical == 0 && INC_HERO_PLAIN(name));
  if (INC_PROC_DMG(name)) inc_bv(s, i, when, count);  /* the hero's item damage */
  if (magical) {
    if (magical == 1 && INC_OFF) v *= 1.0 + r->magic_add;
    if (r->spell_crit) {
      double rating = r->spell_mult + r->rating;
      if (SP_HEAD) rating += 0.10 + 0.008 * MAST(r, s);
      v *= crit_factor(attack_crit(r, s, when), rating);
    }
  }
  add_src(s, name, v);
}

/* Coldspine Rod I08P: Chill 4 s with probability p on dummy t (gg_trg_Chill, CC_Hero = the hero): Ice Cleaver and
 * the class's chill effects */
void cls_chill(const Row* r, St* s, int t, double when, double p) {
  inc_ice(r, s, t, when, p, 0);
  chill_add(s, t, when, p);
}

/* Ancient Voodoo Doll: buffs on dummy i that the kernel tracks (Venomous Axes, Wounded, Surge of Toxins) */
double cls_buffs(const Row* r, St* s, int i, double now) {
  double va = va_mass(s, i, now);
  double buffs = va + (TM(r, T_WOUND) ? va : 0.0);
  if ((r->imask & (I_FORB | I_ICLE)) || INC2(r, I2_COLD)) buffs += chill_mass(s, i, now);
  if (now - s->surge_at[i] <= 5.0) buffs += s->surge_p[i];
  return buffs;
}

/* hooks of the code attacks' item effects (inc_code_flush) */
double cls_dcs(const Row* r, const St* s, double when) { (void)s; (void)when; return dcs(r); }
double cls_enh(const Row* r, St* s, int t, double when) { return INC_ENH(armor_for(r, s, t, when)) * (SP_FURY ? 0.85 : 1.0); }

double cls_primary(const Row* r) { return r->agi; }

/* Berserker has no class healing-received modifiers */
double cls_heal_mod(const Row* r, St* s) { (void)r; (void)s; return 0.0; }

/* incoming-layer hooks this class does not use */
double cls_hit(const Row* r, St* s, double now) { (void)r; (void)s; (void)now; return 1.0; }
double cls_heal_flat(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
void cls_own_heal(const Row* r, St* s, double total) { (void)r; (void)s; (void)total; }
void cls_lifesteal(const Row* r, St* s, double amount) { (void)r; (void)s; (void)amount; }
void cls_attacked(const Row* r, St* s, int j, double now, double m) { (void)r; (void)s; (void)j; (void)now; (void)m; }
void cls_evade(const Row* r, St* s, int j, double now, double evaded) { (void)r; (void)s; (void)j; (void)now; (void)evaded; }


@INC_C2@

void cls_on_code(const Row* r, St* s, int t, double when, double own, double echo, double stab, double crit, double dealt) {
  (void)own; (void)crit; (void)dealt;
  /* Axe Mastery's axes, the echo, the stab: Toxic burst (Surge of Toxins), Venomous Axes, Way of the Snake, the glyph's
   * surge (not from DISEASE), Blood Fury's self-damage: as the auto attack */
  double n = own + echo + stab, one = (n < 1.0) ? n : 1.0;
  double had = va_mass(s, t, when);
  if (when - s->surge_at[t] > 5.0) s->surge_p[t] = 0.0;
  if (s->surge_p[t] > 0.0) {
    double q = s->surge_p[t] * one, g = gen_mult(r, when);
    finish(r, s, N_SURGE, (15.0 * LEVEL + 2.5 * r->agi) * g, t, when, q, g, PK_NONE);
    s->surge_p[t] -= q;
  }
  if (SP_POISON) surge_proc(s, t, when, chance01(0.03 * s->lm) * (own + echo));
  damage_mana(r, s, n);
  va_apply_p(s, t, when, one);
  if ((TM(r, T_BLADES) || (r->mask & S_VENOM)) && had > 0.0) va_tick(r, s->powt, s, t, when, had * n, 0);
  if (TM(r, T_SNAKE)) {
    double c = n * chance01(0.20 * s->lm), g = gen_mult(r, when);
    for (int i = 0; i < r->targets; i++) {
      finish(r, s, N_SNAKE, 2.0 * (10.0 * 1.0 + 0.5 * r->agi) * g, i, when, c, g, PK_NONE);
      if (s->surge_p[i] > 0.0 && when - s->surge_at[i] <= 5.0) {
        double q = s->surge_p[i] * chance01(c);
        finish(r, s, N_SURGE, (15.0 * LEVEL + 2.5 * r->agi) * g, i, when, q, g, PK_NONE);
        s->surge_p[i] -= q;
      }
    }
    damage_mana(r, s, (double)r->targets * c);
  }
  double axe = chance01(0.10 * s->lm), craze = TM(r, T_CRAZE) ? chance01(0.30 * s->lm) : 0.0, fury = 3.0 + 6.0 * LEVEL;
  if (s->hp_on) hp_add(s, -(fury + craze * 0.5 * fury) * n);
  taken_event(r, s, when, n, axe);
  taken_event(r, s, when, craze * n, axe);
  dinc_update(r, s);
}

#if REPORT
double fight(const Row* r, const PowT* P, int* status, ulong* miss_b, ulong* miss_e, St* keep) {
#else
double fight(const Row* r, const PowT* P, int* status, ulong* miss_b, ulong* miss_e) {
#endif
  St s;
#if REPORT
  s.nact = 0;
#endif
  s.powt = P;
  s.nord = 0; s.seen = 0u;
  for (int id = 0; id < 8; id++) { s.seen |= 1UL << id; s.ord[s.nord++] = id; s.src[id] = 0.0; }
  s.status = 0; s.miss_b = 0; s.miss_e = 0;
  s.lm = 1.0 + r->luck;
  const int targets = r->targets;
  for (int i = 0; i < MAXT; i++) { s.va_n[i] = 0; s.surge_p[i] = 0.0; s.surge_at[i] = -1.0; s.ch_n[i] = 0; }
  s.npend = 0;
  s.mana = r->mana_max; s.mana_time = 0.0; s.armed = 0;
  ap_init(&s.ap, GM(r, G_FREN) ? frenzy_chance(r->luck) : 0.0, (r->mask & S_SILM) ? SILENT_AS : 0.0,
          (r->mask & S_SILM) ? SILENT_DUR : 0.0);
  /* class reasons for the hit stream: Fanatic / Boneslicer need the health, Axe Mastery / Berserk the hits */
  inc_init(r, &s, targets, (r->mask & S_FANAT) || TM(r, T_BONE), TM(r, T_AXE) || TM(r, T_BERSERK));
  s.bv_g = GM(r, G_BV) ? 1 : 0;
  s.bv_on = INC_BV_ON(r, s.bv_g);
  s.bz_end = -1.0; s.bz_stacks = 0.0;
  const int sulf = (r->mask & S_SULF) != 0;
  const int blades = TM(r, T_BLADES) || (r->mask & S_VENOM);
  const double fury_mult = SP_FURY ? 0.85 : 1.0;
  const double agi = r->agi;
  const double cast_time = CAST_POINT + CAST_BACKSWING;
  double next_attack = 0.0, next_sack = 0.0, next_skull = 0.0, next_tick = 1.0, busy = 0.0;
  int guard = 0;
  inc_start(r, &s);
  while (1) {
    guard += 1;
    if (guard > 400000) break;
    if (s.status) break;
    inc_bv_flush(r, &s, agi, 0);
    next_sack = inc_hourglass(r, &s, s.last_w, next_sack, cooldown_of(10.0, r));  /* Q: Toxic Sack A0A6 */
    double land = s.npend ? s.pend[0] : FIGHT;
    double moment = next_attack;
    if (next_sack < moment) moment = next_sack;
    if (next_skull < moment) moment = next_skull;
    if (next_tick < moment) moment = next_tick;
    int hit_j, hit_k;
    double next_inc = inc_next(&s, targets, &hit_j, &hit_k);
    if (next_inc < moment) moment = next_inc;
    if (land < moment) moment = land;
    if (moment >= FIGHT) break;
    regen_adv(r, &s, moment);
    if (moment == land) {
      for (int k = 1; k < s.npend; k++) s.pend[k - 1] = s.pend[k];
      s.npend--;
      double raw = 80.0 * 1.0 - 20.0 + 2.2 * agi;
      for (int i = 0; i < targets; i++) {
        double coeff = 1.0;
        if (TM(r, T_BOMB)) { double p = va_mass(&s, i, moment); coeff = 1.6 * p + 1.3 * (1.0 - p); }
        double ph = physical(r, moment);
        finish(r, &s, N_SACK, raw * coeff * ph, i, moment, 1.0, coeff * ph, PK_PHYS);
        poison_spec_proc(P, &s, i, moment, 1.0);
        va_apply(&s, i, moment);
      }
      damage_mana(r, &s, (double)targets);
      continue;
    }
    if (moment == next_tick) {
      for (int i = 0; i < targets; i++) {
        double w = va_mass(&s, i, moment - 1e-9);
        if (w > 0.0) va_tick(r, P, &s, i, moment, w, 1);
      }
      next_tick += 1.0;
      continue;
    }
    if (moment == next_inc) {
      inc_event(r, &s, moment, hit_j, hit_k, targets);
      continue;
    }
    if (moment < busy) {
      if (moment == next_attack) next_attack = busy;
      else if (moment == next_sack) next_sack = busy;
      else if (moment == next_skull) next_skull = busy;
      continue;
    }
    if (moment == next_sack) {
      if (!pay(r, &s, 30.0, moment)) { next_sack = moment + 0.25; continue; }
#if REPORT
      if (s.nact < MAXA) { s.act_t[s.nact] = moment; s.act_id[s.nact] = 0; s.nact++; }
#endif
      inc_cast(r, &s, moment, 0);
      cast_heal(r, &s, moment, 30.0);
      if (s.npend >= MAXP) { s.status = 2; break; }
      double t = moment + CAST_POINT + 0.75;
      int k = s.npend++;
      while (k > 0 && s.pend[k - 1] > t) { s.pend[k] = s.pend[k - 1]; k--; }
      s.pend[k] = t;
      if (sulf) s.armed = 1;
      busy = moment + cast_time + r->cast_lock;
      next_sack = moment + cooldown_of(10.0, r);
      next_attack = (next_attack >= busy) ? next_attack : busy;
      continue;
    }
    if (moment == next_skull) {
      if (!pay(r, &s, 25.0, moment)) { next_skull = moment + 0.25; continue; }
#if REPORT
      if (s.nact < MAXA) { s.act_t[s.nact] = moment; s.act_id[s.nact] = 1; s.nact++; }
#endif
      inc_cast(r, &s, moment, 1);
      cast_heal(r, &s, moment, 25.0);
      double hit = moment + CAST_POINT;
      double raw = 150.0 * 1.0 + 2.0 * dcs(r) + 0.05 * 5300.0;
      double coeff = (TM(r, T_EXEC) && target_hp(hit) <= 0.40) ? 1.35 : 1.0;
      double ph = physical(r, hit);
      finish(r, &s, N_SKULL, raw * coeff * ph, 0, hit, 1.0, coeff * ph, PK_PHYS);
      poison_spec_proc(P, &s, 0, hit, 1.0);
      damage_mana(r, &s, 1.0);
      if (sulf) s.armed = 1;
      busy = moment + cast_time + r->cast_lock;
      next_skull = moment + cooldown_of(20.0, r);
      next_attack = (next_attack >= busy) ? next_attack : busy;
      continue;
    }
    if (moment == next_attack) {
      recover(r, &s, moment);
      double power = dcs(r);
      if (r->imask & I_SERA) power += 0.01 * r->hp;
      double had_va = va_mass(&s, 0, moment);
      surge_consume(r, &s, 0, moment);
      double auto_before = (s.seen & (1UL << N_AUTO)) ? s.src[N_AUTO] : 0.0;
      attack_hit(r, &s, N_AUTO, power, moment, r->attack_potency, 0, INC_AUTO(r));
      if (s.hp_on) attack_heal(r, &s, moment, s.src[N_AUTO] - auto_before);
      /* Frost Orb chills the attacked dummy; Ice Cleaver's Ice Nova (18% x Luck) chills every dummy: 4 s,
       * Ice Cleaver 3% max mana on every chill; the chill lands after this hit */
      if (r->imask & I_FORB) { inc_ice(r, &s, 0, moment, 1.0, 0); chill_add(&s, 0, moment, 1.0); }
      if (r->imask & I_ICLE) {
        double c = chance01(0.18 * s.lm);
        for (int t = 0; t < targets; t++) { inc_ice(r, &s, t, moment, c, 0); chill_add(&s, t, moment, c); }
      }
      poison_spec_proc(P, &s, 0, moment, 1.0);
      double gain = r->attack_mana + r->attack_mana_pct * r->mana_max;
      if (r->attack_mana_crit != 0.0) {
        double cc = (r->crit < 100.0) ? r->crit : 100.0;
        gain *= 1.0 + cc / 100.0;
      }
      double mv = s.mana + gain;
      s.mana = (mv < r->mana_max) ? mv : r->mana_max;
      damage_mana(r, &s, 1.0);
      va_apply(&s, 0, moment);
      if (blades && had_va > 0.0) va_tick(r, P, &s, 0, moment, had_va, 0);
      if (TM(r, T_SNAKE)) {
        double chance = chance01(0.20 * s.lm);
        double raw = 2.0 * (10.0 * 1.0 + 0.5 * agi);
        for (int i = 0; i < targets; i++) {
          double g = gen_mult(r, moment);
          finish(r, &s, N_SNAKE, raw * g, i, moment, chance, g, PK_NONE);
          if (s.surge_p[i] > 0.0 && moment - s.surge_at[i] <= 5.0) {
            double consumed = s.surge_p[i] * chance;
            double g2 = gen_mult(r, moment);
            double surge_value = (15.0 * LEVEL + 2.5 * agi) * g2;
            finish(r, &s, N_SURGE, surge_value, i, moment, consumed, gen_mult(r, moment), PK_NONE);
            s.surge_p[i] -= consumed;
          }
        }
        damage_mana(r, &s, (double)targets * chance);
      }
      /* self-damage of the attack (PreDamage_Heroes): Blood Fury 3 + 6 x level, Blood Craze 30% x Luck
       * for half of it again, Blade of the Fallen Seraph 1% of max HP; each is a damage instance taken */
      {
        double axe = chance01(0.10 * s.lm);
        double craze = TM(r, T_CRAZE) ? chance01(0.30 * s.lm) : 0.0;
        double fury = 3.0 + 6.0 * LEVEL;
        if (s.hp_on) hp_add(&s, -(fury + craze * 0.5 * fury));
        taken_event(r, &s, moment, 1.0, axe);
        taken_event(r, &s, moment, craze, axe);
        if (r->imask & I_SERA) {
          if (s.hp_on) hp_add(&s, -0.01 * r->hp);
          taken_event(r, &s, moment, 1.0, axe);
        }
        dinc_update(r, &s);
      }
      if (r->mask & S_ORB) {
        double ex = exec_factor(r, moment);
        /* Fire Orb splash (DAMAGE_TYPE_NORMAL): PreDamage_Increase adds Potency (2026-11-27) */
        double splash = 0.0;
        for (int t = 0; t < targets; t++) splash += (20.0 + 0.35 * agi + r->potency) * INC_MALLET(r, 1) * taken_for(r, &s, t, moment, PK_NONE);
        for (int t = 0; t < targets; t++) inc_bv(&s, t, moment, 1.0);
        splash *= exec_factor(r, moment) * ((!INC_OFF && r->glass) ? 1.15 : 1.0);
        add_src(&s, N_SPLASH, splash * fury_mult);
        (void)ex;
        damage_mana(r, &s, (double)targets);
      }
      if (sulf) {
        double execute = exec_factor(r, moment);
        if (s.armed) {
          s.armed = 0;
          /* Sulfuras splash (Magical Type DAMAGE_TYPE_NORMAL): PreDamage_Increase adds Potency and the DamageIncrease pool per dummy (2026-11-30; was primary x dummies) */
          double splash = 0.0;
          for (int t = 0; t < targets; t++) splash += (agi + r->potency) * INC_MALLET(r, 0) * taken_for(r, &s, t, moment, PK_MAG);
          for (int t = 0; t < targets; t++) inc_apoc(r, &s, t, moment, 1, 1.0);  /* the hero's Magical Type splash */
          for (int t = 0; t < targets; t++) inc_bv(&s, t, moment, 1.0);
          splash *= (INC_OFF ? (1.0 + r->magic_add) * gen_mult(r, moment) : magic_mult(r, moment)) * execute;
          if (r->spell_crit) {
            double rating = r->spell_mult + r->rating;
            if (SP_HEAD) rating += 0.10 + 0.008 * MAST(r, &s);
            splash *= crit_factor(attack_crit(r, &s, moment), rating);
          }
          add_src(&s, N_SULF, splash * fury_mult);
          damage_mana(r, &s, (double)targets);
        }
        double echo = (INC_OFF ? power : dcs(r)) * INC_ENH(armor_for(r, &s, 0, moment)) * execute * (0.10 * (1.0 + r->luck));  /* ENHANCED: no pool */
        add_src(&s, N_ECHO, echo * fury_mult);
        inc_bv(&s, 0, moment, 0.10 * (1.0 + r->luck));
        inc_echo(r, &s, moment, attack_crit(r, &s, moment), 2.0 + r->rating + (SP_HEAD ? 0.10 + 0.008 * MAST(r, &s) : 0.0), echo * fury_mult);
      }
      ap_attack(&s.ap, moment, attack_crit(r, &s, moment));
      double swing = 1.6 * ((r->mask & S_GALA) ? 1.20 : 1.0);
      if (r->imask & I_BHOWL) swing *= 1.0 - (1.0 - hero_ratio(&s, moment)) * 0.30;
      double speed = r->aspd + berserk_speed(r, &s, moment) + ap_bonus(&s.ap, moment);
      if (r->imask & I_BMASK) speed += 0.28 * bm_active(&s, moment);
      if (r->mask & S_FANAT) speed += 0.01 * 100.0 * (1.0 - hero_ratio(&s, moment));
      speed = (-0.8 >= speed) ? -0.8 : speed;
      speed = (4.0 <= speed) ? 4.0 : speed;
      next_attack = moment + swing / (1.0 + speed);
      continue;
    }
    break;
  }
  if (s.status) { *status = s.status; *miss_b = s.miss_b; *miss_e = s.miss_e; return 0.0; }
  inc_bv_flush(r, &s, agi, 1);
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

/* berserker.stats_of(build) */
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
      if (u[10] > 0.0) { r->ex_thr[nexec] = u[9]; r->ex_pct[nexec] = u[10]; nexec++; }
      auto_pct += u[8];
      if (u[2] != 0.0) attack_potency = 2.0;
      if (u[11] != 0.0) spell_crit = 1;
      if (u[12] != 0.0) spell_mult = 1.65;
      mana_flat += f[10];
      for (int j = 0; j < 4; j++) luck += a[5 + j];
      for (int j = 0; j < 4; j++) health_flat += a[9 + j];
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
  if (GM(r, G_FORTUNE)) luck += 0.15;
  double hp_before = (T->base[3] + 15.0 * strength) + health_flat;
  double fury_agi = (double)(long)(hp_before / 25.0);
  if (!TM(r, T_GIFT)) fury_agi = (100.0 <= fury_agi) ? 100.0 : fury_agi;
  agility += fury_agi;
  if (TM(r, T_GIFT)) strength += 10.0 + LEVEL;
  double hp = (T->base[3] + 15.0 * strength) + health_flat;
  double hemo = TM(r, T_HEMO) ? (0.08 + 0.0025 * agility) : 0.0;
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
  r->str = strength; r->agi = agility; r->intel = intel; r->potency = potency; r->mastery = mastery; r->damage = damage;
  r->crit = crit; r->rating = rating; r->haste = haste; r->aspd = aspd;
  r->magic_add = magic_add; r->phys_add = phys_add; r->hemo = hemo; r->armor_pen = armor_pen;
  r->auto_pct = auto_pct; r->attack_potency = attack_potency;
  r->spell_crit = spell_crit; r->spell_mult = spell_mult;
  r->cd_temp = cd_temp; r->flat_cdr = flat_cdr; r->luck = luck; r->mana_max = mana_max; r->mana_regen = stat * 0.80;
  r->cast_lock = cast_lock; r->hp = hp;
  /* incoming layer: regeneration stat (Primalist Ring: 0.5% Physical Type per point, Agility hero) */
  double regen_stat = inc_sheet_finish(r, hp);
  r->armor_hero = 0.1 * agility;
  if (r->imask & I_PRIM) r->phys_add += 0.005 * regen_stat;
  r->cast_refund = 1.0 - keep; r->cast_refund_flat = rflat; r->cast_refund_mastery = rmast;
  r->attack_mana = aflat; r->attack_mana_pct = apct; r->attack_mana_crit = acrit ? 1.0 : 0.0; r->damage_mana_pct = dpct;
  r->nexec = nexec; r->targets = targets;
  r->glass = (GM(r, G_GLASS) || (mask & S_GLAS)) ? 1 : 0;
}

#if !REPORT
double row_value(Tab* T, const PowT* P, long index, uint tmask, uint gmask, const int* pts, int targets,
                 int* status, int* group, ulong* mb, ulong* me) {
  int chosen[6];
  if (unrank(T, index, chosen)) { *status = 1; *group = 0; return 0.0; }
  Row r;
  sheet(T, &r, chosen, tmask, gmask, pts, targets, group);
  return fight(&r, P, status, mb, me);
}
#endif

#define TAB_ARGS \
    __global const long* dp0, __global const long* dp1, const long count_without, const long total, \
    const int npieces, __global const int* pkind, __global const int* pamp, \
    __global const double* fold, __global const double* uniq, __global const ulong* pmask, __global const int* psrc, \
    __global const double* pal, __global const double* base, __global const ulong* pimask, __global const double* pinc, \
    __global const ulong* pkb, __global const ulong* pke, __global const double* pv, const int npow

#define TAB_INIT \
  Tab T; T.dp0 = dp0; T.dp1 = dp1; T.count_without = count_without; T.total = total; \
  T.npieces = npieces; T.pkind = pkind; T.pamp = pamp; T.fold = fold; T.uniq = uniq; T.pmask = pmask; T.psrc = psrc; \
  T.pal = pal; T.base = base; T.pimask = pimask; T.pinc = pinc; \
  PowT P; P.pkb = pkb; P.pke = pke; P.pv = pv; P.np = npow;

#if !REPORT
__kernel void cls_bare(const long start, const int n, const int targets, TAB_ARGS,
    __global double* out_dps, __global uchar* out_group, __global uchar* out_status, __global ulong* out_mb, __global ulong* out_me)
{
  int gid = get_global_id(0);
  if (gid >= n) return;
  TAB_INIT
  int pts[NP];
  for (int j = 0; j < NP; j++) pts[j] = 0;
  int status = 0, group = 0;
  ulong mb = 0, me = 0;
  double d = row_value(&T, &P, start + gid, 0u, 0u, pts, targets, &status, &group, &mb, &me);
  out_dps[gid] = d; out_group[gid] = (uchar)group; out_status[gid] = (uchar)status; out_mb[gid] = mb; out_me[gid] = me;
}

__kernel void cls_rows(const int n, const int targets, __global const long* chunks, __global const uint* tmasks,
    __global const uint* gmasks, __global const int* points, __global const int* tlpoints, TAB_ARGS,
    __global double* out_dps, __global uchar* out_group, __global uchar* out_status, __global ulong* out_mb, __global ulong* out_me)
{
  int gid = get_global_id(0);
  if (gid >= n) return;
  TAB_INIT
  int pts[NP];
  for (int j = 0; j < NP; j++) pts[j] = points[(long)gid * NP + j];
  int status = 0, group = 0;
  ulong mb = 0, me = 0;
  double d = row_value(&T, &P, chunks[gid], tmasks[gid], gmasks[gid], pts, targets, &status, &group, &mb, &me);
  out_dps[gid] = d; out_group[gid] = (uchar)group; out_status[gid] = (uchar)status; out_mb[gid] = mb; out_me[gid] = me;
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
    __global double* out_dps, __global uchar* out_group, __global uchar* out_status, __global ulong* out_mb, __global ulong* out_me)
{
  int gid = get_global_id(0);
  if (gid >= n) return;
  TAB_INIT
  int pts[NP];
  for (int j = 0; j < NP; j++) pts[j] = points[(long)gid * NP + j];
  int status = 0, group = 0, chosen[6];
  ulong mb = 0, me = 0;
  double d = 0.0;
  if (!picks_ok(&T, picks, gid, chosen)) status = 1;
  else {
    Row r;
    sheet(&T, &r, chosen, tmasks[gid], gmasks[gid], pts, targets, &group);
    d = fight(&r, &P, &status, &mb, &me);
  }
  out_dps[gid] = d; out_group[gid] = (uchar)group; out_status[gid] = (uchar)status; out_mb[gid] = mb; out_me[gid] = me;
}
#else
#define NSTAT 20
__kernel void cls_report(const int n, const int targets, __global const int* picks, __global const uint* tmasks,
    __global const uint* gmasks, __global const int* points, TAB_ARGS,
    __global double* out_dps, __global uchar* out_group, __global uchar* out_status, __global ulong* out_mb, __global ulong* out_me,
    __global double* out_src, __global int* out_ord, __global int* out_nord, __global double* out_mana,
    __global double* out_act_t, __global int* out_act_id, __global int* out_nact, __global double* out_stats)
{
  int gid = get_global_id(0);
  if (gid >= n) return;
  TAB_INIT
  int pts[NP];
  for (int j = 0; j < NP; j++) pts[j] = points[(long)gid * NP + j];
  int status = 0, group = 0, chosen[6];
  ulong mb = 0, me = 0;
  double d = 0.0;
  St keep;
  keep.nord = 0; keep.nact = 0; keep.mana = 0.0;
  Row r;
  if (!picks_ok(&T, picks, gid, chosen)) status = 1;
  else {
    sheet(&T, &r, chosen, tmasks[gid], gmasks[gid], pts, targets, &group);
    d = fight(&r, &P, &status, &mb, &me, &keep);
  }
  out_dps[gid] = d; out_group[gid] = (uchar)group; out_status[gid] = (uchar)status; out_mb[gid] = mb; out_me[gid] = me;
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
    o[0] = r.agi; o[1] = r.str; o[2] = r.intel; o[3] = r.damage; o[4] = r.potency; o[5] = r.mastery; o[6] = r.crit;
    o[7] = r.rating; o[8] = r.haste; o[9] = r.aspd; o[10] = r.luck; o[11] = r.magic_add; o[12] = r.phys_add;
    o[13] = r.hp; o[14] = r.mana_max; o[15] = r.mana_regen; o[16] = (r.mask & S_GALA) ? 1.0 : 0.0;
    o[17] = r.cd_temp; o[18] = r.flat_cdr; o[19] = r.armor_pen;
  }
}
#endif
"""
KERNEL = (KERNEL.replace("@INC_HEAD@", INC.INC_HEAD + "#define NINC %d\n" % INC.NINC + INC.spell_code("berserker"))
          .replace("@INC_ROW_FIELDS@", INC.INC_ROW_FIELDS).replace("@INC_ST_FIELDS@", INC.INC_ST_FIELDS)
          .replace("@INC_C1@", INC.INC_C1).replace("@INC_C2@", INC.INC_C2))
KERNEL = KERNEL.replace("#pragma OPENCL FP_CONTRACT OFF\n", "#pragma OPENCL FP_CONTRACT OFF\n" + AP.C, 1)

SPECIAL_BITS = {
    "I0BR": 0, "I07O": 1, "I0JO": 2, "I0QT": 3, "tlum": 4, "I0JA": 5, "I096": 6, "I03C": 7, "I00L": 8,
    "I00Y": 9, "I07P": 10, "I048": 11, "I0FW": 12, "I0AV": 13, "I0U2": 14, "I0U5": 15,
    "I0QN": 16, "I07Y": 17, "I055": 18,
}

TALENT_BITS = {
    "I0LO": 0, "I0PE": 1, "I0A2": 2, "I0LS": 3, "I09O": 4, "I0LR": 5, "I09V": 6, "I0LQ": 7, "I0PD": 8,
    "I0PF": 9, "I0A3": 10, "I0PG": 11, "I0HS": 12, "I0TZ": 13, "I0U1": 14,
    # berserker.IGNORED_TALENTS: no effect on the fight
    "I0MD": 20, "I0MC": 21, "I0LP": 22, "I0PH": 23, "I0U0": 24,
}
GLYPH_BITS = {"I0H3": 20, "I0EN": 17, "I0H4": 18, "I0HB": 19, "I0H5": 16, "I0AV": 0, "I0JA": 1, "I07B": 2, "I0EK": 3, "I0HC": 4, "I0OF": 5, "I0EJ": 6, "I0GZ": 7, "I0H0": 8, "I0H6": 9}
NO_EFFECT = frozenset()
SPECS = {"headhunter": 0, "poison": 1, "fury": 2}

# Level-15 Berserker O005 (map 2.5.2c): base attributes int(base + 14 * per-level), base health.
LEVEL = 15
BASE_STR = int(14 + (LEVEL - 1) * 1.4)
BASE_AGI = int(28 + (LEVEL - 1) * 2.8)
BASE_INT = int(8 + (LEVEL - 1) * 0.8)
BASE_HP = 230.0
WHITE_BASE = 30.0


def level_stats(LEVEL: int) -> list:
    """[INT, STR, AGI] of the hero's sheet without items at a level."""
    BASE_STR = int(14 + (LEVEL - 1) * 1.4)
    BASE_AGI = int(28 + (LEVEL - 1) * 2.8)
    BASE_INT = int(8 + (LEVEL - 1) * 0.8)
    return [float(BASE_INT), float(BASE_STR), float(BASE_AGI)]


SWING = 1.6

# Talent names and the talents without a fight effect (moved from the removed sunken_sim.berserker model).
TALENT_NAMES = {'I0LO': 'Axe Mastery',
    'I0PE': 'Might of Dambala',
    'I0A2': 'Berserk',
    'I0LS': 'Executor',
    'I09O': 'Deadly Poison',
    'I0LP': 'Voodoo Shuffle',
    'I0LR': 'Poison Bomb',
    'I09V': 'Boneslicer',
    'I0LQ': 'Blood Craze',
    'I0PD': 'Leeching Poison',
    'I0PF': 'Poisoned Blades',
    'I0A3': 'Blood Hunter',
    'I0PG': 'Way of the Snake',
    'I0PH': "Taz'dingo", 'I0HS': 'Wound Poison',
    'I0TZ': 'Hemotoxin',
    'I0U0': 'Gurubashi Ward',
    'I0U1': 'Gift of the Blood God'}
IGNORED_TALENTS = frozenset({"I0MD", "I0MC", "I0LP", "I0PH", "I0U0"})


def berserker_tables(space, items, sources) -> dict:
    """class_cl.character_tables with the agility primary fold and the berserker-only per-piece columns."""

    from sunken_sim import pressure, shadow
    from sunken_sim.stacking import stack_fields

    if (pressure.ATTACK_INTERVAL, pressure.ATTACK_COOLDOWN, pressure.SLOTS, pressure.HIT_OF_MAX, pressure.HEAL_OF_MAX,
            pressure.HEAL_EVERY, pressure.HP_FLOOR, pressure.STR_HP) != (0.2, 1.0, 5, 0.05, 0.75, 3.0, 1.0, 15.0):
        raise ValueError("kernel constants assume the 2026-11-17 hero health model")
    t = C.character_tables(space, items, sources, SPECIAL_BITS, TALENT_BITS, GLYPH_BITS, NO_EFFECT,
                           [*level_stats(C.hero_level()), float(BASE_HP)], "Berserker")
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
        health = C.health_lines(item.tip)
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


KINDS5 = (*C.KINDS, np.uint64, np.uint64)  # and the power a fight missed


class BerserkerCL(C.ExactCL):
    hero = "berserker"
    PYTHON = False  # sunken_sim.berserker fight model removed 2026-11-21: fixtures + report mode
    KERNEL = KERNEL
    SPECS = SPECS
    TALENT_BITS = TALENT_BITS
    GLYPH_BITS = GLYPH_BITS
    NO_EFFECT = NO_EFFECT
    KEY_FREE = ()  # no timeline cache: every ESC trial is its own fight
    TABLE_KEYS = ("dp0", "dp1", "count_without", "total", "npieces", "pkind", "pamp", "fold", "uniq", "pmask", "psrc",
                  "pal", "base", "pimask", "pinc")
    SCALARS = {"count_without": np.int64, "total": np.int64, "npieces": np.int32}

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.pow_b = np.zeros(0, dtype=np.uint64)
        self.pow_e = np.zeros(0, dtype=np.uint64)
        self.pow_v = np.zeros(0, dtype=np.float64)
        self._pow_upload()
        self.counts.update(pow_values=0, pow_reruns=0)

    @staticmethod
    def module():
        raise RuntimeError("berserker: the Python fight model was removed (2026-11-21)")

    def tables(self, space, items, sources):
        return berserker_tables(space, items, sources)

    def timeline_key(self, build):
        # berserker.simulate has no fight cache: every trial is scored on its own points
        from dataclasses import fields

        return tuple((f.name, getattr(build, f.name)) for f in fields(build) if f.name.endswith("_points"))

    # -- x ** y table ---------------------------------------------------
    def _pow_upload(self) -> None:
        mf = self.cl.mem_flags
        b = self.pow_b if len(self.pow_b) else np.zeros(1, dtype=np.uint64)
        e = self.pow_e if len(self.pow_e) else np.zeros(1, dtype=np.uint64)
        v = self.pow_v if len(self.pow_v) else np.zeros(1, dtype=np.float64)
        self._pow_host = [np.ascontiguousarray(a) for a in (b, e, v)]
        self._pow_bufs = [self.cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a) for a in self._pow_host]

    def _host(self) -> list:
        return [*self.host_tabs, *self._pow_host, np.int32(len(self.pow_b))]

    def _pow_args(self):
        return [*self._pow_bufs, np.int32(len(self.pow_b))]

    def pow_add(self, kb, ke) -> int:
        """Add host-Python ``x ** y`` for the (x, y) float64 bit patterns."""
        pairs = sorted(set(zip((int(x) for x in kb), (int(y) for y in ke))) - set(zip(self.pow_b.tolist(), self.pow_e.tolist())))
        if not pairs:
            return 0
        allp = sorted(set(zip(self.pow_b.tolist(), self.pow_e.tolist())) | set(pairs))
        vals = dict(zip(zip(self.pow_b.tolist(), self.pow_e.tolist()), self.pow_v.tolist()))
        for b, e in pairs:
            x = float(np.array([b], dtype=np.uint64).view(np.float64)[0])
            y = float(np.array([e], dtype=np.uint64).view(np.float64)[0])
            vals[(b, e)] = x ** y
        self.pow_b = np.array([p[0] for p in allp], dtype=np.uint64)
        self.pow_e = np.array([p[1] for p in allp], dtype=np.uint64)
        self.pow_v = np.array([vals[p] for p in allp], dtype=np.float64)
        self._pow_upload()
        self.counts["pow_values"] = len(self.pow_b)
        return len(pairs)

    # -- launches with the pow table --------------------------------------
    def _ensure(self, n: int) -> None:
        if n <= self._cap:
            return
        super()._ensure(n)
        mf = self.cl.mem_flags
        self.out_mb = self.cl.Buffer(self.ctx, mf.WRITE_ONLY, 8 * self._cap)
        self.out_me = self.cl.Buffer(self.ctx, mf.WRITE_ONLY, 8 * self._cap)

    def _read5(self, n):
        dps, group, status = self._read(n)
        mb = np.empty(n, dtype=np.uint64)
        me = np.empty(n, dtype=np.uint64)
        self.cl.enqueue_copy(self.queue, mb, self.out_mb)
        self.cl.enqueue_copy(self.queue, me, self.out_me)
        self.queue.finish()
        return dps, group, status, mb, me

    def _launch_rows(self, chunks, tmasks, gmasks, points):
        cl = self.cl
        n = len(chunks)
        self._ensure(n)
        mf = cl.mem_flags

        def buf(a):
            return cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))

        pts = np.ascontiguousarray(np.asarray(points, dtype=np.int32).reshape(n, C.NP))
        # The buffers must outlive the launch: a kernel argument does not keep its buffer alive.
        args = [buf(np.asarray(chunks, dtype=np.int64)), buf(np.asarray(tmasks, dtype=np.uint32)),
                buf(np.asarray(gmasks, dtype=np.uint32)), buf(pts), buf(pts)]
        self.k_rows_any.set_args(np.int32(n), np.int32(self.targets), *args, *self.tab_args, *self._pow_args(),
                                 self.out_dps, self.out_group, self.out_status, self.out_mb, self.out_me)
        cl.enqueue_nd_range_kernel(self.queue, self.k_rows_any, *C.launch_size(self.cl, self.device, self.k_rows_any, n))
        out = self._read5(n)
        del args
        return out

    def _settle(self, dps, group, status, mb, me, rerun) -> None:
        for _ in range(MAX_POW_ROUNDS):
            idx = np.nonzero(status == POW_MISS)[0]
            if not len(idx):
                return
            self.pow_add(mb[idx], me[idx])
            d, g, s, b, e = rerun(idx)
            dps[idx], group[idx], status[idx], mb[idx], me[idx] = d, g, s, b, e
            self.counts["pow_reruns"] += len(idx)

    def _bare_card(self, start: int, n: int):
        self._ensure(n)
        self.k_bare.set_args(np.int64(start), np.int32(n), np.int32(self.targets), *self.tab_args, *self._pow_args(),
                             self.out_dps, self.out_group, self.out_status, self.out_mb, self.out_me)
        self.cl.enqueue_nd_range_kernel(self.queue, self.k_bare, *C.launch_size(self.cl, self.device, self.k_bare, n))
        return self._read5(n)

    @C.with_room
    def bare(self, start: int, n: int):
        dps, group, status, mb, me = C.shared(self, "cls_bare", n, [np.int64(start), np.int32(n), np.int32(self.targets), *self._host()],
                                              KINDS5, lambda m: self._bare_card(start, m))
        self.counts["bare_rows"] += n

        def rerun(idx):
            k = len(idx)
            self.k_rows_any = self.k_rows_bare
            return self._launch_rows(start + idx.astype(np.int64), np.zeros(k, np.uint32), np.zeros(k, np.uint32),
                                     np.zeros((k, C.NP), np.int32))

        self._settle(dps, group, status, mb, me, rerun)
        return dps, group, status

    @C.with_room
    def rows(self, chunks, tmasks, gmasks, points, tlpoints=None):
        n = len(chunks)
        if n == 0:
            return np.empty(0), np.empty(0, np.uint8), np.empty(0, np.uint8)
        chunks = np.asarray(chunks, dtype=np.int64)
        tmasks = np.asarray(tmasks, dtype=np.uint32)
        gmasks = np.asarray(gmasks, dtype=np.uint32)
        points = np.asarray(points, dtype=np.int32).reshape(n, C.NP)
        self.k_rows_any = self.k_rows
        rows = [np.ascontiguousarray(a) for a in (chunks, tmasks, gmasks, points)]
        dps, group, status, mb, me = C.shared(self, "cls_rows", n, [np.int32(n), np.int32(self.targets), *rows, rows[3], *self._host()],
                                              KINDS5, lambda m: self._launch_rows(*[a[:m] for a in rows]))
        self.counts["rows"] += n

        def rerun(idx):
            self.k_rows_any = self.k_rows
            return self._launch_rows(chunks[idx], tmasks[idx], gmasks[idx], points[idx])

        self._settle(dps, group, status, mb, me, rerun)
        return dps, group, status

    # -- explicit pieces and the report ------------------------------------
    def picks_of(self, codes) -> list[int]:
        """Piece indices of an item list (at most 6; -1 pads empty slots)."""
        index = {piece.code: i for i, piece in enumerate(self.space.pieces)}
        out = [index[c] for c in codes]
        if len(out) > 6:
            raise ValueError("more than 6 items")
        return out + [-1] * (6 - len(out))

    def _pick_launch(self, kernel, picks, tmasks, gmasks, points, extra_out=()):
        cl = self.cl
        n = len(picks)
        self._ensure(n)
        mf = cl.mem_flags

        def buf(a):
            return cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))

        args = [buf(np.asarray(picks, dtype=np.int32).reshape(n, 6)), buf(np.asarray(tmasks, dtype=np.uint32)),
                buf(np.asarray(gmasks, dtype=np.uint32)), buf(np.asarray(points, dtype=np.int32).reshape(n, C.NP))]
        kernel.set_args(np.int32(n), np.int32(self.targets), *args, *self.tab_args, *self._pow_args(),
                        self.out_dps, self.out_group, self.out_status, self.out_mb, self.out_me, *extra_out)
        cl.enqueue_nd_range_kernel(self.queue, kernel, *C.launch_size(self.cl, self.device, kernel, n))
        out = self._read5(n)
        del args
        return out

    @C.with_room
    def pick(self, picks, tmasks, gmasks, points):
        """DPS of explicit builds: picks (n, 6) piece indices, -1 = empty slot."""
        n = len(picks)
        if n == 0:
            return np.empty(0), np.empty(0, np.uint8), np.empty(0, np.uint8)
        if not hasattr(self, "_k_pick"):
            self._k_pick = self.cl.Kernel(self.p_full, "cls_pick")
        picks = np.asarray(picks, dtype=np.int32).reshape(n, 6)
        tmasks = np.asarray(tmasks, dtype=np.uint32)
        gmasks = np.asarray(gmasks, dtype=np.uint32)
        points = np.asarray(points, dtype=np.int32).reshape(n, C.NP)
        rows = [np.ascontiguousarray(a) for a in (picks, tmasks, gmasks, points)]
        dps, group, status, mb, me = C.shared(self, "cls_pick", n, [np.int32(n), np.int32(self.targets), *rows, *self._host()],
                                              KINDS5, lambda m: self._pick_launch(self._k_pick, *[a[:m] for a in rows]))
        # A fight stops at its first missing x ** y: keep adding values while every round fills some.
        for _ in range(1000):
            idx = np.nonzero(status == POW_MISS)[0]
            if not len(idx) or not self.pow_add(mb[idx], me[idx]):
                break
            d, g, st, b_, e_ = self._pick_launch(self._k_pick, picks[idx], tmasks[idx], gmasks[idx], points[idx])
            dps[idx], group[idx], status[idx], mb[idx], me[idx] = d, g, st, b_, e_
            self.counts["pow_reruns"] += len(idx)
        return dps, group, status

    SOURCE_NAMES = ("Автоатака", "Toxic Sack", "Skull Split", "Venomous Axes", "Surge of Toxins", "Way of the Snake",
                    "Axe Mastery", "Всплеск огня", "Sulfuras", "Sulfuras (удар)",
                    "Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard",
                    "Bloodlord's Regalia", "Ice Cleaver", "Dark Ranger's Longbow", "Saberclaws", "Glyph of Blood Violence", "Sigil of Al'ar", "Black Raven", "Signet of the Swarm", "Signet of the Swarm (DISEASE)", "Crown of the Scourgelord", "Sinister Deathblade") + INC.EX_SOURCES
    ACTION_NAMES = ("Toxic Sack", "Skull Split")
    STAT_KEYS = ("agi", "str", "int", "damage", "potency", "mastery", "crit", "rating", "haste", "attack_speed", "luck",
                 "magic_add", "phys_add", "hp", "mana_max", "mana_regen", "galactic", "cd_temp", "flat_cdr", "armor_pen")
    NSRC, MAXA = 32, 64

    @C.report_with_room
    def report(self, codes, talents=(), glyphs=(), points: dict | None = None) -> dict:
        """One fight with the sources in Ledger order, the casts, mana left and the stat sheet."""
        from sunken_sim.esc import ESC_ATTRS

        cl = self.cl
        if not hasattr(self, "_k_report"):
            opts = ["-cl-std=CL1.2", f"-DSPEC={self.SPECS[self.spec]}", "-DTALENTS=1", "-DREPORT=1"] + C.level_opts(self.hero) + C.scenario_opts() + C.target_opts(self.targets)
            self._p_report = cl.Program(self.ctx, self.KERNEL).build(options=opts)
            self._k_report = cl.Kernel(self._p_report, "cls_report")
        mf = cl.mem_flags
        picks = np.asarray([self.picks_of(codes)], dtype=np.int32)
        tm = np.asarray([self.talent_mask(talents)], dtype=np.uint32)
        gm = np.asarray([self.glyph_mask(glyphs)], dtype=np.uint32)
        pts = np.asarray([[int((points or {}).get(k, 0)) for k in ESC_ATTRS]], dtype=np.int32)
        outs = {
            "src": np.empty(self.NSRC, np.float64), "ord": np.empty(self.NSRC, np.int32), "nord": np.empty(1, np.int32),
            "mana": np.empty(1, np.float64), "act_t": np.empty(self.MAXA, np.float64),
            "act_id": np.empty(self.MAXA, np.int32), "nact": np.empty(1, np.int32), "stats": np.zeros(len(self.STAT_KEYS), np.float64),
        }
        for _ in range(1000):
            bufs = {k: cl.Buffer(self.ctx, mf.WRITE_ONLY, v.nbytes) for k, v in outs.items()}
            dps, group, status, mb, me = self._pick_launch(
                self._k_report, picks, tm, gm, pts,
                [bufs[k] for k in ("src", "ord", "nord", "mana", "act_t", "act_id", "nact", "stats")])
            if status[0] != POW_MISS:
                break
            self.pow_add(mb, me)
        if status[0]:
            raise C.Declined(f"berserker report status {int(status[0])}")
        for k, v in outs.items():
            cl.enqueue_copy(self.queue, v, bufs[k])
        self.queue.finish()
        sources = {}
        for i in range(int(outs["nord"][0])):
            sources[self.SOURCE_NAMES[int(outs["ord"][i])]] = float(outs["src"][i])
        total = 0.0
        for v in sources.values():
            total += v
        stats = dict(zip(self.STAT_KEYS, (float(x) for x in outs["stats"])))
        stats["galactic"] = bool(stats["galactic"])
        actions = [(float(outs["act_t"][i]), self.ACTION_NAMES[int(outs["act_id"][i])]) for i in range(int(outs["nact"][0]))]
        return {"dps": float(dps[0]), "total": total, "sources": sources, "actions": actions,
                "mana_left": float(outs["mana"][0]), "stats": stats, "group": int(group[0])}

    @property
    def k_rows_bare(self):
        if not hasattr(self, "_k_rows_bare"):
            self._k_rows_bare = self.cl.Kernel(self.p_bare, "cls_rows")
        return self._k_rows_bare


oracle = C.oracle
parity = C.parity
parity_full = C.parity_full
random_builds = C.random_builds
self_check = C.self_check


# Builds whose fight depends on the incoming hits (talents and items): their frozen pre-2026-11-21 values changed
# on purpose with the incoming-hit model and are not replayed by farm/hybrid/test_fixtures.py.
INCOMING_TALENTS = frozenset({"I0LO", "I0A2", "I09V"})
INCOMING_ITEMS = INC.INCOMING_ITEMS | {"I0U5"}


# map fixes the Python model lacked (tools/refreeze_fixtures.py marks those fights "model_fix"): the Sulfuras splash
# gets Potency and the DamageIncrease pool per dummy (2026-11-30)
MODEL_FIX_ITEMS = frozenset({"I07W", "I08P", "I06O", "I041", "I0DC", "ram1", "I0HH", "I09E", "I0HR", "I06K", "I07U", "I0BR", "I08J"})  # I08J: Longbow arrows (2026-12-04)
MODEL_FIX_GLYPHS = frozenset({"I0H6"})
