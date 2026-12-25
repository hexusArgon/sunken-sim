"""Exact float64 OpenCL kernel for Paladin fights (Retribution, Protection, Holy).

One work-item scores one fight: unrank the six items (or take explicit pieces), fold the sheet like the removed
``sunken_sim.paladin.stats_of`` (strength primary, own typed adds, luck from tooltips), run its ``_fight_events``
and score each event as its ``score_events`` the moment it is emitted. Report mode (-DREPORT=1) keeps the sources
in Ledger order, casts, mana left and the stat sheet. Negative armour: the host's shadow.armor_taken table. The
Python model was removed 2026-12-08 (frozen fights: farm/hybrid/fixtures/paladin.json). Host side:
farm.hybrid.class_cl.
"""

from __future__ import annotations

import numpy as np

from farm.hybrid import attack_procs_cl as AP
from farm.hybrid import class_cl as C
from farm.hybrid import incoming_cl as INC

MAXO = 64
NPAL = 14

KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

#ifndef TALENTS
#define TALENTS 1
#endif
/* REPORT 1: the report kernel also keeps the final state (sources in Ledger order, casts, mana) */
#ifndef REPORT
#define REPORT 0
#endif
#define MAXA 160
#define NNEG 32  /* shadow.armor_taken(-k), k = 1..NNEG, filled by the host */
#ifndef LEVEL
#define LEVEL 15.0  /* the build option of farm.hybrid.class_cl.level_opts */
#endif
#define CLS_INT_HERO 0   /* Strength hero: the model heal comes from an ally */
#define CLS_AGI_HERO 0
@INC_HEAD@
/* INC_OFF 1 (tests only): no incoming hits and no hero health, as before 2026-12-08 */
#ifndef INC_OFF
#define INC_OFF 0
#endif
#define BS 8
#ifndef MAXT
#define MAXT 10  /* class_cl.target_opts: 8 unless the fight has more targets */
#endif
/* spec: 0 retribution, 1 protection, 2 holy */
#ifndef SPEC
#define SPEC 0
#endif
#define SP_RET (SPEC == 0)

#define FIGHT 30.0
#define CAST_POINT 0.15
#define CAST_BACKSWING 0.30
#define MAXE 6
#define NF 15
#define NU 48
#define NP 11
#define NPAL 14
#define MAXO 64
#define MAXH 96
#define NSRC 34

#define S_SULF (1UL<<0)
#define S_ORB  (1UL<<1)
#define S_GALA (1UL<<2)
#define S_SULG (1UL<<3)
#define S_TLUM (1UL<<4)
#define S_JUDG (1UL<<5)
#define S_BELL (1UL<<6)
#define S_GLAS (1UL<<7)
#define S_FLSK (1UL<<8)
#define S_I03C (1UL<<9)
#define S_I00L (1UL<<10)
#define S_I00Y (1UL<<11)
#define S_HARN (1UL<<12)
#define S_ATIE (1UL<<13)
#define S_CORE (1UL<<14)
#define S_UNSI (1UL<<15)
#define S_SILM (1UL<<16)
#define S_VOID (1UL<<17)  /* Voidseeker Hood I07Y */
#define S_ICLV (1UL<<18)  /* Iron Cleaver I055 */

#define T_TOLL (1u<<0)
#define T_KNOW (1u<<1)
#define T_DHAM (1u<<2)
#define T_STORM (1u<<3)
#define T_ZEAL (1u<<4)
#define T_HOJ (1u<<5)
#define T_HMAS (1u<<6)
#define T_CRUS (1u<<7)
#define T_INFU (1u<<8)   /* Infusion of Light I0ND */
#define T_RIGHT (1u<<9)  /* Righteousness I0OT */

#define G_UNSL (1u<<0)
#define G_GLASS (1u<<1)
#define G_FORT (1u<<2)
#define G_SUPR (1u<<3)
#define G_ANIM (1u<<4)
#define G_MIND (1u<<5)
#define G_FORTUNE (1u<<6)
#define G_THUN (1u<<16)  /* Glyph of Thunder I0H5: inc_cast_flush */
#define G_REPL (1u<<7)
#define G_FREN (1u<<8)
#define G_BV (1u<<9)  /* Glyph of Blood Violence I0H6 */

#define TM(r, x) (TALENTS && ((r)->tmask & (x)))
#define GM(r, x) (TALENTS && ((r)->gmask & (x)))

/* sources */
#define N_HAMMER 0
#define N_CS 1
#define N_STORM 2
#define N_AUTO 3
#define N_FURY 4
#define N_SPLASH 5
#define N_SULF 6
#define N_ECHO 7
#define N_HOJ 8
#define N_STUN 9
/* incoming-hit and item sources (farm/hybrid/incoming_cl.py) */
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
#define N_DINO 25   /* unused: the Paladin has no summons */
#define N_SWIM 26

/* armour kinds (ArmorDamage_Increase): item penetration only on the auto attack; the Paladin's spells and its
 * code damage (Crusader Strike, Righteous Fury, Hammer of Justice) are ATTACK_TYPE_NORMAL (Spells) */
#define P_PLAIN 0
#define P_MAG 1
#define P_ATK 2
#define P_PHYS 3

typedef struct {
  double str, agi, intel, potency, mastery, damage, crit, rating, haste, aspd;
  double magic_add, phys_add, armor_pen, spell_mult, auto_pct, attack_potency, cd_temp, flat_cdr;
  double luck, mana_max, mana_regen, cast_lock, stun_hit;
  double cast_refund, cast_refund_flat, cast_refund_mastery, attack_mana, attack_mana_pct, attack_mana_crit, damage_mana_pct;
  double ex_thr[MAXE], ex_pct[MAXE];
  int spell_crit, nexec, targets, glass, pool_on, direct;
  double hp;
  uint tmask, gmask;
  ulong mask;
  __global const double* negt;
@INC_ROW_FIELDS@
} Row;

typedef struct {
  double src[NSRC]; int ord[NSRC]; int nord; ulong seen;
  double taken, attack_c, spell_c, knowledge, echo_ch;
} Sco;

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

inline void add_src(Sco* q, int id, double amount) {
  ulong bit = 1UL << id;
  if (q->seen & bit) q->src[id] = q->src[id] + amount;
  else { q->seen |= bit; q->ord[q->nord++] = id; q->src[id] = 0.0 + amount; }
}

inline double typed_bonus(const Row* sc, const Sco* q, int magical, double when, double mastery_now) {
  double bonus = 1.0 + (magical ? sc->magic_add : sc->phys_add);
  if (sc->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(when);
  if (magical && (sc->mask & S_TLUM)) bonus += 0.05 + 0.005 * mastery_now;
  if (sc->glass) bonus *= 1.15;
  if (magical) bonus *= q->knowledge;
  return bonus;
}

/* paladin.score_events for one event */
void emit(const Row* sc, Sco* q, int name, double raw, int magical, double count, double when, double pot_scale,
          double mastery_now, int auto_scale) {
  double amount;
  if (name == N_SPLASH) {
    amount = raw * q->taken * exec_factor(sc, when);
  } else if (name == N_ECHO) {
    amount = raw * q->taken * exec_factor(sc, when) * q->echo_ch;
  } else {
    amount = raw + sc->potency * pot_scale;
    amount *= (auto_scale && !INC_OFF) ? (sc->glass ? 1.15 : 1.0) : typed_bonus(sc, q, magical, when, mastery_now);
    amount *= magical ? q->spell_c : q->attack_c;
    amount *= q->taken * exec_factor(sc, when);
    if (auto_scale) amount *= sc->auto_pct;
  }
  add_src(q, name, amount * count);
}

typedef struct {
  double h_start[MAXH], h_end[MAXH], h_next[MAXH], h_w[MAXH];
  int h_idx[MAXH]; uchar due[MAXH];
  int nh;
  double mana, mana_time;
  AP ap;
#if REPORT
  double act_t[MAXA]; int act_id[MAXA]; int nact;
#endif
  int armed;  /* Sulfuras B04S */
  /* Part B (2026-12-08): the direct path and the incoming layer */
  Sco* q;
  double xa;  /* attacks of the echo and the stab, for the counters of the fight loop */
  double lm; int direct, status, targets;
  double tk[4], tk2[4], tk4[4];
  double ch_e[MAXT][BS + 1], ch_m[MAXT][BS + 1]; int ch_n[MAXT]; double ch_t[MAXT], ch_lo[MAXT];  /* Chill */
@INC_ST_FIELDS@
} St;

/* actions: Crusader Strike, Blessed Hammer, Hammer of Justice (host ACTION_NAMES) */
void act(St* s, double now, int id) {
#if REPORT
  if (s->nact < MAXA) { s->act_t[s->nact] = now; s->act_id[s->nact] = id; }
  s->nact++;
#else
  (void)s; (void)now; (void)id;
#endif
}

inline void precover(St* s, const Row* tl, double now) {
  if (now > s->mana_time && s->mana < tl->mana_max) {
    double v = s->mana + tl->mana_regen * (now - s->mana_time);
    s->mana = (v < tl->mana_max) ? v : tl->mana_max;
  }
  s->mana_time = now;
}

int pay(St* s, const Row* tl, double cost, double now) {
  precover(s, tl, now);
  if (s->mana < cost) return 0;
  s->mana -= cost;
  double back = cost * tl->cast_refund + tl->cast_refund_flat + tl->cast_refund_mastery * tl->mastery;
  double v = s->mana + back;
  s->mana = (v < tl->mana_max) ? v : tl->mana_max;
  return 1;
}

inline void damage_mana(St* s, const Row* tl, double count) {
  if (tl->damage_mana_pct != 0.0) {
    double v = s->mana + tl->damage_mana_pct * tl->mana_max * count;
    s->mana = (v < tl->mana_max) ? v : tl->mana_max;
  }
}

/* the layer's recover(r, s, now) */
void recover(const Row* r, St* s, double now) { precover(s, r, now); }
double chance01(double v) {
  double m = (1.0 <= v) ? 1.0 : v;
  return (0.0 >= m) ? 0.0 : m;
}

#define CLS_ON_CODE 1
@INC_C1@
/* defined after the class hooks (INC_C2) */
void attack_heal(const Row* r, St* s, double now, double dealt);
void taken_event(const Row* r, St* s, double now, double m, double axe);
void inc_ice(const Row* r, St* s, int t, double now, double w, int freeze);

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
double cls_buffs(const Row* r, St* s, int t, double now) {
  return ((r->imask & (I_FORB | I_ICLE)) || INC2(r, I2_COLD)) ? CH_MASS(s, t, now) : 0.0;
}
double pool_m(const Row* r, St* s, int t, double now) {
  if (!r->pool_on) return 1.0;
  return pool_of(r, s, t, now, 15.0);
}
/* the armour factor of kind k on dummy t: Apocalypse's faerie fires mix armour 13 / 11 in */
double tkt_a(const Row* r, const St* s, int k, int t, double now) {
  if (!(r->imask & I_APOC)) return s->tk[k];
  double w2, w4;
  inc_apoc_w(r, s, t, now, &w2, &w4);
  return (1.0 - w2 - w4) * s->tk[k] + w2 * s->tk2[k] + w4 * s->tk4[k];
}
double tkt(const Row* r, const St* s, int k, int t, double now) { return inc_arm(r, t, tkt_a(r, s, k, t, now)); }

/* one scored event: the compiled Part-A emit, or the direct path (per dummy armour kind, DamageIncrease pool,
 * Progenitor Mallet x 0.5 on typed damage, per-damage procs). raw x wt is the Part-A raw; wt = the expected number
 * of instances per target (Divine Toll's weighted hammer), Potency per instance on the direct path. tsel: dummy hit
 * (>= 0) or -1 = count spread over every dummy. Returns the damage of one instance. */
double pemit(const Row* sc, St* s, int name, double raw, double wt, int magical, double count, double when,
             double pot_scale, double mastery_now, int auto_scale, int pk, int tsel) {
  Sco* q = s->q;
  if (!s->direct) {
    emit(sc, q, name, raw * wt, magical, count, when, pot_scale, mastery_now, auto_scale);
    return 0.0;
  }
  if (count <= 0.0 || wt <= 0.0) return 0.0;
  double ex = exec_factor(sc, when);
  int lo = (tsel >= 0) ? tsel : 0, hi = (tsel >= 0) ? tsel + 1 : s->targets;
  double c = ((tsel >= 0) ? count : count / (double)s->targets) * wt;
  double sum = 0.0, d = 0.0;
  for (int t = lo; t < hi; t++) {
    if (name == N_SPLASH) {
      /* Fire Orb (DAMAGE_TYPE_NORMAL, Spells, no type): 20 + 0.35 STR + Potency, Glass Cannon, the pool, armour 15 */
      d = (raw + sc->potency) * (sc->glass ? 1.15 : 1.0) * INC_MALLET(sc, 1) * tkt(sc, s, P_PLAIN, t, when)
          * pool_m(sc, s, t, when) * ex;
    } else if (name == N_ECHO) {
      /* the Sulfuras echo: DAMAGE_TYPE_ENHANCED, no Potency, no penetration, no pool, no Mallet */
      d = raw * INC_ENH(tkt(sc, s, P_PLAIN, t, when)) * ex;
    } else {
      double amount = raw + sc->potency * pot_scale;
      /* the auto attack has no damage type: Glass Cannon only (INC_OFF: Physical Type) */
      amount *= (auto_scale && !INC_OFF) ? (sc->glass ? 1.15 : 1.0) : typed_bonus(sc, q, magical, when, mastery_now);
      amount *= magical ? q->spell_c : q->attack_c;
      if (auto_scale) amount *= INC_OFF ? sc->auto_pct : 1.0 + atk_inc(sc, s, when);
      d = amount * INC_MALLET(sc, 0) * tkt(sc, s, pk, t, when) * pool_m(sc, s, t, when) * ex;
      if (INC_OFF || !auto_scale) inc_apoc(sc, s, t, when, magical ? 1 : 0, c);
    }
    sum += d * c;
    inc_bv(s, t, when, c);
    if (s->hp_on) inc_dealt(sc, s, when, d, c);
  }
  add_src(q, name, sum);
  return d;
}

/* item_dmg of the incoming layer: a damage instance of the Paladin per count on dummy t (Potency per instance;
 * magical 1: Magical Type, spell crit, Voidseeker; 2: Physical Type, Iron Cleaver; else untyped: Glass Cannon),
 * the pool, Progenitor Mallet */
void item_dmg(const Row* r, St* s, int name, double raw, int t, double when, int magical_type, double count) {
  const int na = s->noarm;  /* DAMAGE_TYPE_MAGIC: no armour */
  s->noarm = 0;
  if (count <= 0.0 || when >= FIGHT) return;
  double amount = raw / count + r->potency;
  if (magical_type) {
    double bonus = 1.0 + ((magical_type == 1) ? r->magic_add : r->phys_add);
    if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(when);
    if (magical_type == 1 && (r->mask & S_TLUM)) bonus += 0.05 + 0.005 * r->mastery;
    if (r->glass) bonus *= 1.15;
    if (magical_type == 1) bonus *= s->q->knowledge;
    amount *= bonus;
    if (r->spell_crit) amount *= crit_factor(r->crit, r->spell_mult + r->rating);
  } else if (r->glass) amount *= 1.15;
  double dealt = amount * pool_m(r, s, t, when) * INC_MALLET(r, magical_type == 0 && INC_HERO_PLAIN(name))
                 * (na ? 1.0 : tkt(r, s, (magical_type == 1) ? P_MAG : (magical_type == 2) ? P_PHYS : P_PLAIN, t, when))
                 * exec_factor(r, when) * count;
  if (dealt != 0.0) add_src(s->q, name, dealt);
  if (INC_PROC_DMG(name)) inc_bv(s, t, when, count);
  damage_mana(s, r, count);
  if (s->hp_on) inc_dealt(r, s, when, dealt / count, count);
}
/* Coldspine Rod: Chill 4 s with probability p on dummy t */
void cls_chill(const Row* r, St* s, int t, double when, double p) {
  inc_ice(r, s, t, when, p, 0);
  bmaybe(CH_ARGS(s, t), when, 4.0, p, p);
}
void cls_taken(const Row* r, St* s, double now, double m, double axe) { (void)r; (void)s; (void)now; (void)m; (void)axe; }
void cls_attacked(const Row* r, St* s, int j, double now, double m) { (void)r; (void)s; (void)j; (void)now; (void)m; }
void cls_evade(const Row* r, St* s, int j, double now, double evaded) { (void)r; (void)s; (void)j; (void)now; (void)evaded; }
double cls_hit(const Row* r, St* s, double now) { (void)r; (void)s; (void)now; return 1.0; }
/* hooks of the code attacks' item effects (inc_code_flush) */
void cls_on_code(const Row* r, St* s, int t, double when, double own, double echo, double stab, double crit, double dealt) {
  (void)own; (void)crit; (void)dealt;
  /* Zeal charges, Righteous Fury's count, Crusade stacks: the fight loop */
  s->xa += echo + stab;
  if (r->damage_mana_pct != 0.0) damage_mana(s, r, echo);
}

double cls_dcs(const Row* r, const St* s, double when) { (void)s; (void)when; return 13.0 + 0.75 * r->str + r->damage; }
double cls_enh(const Row* r, St* s, int t, double when) { return INC_ENH(tkt(r, s, P_PLAIN, t, when)); }
#define CLS_ADD_SRC(s, id, v) add_src((s)->q, id, v)
#define CLS_SRC(s, id) (((s)->q->seen & (1UL << (id))) ? (s)->q->src[id] : 0.0)
#define CLS_SEEN(s) ((s)->q->seen)

double cls_primary(const Row* r) { return r->str; }
void cls_lifesteal(const Row* r, St* s, double amount) { (void)r; (void)s; (void)amount; }
double cls_heal_flat(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
double cls_heal_mod(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
void cls_own_heal(const Row* r, St* s, double total) { (void)r; (void)s; (void)total; }

@INC_C2@

/* the auto attack on dummy 0: lifesteal, Saberclaws, Deathblade, Apocalypse's cripple, Dark Ranger's Longbow */
void attack_fx(const Row* r, St* s, double now, double dealt, double power) {
  if (!s->direct) return;
  if (s->hp_on) attack_heal(r, s, now, dealt);
  inc_on_attack(r, s, 0, now, 1.0, r->crit, 2.0 + r->rating, r->str, power);
  if (r->imask & I_LBOW) inc_longbow(r, s, now, 0, 1.0, chance01(r->crit / 100.0), power, s->targets);
}

inline double cooldown_of(double base, double haste, const Row* tl) {
  double v = (base * tl->cd_temp - (tl->flat_cdr + inc_flat(tl, base))) / (1.0 + haste);
  return (v > 0.5) ? v : 0.5;
}

inline double hammer_count(const St* s, double now) {
  double w = 0.0;
  for (int i = 0; i < s->nh; i++) if (s->h_start[i] <= now && now < s->h_end[i]) w = w + s->h_w[i];
  return w;
}

void keep_hammers(St* s, double moment) {
  int k = 0;
  for (int i = 0; i < s->nh; i++) {
    if (s->h_end[i] > moment + 1e-9) {
      s->h_start[k] = s->h_start[i]; s->h_end[k] = s->h_end[i]; s->h_next[k] = s->h_next[i];
      s->h_w[k] = s->h_w[i]; s->h_idx[k] = s->h_idx[i]; k++;
    }
  }
  s->nh = k;
}

/* Infusion of Light I0ND (Healing Func014: a heal of the Paladin on a hero, 3% x Luck): every Strength ability's
 * remaining cooldown - 20% of its base cooldown (expected value) */
void pal_heal_proc(const Row* tl, St* s, double now, double* cs, double* hammer, double* hoj) {
#if !INC_OFF
  if (!TM(tl, T_INFU)) return;
  double p = chance01(0.03 * s->lm);
  if (*cs > now) { double v = *cs - p * 0.20 * 6.0; *cs = (v > now) ? v : now; }
  if (*hammer > now) { double v = *hammer - p * 0.20 * 4.5; *hammer = (v > now) ? v : now; }
  if (*hoj > now) { double v = *hoj - p * 0.20 * 18.0; *hoj = (v > now) ? v : now; }
#else
  (void)tl; (void)s; (void)now; (void)cs; (void)hammer; (void)hoj;
#endif
}

/* paladin._fight_events on the timeline sheet, each event scored on the scored sheet */
#if REPORT
double fight(const Row* tl, const Row* sc, __global const double* orbit, int olen, int* status, St* ks, Sco* kq) {
#else
double fight(const Row* tl, const Row* sc, __global const double* orbit, int olen, int* status) {
#endif
  St s; Sco q;
  if (sc->x_any) tl = sc;  /* the timed item buffs change the row: one row */
#if REPORT
  s.nact = 0;
#endif
  q.taken = armor_taken(sc, 15.0 - sc->armor_pen);
  q.attack_c = crit_factor(sc->crit, 2.0 + sc->rating);
  q.spell_c = sc->spell_crit ? crit_factor(sc->crit, sc->spell_mult + sc->rating) : 1.0;
  q.knowledge = (SP_RET && TM(sc, T_KNOW)) ? (1.0 + 0.003 * sc->intel) : 1.0;
  q.echo_ch = 0.10 * (1.0 + sc->luck);
  q.nord = 0; q.seen = 0u;
  /* Part B: the incoming layer and the direct path */
  s.q = &q; s.lm = 1.0 + sc->luck; s.direct = sc->direct; s.status = 0; s.targets = sc->targets; s.tnow = 0.0;
  {
    double m0 = armor_taken(sc, 15.0), ma = armor_taken(sc, 15.0 - sc->armor_pen);
    s.tk[P_PLAIN] = m0;
    s.tk[P_MAG] = (sc->mask & S_VOID) ? m0 / m0 * armor_taken(sc, 15.0 - 2.0) : m0;
    s.tk[P_ATK] = (INC_OFF && (sc->mask & S_ICLV)) ? ma / m0 * armor_taken(sc, 15.0 - 3.0) : ma;
    s.tk[P_PHYS] = (sc->mask & S_ICLV) ? m0 / m0 * armor_taken(sc, 15.0 - 3.0) : m0;
    for (int d = 1; d <= 2; d++) {
      double a = 15.0 - 2.0 * (double)d;
      double n0 = armor_taken(sc, a), na = armor_taken(sc, a - sc->armor_pen);
      double* tk = (d == 1) ? s.tk2 : s.tk4;
      tk[P_PLAIN] = n0;
      tk[P_MAG] = (sc->mask & S_VOID) ? n0 / n0 * armor_taken(sc, a - 2.0) : n0;
      tk[P_ATK] = (INC_OFF && (sc->mask & S_ICLV)) ? na / n0 * armor_taken(sc, a - 3.0) : na;
      tk[P_PHYS] = (sc->mask & S_ICLV) ? n0 / n0 * armor_taken(sc, a - 3.0) : n0;
    }
  }
  for (int t = 0; t < MAXT; t++) { s.ch_n[t] = 0; s.ch_t[t] = 0.0; s.ch_lo[t] = INFINITY; }
  inc_init(sc, &s, sc->targets, 0, 0);
  s.bv_g = GM(sc, G_BV) ? 1 : 0;
  s.bv_on = INC_BV_ON(sc, s.bv_g);
#if INC_OFF
  s.hits_on = 0; s.hp_on = 0;
#endif
  int hit_j = -1, hit_k = -1;
  const int targets = tl->targets;
  const double tg = (double)targets;
  double haste = tl->haste;
  double mastery_bonus = 0.0;
  double zeal_charges = 0.0;
  s.xa = 0.0;
  double zeal_until = -1.0, cs_until = -1.0, next_attack = 0.0, next_cs = 0.0, next_hammer = 0.0, next_hoj = 0.0, busy = 0.0;
  double fury_attacks = 0.0, crusade = 0.0;
  s.armed = 0;
  s.nh = 0;
  double hammer_duration = TM(tl, T_DHAM) ? 12.0 : 9.0;
  s.mana = tl->mana_max; s.mana_time = 0.0;
  ap_init(&s.ap, GM(tl, G_FREN) ? frenzy_chance(tl->luck) : 0.0, (tl->mask & S_SILM) ? SILENT_AS : 0.0,
          (tl->mask & S_SILM) ? SILENT_DUR : 0.0);
  const int sulf = (tl->mask & S_SULF) != 0;
  double toll = (TM(tl, T_TOLL) || (tl->mask & S_BELL)) ? 0.25 * (1.0 + tl->luck) : 0.0;
  const int hoj = TM(tl, T_HOJ) != 0;
  const int zeal = TM(tl, T_ZEAL) != 0;
  int guard = 0;
  inc_start(sc, &s);
  while (next_attack < FIGHT || next_cs < FIGHT || next_hammer < FIGHT || s.nh > 0) {
    guard += 1;
    if (guard > 200000) break;
    if (s.status) break;
    inc_bv_flush(sc, &s, sc->str, 0);
    if (sc->x_dyn) haste = tl->haste + (double)crusade / 100.0;
    if (s.xa > 0.0) {
      zeal_charges = (zeal_charges > s.xa) ? zeal_charges - s.xa : 0.0;
      fury_attacks += s.xa;
      if (TM(tl, T_CRUS) && crusade < 20.0) {
        crusade = (20.0 < crusade + 2.0 * s.xa) ? 20.0 : crusade + 2.0 * s.xa;
        haste = tl->haste + crusade / 100.0;
      }
      s.xa = 0.0;
    }
    /* Chromatic Hourglass: Q = Crusader Strike A0GE */
    next_cs = inc_hourglass(sc, &s, s.last_w, next_cs, cooldown_of(6.0, haste, tl));
    double hit_at = FIGHT;
    for (int i = 0; i < s.nh; i++)
      if (s.h_next[i] < s.h_end[i]) hit_at = (s.h_next[i] < hit_at) ? s.h_next[i] : hit_at;
    double expire = FIGHT;
    for (int i = 0; i < s.nh; i++) if (i == 0 || s.h_end[i] < expire) expire = s.h_end[i];
    double moment = next_attack;
    if (next_cs < moment) moment = next_cs;
    if (next_hammer < moment) moment = next_hammer;
    double hj = hoj ? next_hoj : FIGHT;
    if (hj < moment) moment = hj;
    if (hit_at < moment) moment = hit_at;
    if (expire < moment) moment = expire;
    {
      double next_inc = (s.hits_on || s.hp_on) ? inc_next(&s, targets, &hit_j, &hit_k) : FIGHT;
      if (next_inc < FIGHT && next_inc <= moment) {
        if (s.hp_on) regen_adv(sc, &s, next_inc);
        inc_event(sc, &s, next_inc, hit_j, hit_k, targets);
        continue;
      }
    }
    if (moment >= FIGHT) break;
    s.tnow = moment;
    if (s.hp_on) regen_adv(sc, &s, moment);
    int any_due = 0;
    for (int i = 0; i < s.nh; i++) {
      s.due[i] = (s.h_next[i] <= moment && moment < s.h_end[i]) ? 1 : 0;
      if (s.due[i]) any_due = 1;
    }
    if (any_due && hit_at <= moment + 1e-9) {
      precover(&s, tl, moment);
      for (int i = 0; i < s.nh; i++) {
        if (!s.due[i]) continue;
        double w = s.h_w[i];
        pemit(sc, &s, N_HAMMER, (5.0 + 10.0 + 0.45 * tl->str), w, 1, tg, moment, 1.0, tl->mastery + mastery_bonus, 0, P_MAG, -1);
        if (TM(tl, (1u<<24)))  /* Judgement I0OS: a hit stuns (Colossal Sledgehammer) */
          for (int k = 0; k < sc->targets; k++) inc_stunned(sc, &s, k, moment, w * chance01(0.05 * s.lm), 0.0);
        damage_mana(&s, tl, tg);
        s.h_idx[i] += 1;
        s.h_next[i] = (s.h_idx[i] < olen) ? (s.h_start[i] + orbit[s.h_idx[i]]) : s.h_end[i];
        if (TM(tl, T_HMAS)) {
          double v = mastery_bonus + 2.0 * w * tg;
          mastery_bonus = (30.0 <= v) ? 30.0 : v;
        }
        if (hoj) {
          double v = next_hoj - 0.10 * w * tg;
          next_hoj = (moment >= v) ? moment : v;
        }
      }
      keep_hammers(&s, moment);
      continue;
    }
    if (fabs(moment - expire) <= 1e-9) { keep_hammers(&s, moment); continue; }
    if (moment == next_attack && next_attack < busy) { next_attack = busy; continue; }
    if (moment == next_attack) {
      precover(&s, tl, moment);
      double swing = 1.85 * ((tl->mask & S_GALA) ? 1.20 : 1.0);
      if (SP_RET) {
        double f = 1.0 - 0.03 * hammer_count(&s, moment);
        swing *= (0.2 >= f) ? 0.2 : f;
      }
      /* Bloodhowl: base cooldown x (1 - 0.30 x missing health) */
      if (sc->imask & I_BHOWL) swing *= 1.0 - (1.0 - hero_ratio(&s, moment)) * 0.30;
      ap_attack(&s.ap, moment, tl->crit);
      double sp0 = tl->aspd + ap_bonus(&s.ap, moment);
      if (sc->imask & I_BMASK) sp0 += 0.28 * bm_active(&s, moment);  /* Warlord's Battlemask +28% 6 s */
      double speed = ap_speed(sp0);
      if (zeal_charges > 0.0 && moment <= zeal_until) {
        double v = speed + 0.80 * ((zeal_charges < 1.0) ? zeal_charges : 1.0);
        speed = (4.0 <= v) ? 4.0 : v;
        zeal_charges = (zeal_charges > 1.0) ? zeal_charges - 1.0 : 0.0;
      }
      double interval = swing / (1.0 + speed);
      double mnow = tl->mastery + mastery_bonus;
      if (cs_until >= moment) {
        double raw = 90.0 + 30.0 + 2.75 * tl->str;
        if (SP_RET) raw *= 1.10 + 0.01 * mnow;
        if (tl->mask & S_JUDG) raw *= 1.0 + 0.05 * hammer_count(&s, moment);
        pemit(sc, &s, N_CS, raw, 1.0, 1, 1.0, moment, 1.0, mnow, 0, P_MAG, 0);
        damage_mana(&s, tl, 1.0);
        cs_until = -1.0;
        /* the Crusader Strike hit heals the Paladin 20 + 40 x rank + 4% max HP (own Healing Type) */
        if (s.hp_on) heal_ht(sc, &s, 20.0 + 40.0 + 0.04 * s.hp_max, 1);
        pal_heal_proc(tl, &s, moment, &next_cs, &next_hammer, &next_hoj);
        if (TM(tl, T_STORM)) {
          double storm = 20.0 + tl->str + tl->intel + mnow;
          if (!SP_RET) storm *= 0.5;
          pemit(sc, &s, N_STORM, storm, 1.0, 1, tg, moment, 1.0, mnow, 0, P_MAG, -1);
          damage_mana(&s, tl, tg);
        }
      }
      double white = 13.0 + 0.75 * tl->str + tl->damage;
      /* Blade of the Fallen Seraph: +1% max HP attack damage (and 1% max HP self-damage) */
      double araw = ((sc->imask & I_SERA) && s.direct) ? white + 0.01 * s.hp_max : white;
      double adealt = pemit(sc, &s, N_AUTO, araw, 1.0, 0, 1.0, moment, tl->attack_potency, mnow, 1, P_ATK, 0);
      if (s.direct) {
        attack_fx(sc, &s, moment, adealt, white);
        if (sc->imask & I_SERA) {
          if (s.hp_on) hp_add(&s, -0.01 * s.hp_max);
          taken_event(sc, &s, moment, 1.0, 0.0);
          if (s.hp_on) dinc_update(sc, &s);
        }
        /* Frost Orb chills the attacked dummy (4 s), Ice Cleaver's Ice Nova (18% x Luck) every dummy */
        if (sc->imask & I_FORB) { bsure(CH_ARGS(&s, 0), moment, 4.0); inc_ice(sc, &s, 0, moment, 1.0, 0); }
        if (sc->imask & I_ICLE) {
          double c = chance01(0.18 * s.lm);
          for (int t = 0; t < targets; t++) {
            if (c > 0.0) bmaybe(CH_ARGS(&s, t), moment, 4.0, c, c);
            inc_ice(sc, &s, t, moment, c, 0);
          }
        }
      }
      double gain = tl->attack_mana + tl->attack_mana_pct * tl->mana_max;
      if (tl->attack_mana_crit != 0.0) {
        double cc = (tl->crit < 100.0) ? tl->crit : 100.0;
        gain *= 1.0 + cc / 100.0;
      }
      double v = s.mana + gain;
      s.mana = (v < tl->mana_max) ? v : tl->mana_max;
      damage_mana(&s, tl, 1.0);
      fury_attacks += 1;
      if (!hoj && fury_attacks >= 3) {
        fury_attacks -= 3.0;
        pemit(sc, &s, N_FURY, 5.0 + 25.0 + 2.0 * tl->str, 1.0, 1, 1.0, moment, 1.0, mnow, 0, P_MAG, 0);
        damage_mana(&s, tl, 1.0);
        /* Righteousness I0OT: Righteous Fury heals the allies in 500 (the Paladin: 25 + 7% max HP + 7% max mana) */
        if (TM(tl, T_RIGHT)) {
          if (s.hp_on) heal_ht(sc, &s, 25.0 + 0.07 * s.hp_max + 0.07 * tl->mana_max, 1);
          pal_heal_proc(tl, &s, moment, &next_cs, &next_hammer, &next_hoj);
        }
      }
      if (tl->mask & S_ORB) {
        pemit(sc, &s, N_SPLASH, 20.0 + 0.35 * tl->str, 1.0, 0, tg, moment, 0.0, mnow, 0, P_PLAIN, -1);
        damage_mana(&s, tl, tg);
      }
      if (sulf) {
        if (s.armed) {
          s.armed = 0;
          /* direct path: STR + Potency Magical Type per dummy (PreDamage_Increase), spell crit, the pool */
          pemit(sc, &s, N_SULF, tl->str, 1.0, 1, tg, moment, s.direct ? 1.0 : 0.0, mnow, 0, P_MAG, -1);
          damage_mana(&s, tl, tg);
        }
        double echo = pemit(sc, &s, N_ECHO, 13.0 + 0.75 * tl->str + tl->damage, s.direct ? q.echo_ch : 1.0, 0, 1.0, moment, 0.0, mnow, 0, P_PLAIN, 0);
        if (s.direct) inc_echo(sc, &s, moment, sc->crit, 2.0 + sc->rating, echo * q.echo_ch);
      }
      if (TM(tl, T_CRUS) && crusade < 20) {
        crusade = (20 < crusade + 2) ? 20 : crusade + 2;
        haste = tl->haste + (double)crusade / 100.0;
      }
      next_attack = moment + interval;
      continue;
    }
    if (moment < busy) {
      if (moment == next_cs) next_cs = busy;
      else if (moment == next_hammer) next_hammer = busy;
      else if (moment == next_hoj) next_hoj = busy;
      else break;
      continue;
    }
    if (moment == next_cs) {
      if (!pay(&s, tl, 15.0, moment)) { next_cs = moment + 0.25; continue; }
      act(&s, moment, 0);
      if (s.direct) inc_cast(sc, &s, moment + CAST_POINT, 0);
      cast_heal(sc, &s, moment + CAST_POINT, 15.0);
      cs_until = moment + 4.0;
      if (sulf) s.armed = 1;
      if (zeal) { zeal_charges = 2; zeal_until = moment + 4.0; }
      busy = moment + CAST_POINT + CAST_BACKSWING + tl->cast_lock;
      next_cs = moment + cooldown_of(6.0, haste, tl);
      next_attack = (next_attack >= busy) ? next_attack : busy;
      continue;
    }
    if (moment == next_hammer) {
      if (!pay(&s, tl, 5.0, moment)) { next_hammer = moment + 0.25; continue; }
      act(&s, moment, 1);
      if (s.direct) inc_cast(sc, &s, moment + CAST_POINT, 1);
      cast_heal(sc, &s, moment + CAST_POINT, 5.0);
      double weights[2] = {1.0, toll};
      double starts[2] = {moment + CAST_POINT, moment + CAST_POINT + 0.5};
      for (int k = 0; k < 2; k++) {
        if (k == 1 && toll == 0.0) break;
        if (weights[k] <= 0.0) continue;
        if (s.nh >= MAXH) { *status = 2; return 0.0; }
        double first = (olen > 0) ? orbit[0] : hammer_duration;
        int i = s.nh++;
        s.h_start[i] = starts[k]; s.h_end[i] = starts[k] + hammer_duration; s.h_idx[i] = 0;
        s.h_next[i] = starts[k] + first; s.h_w[i] = weights[k];
      }
      if (sulf) s.armed = 1;
      if (zeal) { zeal_charges = 2; zeal_until = moment + 4.0; }
      busy = moment + CAST_POINT + CAST_BACKSWING + tl->cast_lock;
      next_hammer = moment + cooldown_of(4.5, haste, tl);
      next_attack = (next_attack >= busy) ? next_attack : busy;
      continue;
    }
    if (hoj && moment == next_hoj) {
      if (!pay(&s, tl, 0.0, moment)) { next_hoj = moment + 0.25; continue; }
      act(&s, moment, 2);
      if (s.direct) inc_cast(sc, &s, moment + CAST_POINT, 2);
      cast_heal(sc, &s, moment + CAST_POINT, 0.0);
      double raw = (60.0 + 1.75 * tl->str) * (1.0 + 0.01 * tl->intel);
      double mnow = tl->mastery + mastery_bonus;
      pemit(sc, &s, N_HOJ, raw, 1.0, 1, 1.0, moment, 1.0, mnow, 0, P_MAG, 0);
      if (tl->stun_hit != 0.0) pemit(sc, &s, N_STUN, tl->stun_hit, 1.0, 0, 1.0, moment, 0.0, mnow, 0, P_PHYS, 0);
      if (sulf) s.armed = 1;
      if (zeal) { zeal_charges = 2; zeal_until = moment + 4.0; }
      busy = moment + CAST_POINT + CAST_BACKSWING + tl->cast_lock;
      next_hoj = moment + cooldown_of(18.0, haste, tl);
      next_attack = (next_attack >= busy) ? next_attack : busy;
      continue;
    }
    break;
  }
  if (s.status) { *status = s.status; return 0.0; }
  inc_bv_flush(sc, &s, sc->str, 1);
  double total = 0.0;
  for (int i = 0; i < q.nord; i++) total += q.src[q.ord[i]];
#if REPORT
  precover(&s, tl, FIGHT);
  *ks = s; *kq = q;
#endif
  return total / FIGHT;
}

#define IDX(item, slots, leg, orb, amp) (((((long)(item) * 7 + (slots)) * 2 + (leg)) * 2 + (orb)) * 2 + (amp))

typedef struct {
  __global const long* dp0; __global const long* dp1; long count_without; long total;
  int npieces; __global const int* pkind; __global const int* pamp;
  __global const double* fold; __global const double* uniq; __global const ulong* pmask; __global const int* psrc;
  __global const double* pal; __global const double* base; __global const double* orbit; __global const int* olen;
  __global const double* negt; __global const ulong* pimask; __global const double* pinc;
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

/* paladin.stats_of(build) */
void sheet(Tab* T, Row* r, const int* chosen, uint tmask, uint gmask, const int* pts, int targets, int* group) {
  int first[6];
  double strength = T->base[1], agility = T->base[2], intel = T->base[0];
  double potency = 0.5 * (double)pts[7];
  double mastery = (double)pts[8];
  double damage = 0.0;
  double crit = (double)pts[6];
  double rating = 0.0, haste = 0.0, aspd = 0.0, magic_add = 0.0, phys_add = 0.0, mana_flat = 0.0;
  double armor_pen = 0.0, auto_pct = 1.0, attack_potency = 1.0;
  double luck = 0.01 * (double)pts[9];
  haste += 0.01 * (double)pts[3];
  aspd += 0.02 * (double)pts[4];
  damage += 2.0 * (double)pts[5] + LVL_DAMAGE;
  mana_flat += 20.0 * (double)pts[1] + LVL_MANA;
  ulong mask = 0;
  int n_core = 0, n_sulg = 0, sc = 0, sc65 = 0, has_shop = 0, has_drop = 0, nexec = 0;
  double health_flat = INC_ESC_HP(pts);
  inc_sheet_init(r); r->heal_power += INC_ESC_HEAL(pts); r->pet_sum = INC_ESC_PET(pts);
  for (int si = 0; si < 6; si++) {
    int p = chosen[si];
    if (p < 0) { first[si] = 0; continue; }  /* explicit pieces: empty slot */
    INC_COPY(r, T, p);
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
      if (u[11] != 0.0) sc = 1;
      if (u[12] != 0.0) sc65 = 1;
      if (u[10] > 0.0) { r->ex_thr[nexec] = u[9]; r->ex_pct[nexec] = u[10]; nexec++; }
      auto_pct += u[8];
      if (u[2] != 0.0) attack_potency = 2.0;
      mana_flat += f[10];
      for (int j = 0; j < 4; j++) luck += a[5 + j];
      for (int j = 0; j < 4; j++) health_flat += a[10 + j];
      INC_FOLD(r, T->pinc + (long)p * NINC);
    }
  }
  r->tmask = tmask; r->gmask = gmask; r->mask = mask; r->negt = T->negt;
  *group = (has_shop && has_drop) ? 3 : has_shop ? 1 : has_drop ? 2 : 0;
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
  double cast_lock = 0.0, regen_rate = 0.0, mp5 = 0.0, stun_hit = 0.0;
  double keep = 1.0, rflat = 0.0, rmast = 0.0, persec = 0.0, aflat = 0.0, apct = 0.0, dpct = 0.0;
  int acrit = 0;
  for (int si = 0; si < 6; si++) {
    if (!first[si]) continue;
    __global const double* u = T->uniq + (long)chosen[si] * NU;
    __global const double* a = T->pal + (long)chosen[si] * NPAL;
    cast_lock += u[1];
    stun_hit += a[9];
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
  double regen = stat * 0.80;
  if (TM(r, T_KNOW)) regen += 0.03 * intel * 0.80;
  r->str = strength; r->agi = agility; r->intel = intel; r->potency = potency; r->mastery = mastery; r->damage = damage;
  r->crit = crit; r->rating = rating; r->haste = haste; r->aspd = aspd;
  r->magic_add = magic_add; r->phys_add = phys_add; r->armor_pen = armor_pen;
  r->spell_mult = sc65 ? 1.65 : 1.50; r->auto_pct = auto_pct; r->attack_potency = attack_potency;
  r->cd_temp = cd_temp; r->flat_cdr = flat_cdr; r->luck = luck; r->mana_max = mana_max; r->mana_regen = regen;
  r->cast_lock = cast_lock; r->stun_hit = stun_hit;
  r->cast_refund = 1.0 - keep; r->cast_refund_flat = rflat; r->cast_refund_mastery = rmast;
  r->attack_mana = aflat; r->attack_mana_pct = apct; r->attack_mana_crit = acrit ? 1.0 : 0.0; r->damage_mana_pct = dpct;
  r->spell_crit = sc; r->nexec = nexec; r->targets = targets;
  r->glass = (GM(r, G_GLASS) || (mask & S_GLAS)) ? 1 : 0;
  /* incoming layer: H000 health 300 + 15 STR + item Health; armour 0.1 AGI + items (base armour not in the map
   * files: 0); Primalist Ring 0.4% Physical Type per point of HP regeneration (Strength hero) */
  r->hp = 300.0 + 15.0 * strength + health_flat;
  r->armor_hero = 0.1 * agility + r->item_armor;
  double regen_stat = inc_sheet_finish(r, r->hp);
  if (!INC_OFF && (r->imask & I_PRIM)) r->phys_add += 0.004 * regen_stat;
  r->pool_on = ((r->imask & (I_GIANT | I_CRIM | I_IGM | I_FURN | I_BLS)) || r->pool_flat != 0.0 || r->voodoo != 0.0) ? 1 : 0;
  r->direct = (!INC_OFF && (r->x_any || r->imask != 0 || r->im2 != 0.0 || r->pool_flat != 0.0 || r->voodoo != 0.0 || r->armor_pen != 0.0
               || (mask & (S_ORB | S_SULF | S_VOID | S_ICLV)) || GM(r, G_BV)
               /* Divine Toll's second hammer (25% x Luck): Potency only with that chance */
               || TM(r, T_TOLL) || (mask & S_BELL))) ? 1 : 0;
}

#if !REPORT
double row_value(Tab* T, long index, uint tmask, uint gmask, const int* pts, const int* tlpts, int targets,
                 int* status, int* group) {
  int chosen[6];
  if (unrank(T, index, chosen)) { *status = 1; *group = 0; return 0.0; }
  Row sc;
  sheet(T, &sc, chosen, tmask, gmask, pts, targets, group);
  int same = 1;
  for (int j = 0; j < NP; j++) if (pts[j] != tlpts[j]) { same = 0; break; }
  Row tl;
  if (same) tl = sc;
  else { int g2 = 0; sheet(T, &tl, chosen, tmask, gmask, tlpts, targets, &g2); }
  int dh = TM(&tl, T_DHAM) ? 1 : 0;
  return fight(&tl, &sc, T->orbit + dh * MAXO, T->olen[dh], status);
}
#endif

#define TAB_ARGS \
    __global const long* dp0, __global const long* dp1, const long count_without, const long total, \
    const int npieces, __global const int* pkind, __global const int* pamp, \
    __global const double* fold, __global const double* uniq, __global const ulong* pmask, __global const int* psrc, \
    __global const double* pal, __global const double* base, __global const double* orbit, __global const int* olen, \
    __global const double* negt, __global const ulong* pimask, __global const double* pinc

#define TAB_INIT \
  Tab T; T.dp0 = dp0; T.dp1 = dp1; T.count_without = count_without; T.total = total; \
  T.npieces = npieces; T.pkind = pkind; T.pamp = pamp; T.fold = fold; T.uniq = uniq; T.pmask = pmask; T.psrc = psrc; \
  T.pal = pal; T.base = base; T.orbit = orbit; T.olen = olen; T.negt = negt; T.pimask = pimask; T.pinc = pinc;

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
  double d = row_value(&T, start + gid, 0u, 0u, pts, pts, targets, &status, &group);
  out_dps[gid] = d; out_group[gid] = (uchar)group; out_status[gid] = (uchar)status;
}

__kernel void cls_rows(const int n, const int targets, __global const long* chunks, __global const uint* tmasks,
    __global const uint* gmasks, __global const int* points, __global const int* tlpoints, TAB_ARGS,
    __global double* out_dps, __global uchar* out_group, __global uchar* out_status)
{
  int gid = get_global_id(0);
  if (gid >= n) return;
  TAB_INIT
  int pts[NP], tlp[NP];
  for (int j = 0; j < NP; j++) { pts[j] = points[(long)gid * NP + j]; tlp[j] = tlpoints[(long)gid * NP + j]; }
  int status = 0, group = 0;
  double d = row_value(&T, chunks[gid], tmasks[gid], gmasks[gid], pts, tlp, targets, &status, &group);
  out_dps[gid] = d; out_group[gid] = (uchar)group; out_status[gid] = (uchar)status;
}
#endif

/* Explicit pieces (-1 = empty slot): the one-slot screen and any build outside the pool's 6-item ranks.
 * The fight and the score use the same points (no timeline cache replay). */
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
    int dh = TM(&r, T_DHAM) ? 1 : 0;
    d = fight(&r, &r, T.orbit + dh * MAXO, T.olen[dh], &status);
  }
  out_dps[gid] = d; out_group[gid] = (uchar)group; out_status[gid] = (uchar)status;
}
#else
#define NSTAT 24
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
  St ks; Sco kq; Row r;
  ks.nact = 0; ks.mana = 0.0; kq.nord = 0;
  if (!picks_ok(&T, picks, gid, chosen)) status = 1;
  else {
    sheet(&T, &r, chosen, tmasks[gid], gmasks[gid], pts, targets, &group);
    int dh = TM(&r, T_DHAM) ? 1 : 0;
    d = fight(&r, &r, T.orbit + dh * MAXO, T.olen[dh], &status, &ks, &kq);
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
    o[0] = r.str; o[1] = r.agi; o[2] = r.intel; o[3] = r.potency; o[4] = r.mastery; o[5] = r.damage; o[6] = r.crit;
    o[7] = r.rating; o[8] = r.haste; o[9] = r.aspd; o[10] = r.magic_add; o[11] = r.phys_add; o[12] = r.armor_pen;
    o[13] = r.cd_temp; o[14] = r.flat_cdr; o[15] = r.luck; o[16] = r.mana_max; o[17] = r.mana_regen;
    o[18] = r.auto_pct; o[19] = r.attack_potency; o[20] = r.spell_mult; o[21] = r.spell_crit ? 1.0 : 0.0;
    o[22] = (r.mask & S_GALA) ? 1.0 : 0.0; o[23] = r.cast_lock;
  }
}
#endif
"""
KERNEL = KERNEL.replace("#pragma OPENCL FP_CONTRACT OFF\n", "#pragma OPENCL FP_CONTRACT OFF\n" + AP.C, 1)
KERNEL = (KERNEL.replace("@INC_HEAD@", INC.INC_HEAD + "#define NINC %d\n" % INC.NINC + INC.spell_code("paladin"))
          .replace("@INC_ROW_FIELDS@", INC.INC_ROW_FIELDS).replace("@INC_ST_FIELDS@", INC.INC_ST_FIELDS)
          .replace("@INC_C1@", INC.INC_C1).replace("@INC_C2@", INC.INC_C2))

SPECIAL_BITS = {
    "I0BR": 0, "I07O": 1, "I0JO": 2, "I0QT": 3, "tlum": 4, "I0QX": 5, "I0R0": 6, "I0JA": 7,
    "I096": 8, "I03C": 9, "I00L": 10, "I00Y": 11, "I07P": 12, "I048": 13, "I0FW": 14, "I0AV": 15,
    "I0QN": 16, "I07Y": 17, "I055": 18,
}
TALENT_BITS = {
    "I09Y": 0, "I09R": 1, "I064": 2, "I04C": 3, "I01J": 4, "I0NG": 5, "I0G8": 6, "I0NC": 7,
    "I0ND": 8, "I0OT": 9,  # Part B: Infusion of Light (cooldowns on own heals), Righteousness (heal)
    # no effect on the fight
    "I069": 17, "I09L": 18, "I0I1": 19, "I09Z": 20, "I0OR": 21, "I0OQ": 22, "I0OU": 23,
    "I0OS": 24,
}
GLYPH_BITS = {"I0H3": 20, "I0EN": 17, "I0H4": 18, "I0HB": 19, "I0H5": 16, "I0AV": 0, "I0JA": 1, "I07B": 2, "I0EK": 3, "I0HC": 4, "I0OF": 5, "I0EJ": 6, "I0H0": 7, "I0GZ": 8,
              "I0H6": 9}
# glyphs that sunken_sim.paladin (stats_of, _mana_regen, the fight) never reads
NO_EFFECT = frozenset()
SPECS = {"retribution": 0, "protection": 1, "holy": 2}
NNEG = 32

# Part B (2026-12-08): the incoming layer and the direct path (per dummy armour / pool / procs), which every build
# with an incoming-layer item, a pool / Voodoo item, armour penetration, Fire Orb, Sulfuras, Voidseeker, Iron Cleaver
# or the Blood Violence glyph takes. Infusion of Light I0ND (cooldowns on the Paladin's own heals) is a map fix.
INCOMING_TALENTS = frozenset()
INCOMING_ITEMS = INC.INCOMING_ITEMS
MODEL_FIX_ITEMS = frozenset({"I07W", "I08P", "I06O", "I041", "I0DC", "ram1", "I0P2", "I0FF", "I0HH", "I09E", "I0HR",
                             "I06K", "I07U", "I0BR", "I07O", "I07Y", "I055", "I0NT", "I0QN", "lgdh", "I08J"})
MODEL_FIX_TALENTS = frozenset({"I0ND"})
MODEL_FIX_GLYPHS = frozenset({"I0H6"})
# Blessed Hammer orbit hit offsets (the removed paladin._orbit_hits: 9 s / 100 and Divine Hammer 12 s / 150),
# bit-exact float64
ORBIT = {
    (9.0, 100.0): (float.fromhex("0x1.70a3d70a3d70ap-3"), float.fromhex("0x1.9eb851eb851f1p+0"), float.fromhex("0x1.b5c28f5c28f4bp+1"), float.fromhex("0x1.599999999999ap+2"), float.fromhex("0x1.cccccccccccdep+2")),
    (12.0, 150.0): (float.fromhex("0x1.70a3d70a3d70ap-3"), float.fromhex("0x1.70a3d70a3d70fp+0"), float.fromhex("0x1.9eb851eb851ddp+1"), float.fromhex("0x1.4e147ae147ae0p+2"), float.fromhex("0x1.c147ae147ae24p+2"), float.fromhex("0x1.1a3d70a3d70a6p+3"), float.fromhex("0x1.5999999999984p+3")),
}

# Level-15 Paladin H000 (map 2.5.2c), moved from the removed sunken_sim.paladin model
LEVEL = 15
BASE_STR = int(25 + (LEVEL - 1) * 2.5)
BASE_AGI = int(10 + (LEVEL - 1) * 1.0)
BASE_INT = int(15 + (LEVEL - 1) * 1.5)
WHITE_BASE = 13.0


def level_stats(LEVEL: int) -> list:
    """[INT, STR, AGI] of the hero's sheet without items at a level."""
    BASE_STR = int(25 + (LEVEL - 1) * 2.5)
    BASE_AGI = int(10 + (LEVEL - 1) * 1.0)
    BASE_INT = int(15 + (LEVEL - 1) * 1.5)
    return [float(BASE_INT), float(BASE_STR), float(BASE_AGI)]


SWING = 1.85
BASE_MANA = 120.0
HERO_CLASS = "Paladin"
TALENT_NAMES = {
    "I0OT": "Righteousness", "I09Y": "Divine Toll", "I09R": "Divine Knowledge", "I069": "Holy Avenger",
    "I064": "Divine Hammer", "I04C": "Divine Storm", "I09L": "Beacon of Light", "I01J": "Zeal",
    "I0NG": "Hammer of Justice", "I0I1": "Guarded by the Light", "I09Z": "Barrier of Faith", "I0OR": "Holy Aura",
    "I0OQ": "Sacred Touch", "I0G8": "Hammer Mastery", "I0OU": "Redemption", "I0OS": "Judgement", "I0NC": "Crusade",
    "I0ND": "Infusion of Light",
}


def paladin_tables(space, items, sources) -> dict:
    """class_cl.character_tables plus the paladin-only per-piece columns and the hammer orbits."""

    from sunken_sim import shadow
    from sunken_sim.stacking import stack_fields

    if shadow.LEVEL != LEVEL or (shadow.CAST_POINT, shadow.CAST_BACKSWING) != (0.15, 0.30):
        raise ValueError("kernel constants assume the level-15 paladin and cast 0.15 + 0.30")
    t = C.character_tables(space, items, sources, SPECIAL_BITS, TALENT_BITS, GLYPH_BITS, NO_EFFECT,
                           level_stats(C.hero_level()), "Paladin")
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
        pal[i] = [
            shadow.MAGICAL_ADDS.get(code, 0.0),
            shadow.PHYSICAL_ADDS.get(code, 0.0),
            item.source_pct / 100.0,
            item.damage_pct / 100.0 - item.source_pct / 100.0,
            1.0 if (code in shadow.MAGICAL_ADDS or code in shadow.PHYSICAL_ADDS) else 0.0,
            *C.pad(lucks, 0.0, "luck", code),
            float(getattr(item, "stun_hit_damage", 0.0) or 0.0),
            *C.pad(C.health_lines(item.tip), 0.0, "health", code),
        ]
    orbit = np.zeros((2, MAXO), dtype=np.float64)
    olen = np.zeros(2, dtype=np.int32)
    for k, key in enumerate(((9.0, 100.0), (12.0, 150.0))):
        hits = ORBIT[key]
        if len(hits) > MAXO:
            raise ValueError("hammer orbit longer than the kernel table")
        orbit[k, : len(hits)] = hits
        olen[k] = len(hits)
    t["fold"] = np.ascontiguousarray(fold.reshape(-1))
    t["pal"] = np.ascontiguousarray(pal.reshape(-1))
    t["orbit"] = np.ascontiguousarray(orbit.reshape(-1))
    t["olen"] = olen
    # negative armour (armour penetration above the dummy's 15): the Python value itself
    t["negt"] = np.asarray([shadow.armor_taken(float(-k)) for k in range(1, NNEG + 1)], dtype=np.float64)
    t.update(INC.inc_tables(space, items))
    return t


class PaladinCL(C.ExactCL):
    hero = "paladin"
    PYTHON = False  # sunken_sim.paladin fight model removed 2026-12-08: fixtures + report mode
    KERNEL = KERNEL
    SPECS = SPECS
    TALENT_BITS = TALENT_BITS
    TALENT_NAMES = TALENT_NAMES
    GLYPH_BITS = GLYPH_BITS
    NO_EFFECT = NO_EFFECT
    KEY_FREE = ()  # no timeline cache: every ESC trial is its own fight
    SOURCE_NAMES = ("Blessed Hammer", "Crusader Strike", "Divine Storm", "Автоатака", "Righteous Fury", "Всплеск огня",
                    "Sulfuras", "Sulfuras (удар)", "Hammer of Justice", "Stun",
                    "Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard", "Bloodlord's Regalia",
                    "Ice Cleaver", "Dark Ranger's Longbow", "Saberclaws", "Glyph of Blood Violence", "Sigil of Al'ar",
                    "Black Raven", "Signet of the Swarm", "Signet of the Swarm (DISEASE)", "Crown of the Scourgelord",
                    "Sinister Deathblade", "Dinokeeper's Warmace", "Shugi's Swimsuit") + INC.EX_SOURCES
    ACTION_NAMES = ("Crusader Strike", "Blessed Hammer", "Hammer of Justice")
    STAT_KEYS = ("str", "agi", "int", "potency", "mastery", "damage", "crit", "rating", "haste", "attack_speed",
                 "magic_add", "phys_add", "armor_pen", "cd_temp", "flat_cdr", "luck", "mana_max", "mana_regen",
                 "auto_pct", "attack_potency", "spell_mult", "spell_crit", "galactic", "cast_stun_lock")
    BOOL_STATS = ()  # paladin.stats_of keeps 1.0 / 0.0
    NSRC, MAXA = 34, 160
    TABLE_KEYS = ("dp0", "dp1", "count_without", "total", "npieces", "pkind", "pamp", "fold", "uniq", "pmask", "psrc",
                  "pal", "base", "orbit", "olen", "negt", "pimask", "pinc")
    SCALARS = {"count_without": np.int64, "total": np.int64, "npieces": np.int32}

    @staticmethod
    def module():
        raise RuntimeError("paladin: the Python fight model was removed (2026-12-08)")

    def tables(self, space, items, sources):
        return paladin_tables(space, items, sources)

    def timeline_key(self, build):
        # no timeline cache left: the health / healing points the removed key skipped never reached the fight
        from dataclasses import fields

        return tuple((f.name, getattr(build, f.name)) for f in fields(build) if f.name.endswith("_points"))


oracle = C.oracle
parity = C.parity
parity_full = C.parity_full
random_builds = C.random_builds
self_check = C.self_check
