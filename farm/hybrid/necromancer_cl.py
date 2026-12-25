"""Exact float64 OpenCL kernel for Necromancer fights (Bone, Blood, Essence).

One work-item scores one fight: unrank the six items (or take explicit pieces), fold the sheet like the
removed ``sunken_sim.necromancer.stats_of`` (intellect primary, Pet Damage, summon crit, Final Service
health) and run every policy of the removed ``necromancer.simulate`` (Transfusion on / off x Raise Dead on /
off; Essence only with Raise Dead), keeping the best, with Ledger sums in insertion order.
Skeletons are a list in spawn order (the weighted Skeletal Archer carries its weight), the
event queue pops the smallest (time, seq). The Python closures that call each other
(hit -> Corpse Explosion passive -> hit) are split into a no-passive copy used inside an
explosion, where ``guard_ce`` makes the passive a no-op; Serration is a loop of three levels.
Battle Frenzy / Silent Messenger: farm.hybrid.attack_procs_cl.

The Python model had no timeline cache, so every row is its own fight. Report mode (-DREPORT=1) keeps the
best policy's sources in Ledger order, casts, mana left and the stat sheet. Negative armour: the host's
shadow.armor_taken table. Rows with more than MAXT targets or a queue / skeleton / tombstone overflow return a
non-zero status (no Python fallback: the model was removed 2026-12-07, frozen fights in
farm/hybrid/fixtures/necromancer.json). Host side: farm.hybrid.class_cl.
"""

from __future__ import annotations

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
/* REPORT 1: the report kernel also keeps the best policy's final state (sources in Ledger order, casts, mana) */
#ifndef REPORT
#define REPORT 0
#endif
#define MAXA 160
#ifndef LEVEL
#define LEVEL 15.0  /* the build option of farm.hybrid.class_cl.level_opts */
#endif
#define CLS_INT_HERO 1   /* the model heal is the Necromancer's own (Intelligence hero) */
#define CLS_AGI_HERO 0
#define CLS_SUMMONS 1    /* skeletons: Dinokeeper's Warmace, Shugi's Swimsuit */
#define CLS_SUMMON_SRC (1UL<<6 | 1UL<<7 | 1UL<<8 | 1UL<<9 | 1UL<<10 | 1UL<<11 | 1UL<<12 | 1UL<<13 | 1UL<<14 | 1UL<<34 | 1UL<<35)  /* the summons' ledger ids (Dinokeeper's Rod) */
@INC_HEAD@
#define CLS_OWN_GLOBE 1
/* INC_OFF 1 (tests only): no incoming hits and no hero health, as before 2026-12-08 */
#ifndef INC_OFF
#define INC_OFF 0
#endif
#define BS 8
/* spec: 0 bone, 1 blood, 2 essence */
#ifndef SPEC
#define SPEC 0
#endif
#define SP_BONE (SPEC == 0)
#define SP_BLOOD (SPEC == 1)
#define SP_ESS (SPEC == 2)

#define FIGHT 30.0
#define CAST_POINT 0.15
#define CAST_BACKSWING 0.30
#define MAXE 6
#define NF 15
#define NU 48
#define NP 11
#define NPAL 14
#define NNEG 32  /* shadow.armor_taken(-k), k = 1..NNEG, filled by the host */
#define NSRC 43
#define NOT_PLAYED 200
#ifndef MAXT
#define MAXT 10  /* class_cl.target_opts: 8 unless the fight has more targets */
#endif
#define MAXQ 16
#define MAXS 64
#define MAXB 8
#define RANK 1.0
#define FAR 300.0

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
#define S_SILM (1UL<<14)
#define S_BFURY (1UL<<15)
#define S_MOTW (1UL<<16)
#define S_THORN (1UL<<17)
#define S_TOMBX (1UL<<18)
#define S_GLOBX (1UL<<19)
#define S_SCYP (1UL<<20)
#define S_CECD (1UL<<21)
#define S_CETK (1UL<<22)
#define S_VOID (1UL<<23)  /* Voidseeker Hood I07Y: Magical Type, 2 more penetration */
#define S_ICLV (1UL<<24)  /* Iron Cleaver I055: Physical Type and attacks, 3 more penetration */

#define T_BBOMB (1u<<0)
#define T_SWIFT (1u<<1)
#define T_SANG (1u<<2)
#define T_GRAVE (1u<<3)
#define T_ARCHER (1u<<4)
#define T_EFB (1u<<5)
#define T_SERR (1u<<6)
#define T_REAPER (1u<<7)
#define T_EXSW (1u<<8)
#define T_BREAP (1u<<9)
#define T_HOUR (1u<<10)
#define T_LFD (1u<<11)
#define T_BSAC (1u<<12)
#define T_CALL (1u<<13)
#define T_DARK (1u<<14)
#define T_BLOODY (1u<<15)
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
#define G_BFURY (1u<<9)
#define G_BV (1u<<10)  /* Glyph of Blood Violence I0H6 */

#define TM(r, x) (TALENTS && ((r)->tmask & (x)))
#define GM(r, x) (TALENTS && ((r)->gmask & (x)))

/* Ledger: only Автоатака is seeded; every other source in order of first write */
#define N_AUTO 0
#define N_CEP 1
#define N_GSP 2
#define N_GS 3
#define N_BLOODY 4
#define N_CE 5
#define N_TOMB 6
#define N_SKEL 7
#define N_ARCH 8
#define N_ASSA 9
#define N_EXEC 10
#define N_MAGE 11
#define N_ECHOX 12
#define N_SERR 13
#define N_BBOMB 14
#define N_TEETH 15
#define N_FIRE 16
#define N_SPLASH N_FIRE
#define N_SULF 17
#define N_ECHO 18
/* incoming-hit and item sources (farm/hybrid/incoming_cl.py) */
#define N_REFL 19
#define N_SUNS 20
#define N_SOD 21
#define N_EVADE 22
#define N_BLOOD 23
#define N_ICE 24
#define N_LBOW 25    /* Dark Ranger's Longbow arrows */
#define N_SABER 26   /* Saberclaws I06K dummy */
#define N_BV 27      /* Glyph of Blood Violence I0H6 */
#define N_SIGIL 28   /* Sigil of Al'ar I09E */
#define N_RAVEN 29   /* Black Raven I0HR */
#define N_SWARM 30   /* Signet of the Swarm I07W periodic */
#define N_SWARMD 31  /* Signet of the Swarm DISEASE proc */
#define N_SCOURGE 32 /* Crown of the Scourgelord I041 */
#define N_DBLADE 33  /* Sinister Deathblade ram1 */
#define N_DINO 34    /* Dinokeeper's Warmace I0P2 */
#define N_SWIM 35    /* Shugi's Swimsuit I0FF */

/* armour kinds of the hero's damage (ArmorDamage_Increase): item penetration only on attacks (ATTACK_TYPE not Spells:
 * the auto attack (MAGIC), Teeth (PIERCE), the Executor echo (MAGIC)); spells are ATTACK_TYPE_NORMAL (Spells) */
#define P_PLAIN 0   /* untyped, ENHANCED */
#define P_MAG 1     /* Magical Type spells: Voidseeker */
#define P_ATK 2     /* attacks: item penetration (+ Iron Cleaver) */
#define P_PHYS 3    /* Physical Type spells: Iron Cleaver */

/* skeleton kinds */
#define U_WARRIOR 0
#define U_ARCHER 1
#define U_ASSASSIN 2
#define U_EXECUTOR 3
#define U_MAGE 4

/* events */
#define E_RD 0
#define E_GS 1
#define E_CE 2

/* keys */
#define K_GS 0
#define K_CE 1
#define K_TOMB 2
#define K_TRANS 3
#define K_TEETH 4

typedef struct {
  double str, agi, intel, potency, mastery, damage, crit, rating, haste, aspd;
  double magic_add, phys_add, armor_pen, spell_mult, auto_pct, attack_potency, cd_temp, flat_cdr;
  double luck, mana_max, mana_regen, cast_lock, hp, pet_damage, summon_crit, summon_rating;
  double cast_refund, cast_refund_flat, cast_refund_mastery, attack_mana, attack_mana_pct, attack_mana_crit, damage_mana_pct;
  double ex_thr[MAXE], ex_pct[MAXE];
  __global const double* negt;
  int nexec, targets, glass, spell_crit, pool_on, direct;
  uint tmask, gmask;
  ulong mask;
@INC_ROW_FIELDS@
  int only;  /* play this policy alone (class_cl.ExactCL.bare), -1 = all */
} Row;

typedef struct {
  double src[NSRC]; int ord[NSRC]; int nord; ulong seen;
  double q_w[MAXQ]; uint q_s[MAXQ]; uchar q_k[MAXQ]; int qn; uint seq;
  double k_next[MAXS], k_end[MAXS], k_pen[MAXS], k_spec[MAXS], k_w[MAXS]; uchar k_kind[MAXS]; int kn;
  double tombs[MAXB]; int tn;
  double nxt[5], full_cd[5];
  double mana, mana_time, hp, last_gs, swift_until, globe_until, tomb_timer;
  double hero_taken, summon_taken, pen_taken, intel_i, mastery_i;
  int teeth_lvl, rd_ticks, guard_ce, armed, status, targets, use_raise;
  AP ap;
#if REPORT
  double act_t[MAXA]; int act_id[MAXA]; int nact;
#endif
  /* Part B (2026-12-08): the direct path (per dummy armour / pool / procs), the incoming layer */
  double lm; int direct;
  double tk[4], tk2[4], tk4[4], sk[2], sk2[2], sk4[2];
  double ch_e[MAXT][BS + 1], ch_m[MAXT][BS + 1]; int ch_n[MAXT]; double ch_t[MAXT], ch_lo[MAXT];  /* Chill */
  double br_sum, br_next;  /* Blood Reaper: 3% of the hero's magical damage, healed every 1 s */
@INC_ST_FIELDS@
} St;

/* actions: Grim Scythe, Corpse Explosion, Tombstone, Transfusion, Teeth (host ACTION_NAMES, ids = K_*) */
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

/* max(0.0, min(1.0, v)) */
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

/* shadow.armor_taken: the host's table for whole negative armour, the formula otherwise */
double armor_mult(const Row* r, double a) {
  if (a > 0.0) return 1.0 - (a * 0.04) / (1.0 + 0.04 * a);
  if (a == 0.0) return 1.0;
  if (a == (double)(long)a && -a <= (double)NNEG) return r->negt[(int)(-a) - 1];
  return 2.0 - pow(1.0 - 0.04, -a);
}

void recover(const Row* r, St* s, double now) {
  if (now > s->mana_time && s->mana < r->mana_max) {
    double v = s->mana + r->mana_regen * (now - s->mana_time);
    s->mana = (v < r->mana_max) ? v : r->mana_max;
  }
  s->mana_time = now;
}

void gain_mana(const Row* r, St* s, double amount) {
  double v = s->mana + amount;
  s->mana = (v < r->mana_max) ? v : r->mana_max;
}

int pay(const Row* r, St* s, double cost, double now, int refund) {
  recover(r, s, now);
  if (s->mana < cost) return 0;
  s->mana -= cost;
  if (refund) gain_mana(r, s, cost * r->cast_refund + r->cast_refund_flat + r->cast_refund_mastery * r->mastery);
  return 1;
}

void note_damage_mana(const Row* r, St* s, double count) {
  if (r->damage_mana_pct != 0.0) gain_mana(r, s, r->damage_mana_pct * r->mana_max * count);
}

double attack_mana_gain(const Row* r) {
  double gain = r->attack_mana + r->attack_mana_pct * r->mana_max;
  if (r->attack_mana_crit != 0.0) {
    double c = (100.0 < r->crit) ? 100.0 : r->crit;
    gain *= 1.0 + c / 100.0;
  }
  return gain;
}

void lose_hp(St* s, double amount) {
  double v = s->hp - amount;
  s->hp = (v > 1.0) ? v : 1.0;
}

void heal(const Row* r, St* s, double amount) {
  double v = s->hp + amount;
  s->hp = (v < r->hp) ? v : r->hp;
}

#define CLS_ON_CODE 1
#define CLS_ECHO_DMG(r, s, t, when, w, hit) ce_proc(r, s, w, when)
void ce_proc(const Row* r, St* s, double count, double now);
@INC_C1@
/* defined after the class hooks (INC_C2) */
void attack_heal(const Row* r, St* s, double now, double dealt);
void taken_event(const Row* r, St* s, double now, double m, double axe);
void inc_ice(const Row* r, St* s, int t, double now, double w, int freeze);

/* the Necromancer's health: the incoming layer's when it runs, else the old self-damage / heal track */
double nhp_ratio(const Row* r, const St* s) { return s->hp_on ? s->hp_health / s->hp_max : s->hp / r->hp; }
/* a damage instance of negm_0344 on the hero: frac of current health (Corpse Explosion, Teeth) */
void self_cost(const Row* r, St* s, double frac, double now) {
  if (s->hp_on) {
    hp_add(s, -frac * s->hp_health);
    taken_event(r, s, now, 1.0, 0.0);
    dinc_update(r, s);
  } else {
    lose_hp(s, frac * s->hp);
    if (s->hits_on) taken_event(r, s, now, 1.0, 0.0);
  }
}
/* own Healing Type heal (Transfusion globe, Teeth, Blood Reaper), count heals */
void nheal(const Row* r, St* s, double amount, double count) {
  if (s->hp_on) heal_mod(r, s, amount, count, 1, 1, 1);
  else heal(r, s, amount * count);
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

/* Ancient Voodoo Doll: the debuffs on dummy t the kernel tracks (Chill from items) */
double cls_buffs(const Row* r, St* s, int t, double now) {
  return ((r->imask & (I_FORB | I_ICLE)) || INC2(r, I2_COLD)) ? CH_MASS(s, t, now) : 0.0;
}
/* the DamageIncrease pool of dummy t (the incoming layer's entries; Giantsbane reads the real armour 15) */
double pool_m(const Row* r, St* s, int t, double now) {
  if (!r->pool_on) return 1.0;
  return pool_of(r, s, t, now, 15.0);
}
/* the armour factor of the hero's damage kind k on dummy t: Apocalypse's faerie fires mix armour 13 / 11 in */
double tkt_a(const Row* r, const St* s, int k, int t, double now) {
  if (!(r->imask & I_APOC)) return s->tk[k];
  double w2, w4;
  inc_apoc_w(r, s, t, now, &w2, &w4);
  return (1.0 - w2 - w4) * s->tk[k] + w2 * s->tk2[k] + w4 * s->tk4[k];
}
double tkt(const Row* r, const St* s, int k, int t, double now) { return inc_arm(r, t, tkt_a(r, s, k, t, now)); }
/* summons: armour 15, the Bone skeleton share with A042 (8 penetration); no items */
double skt_a(const Row* r, const St* s, double pen_share, int t, double now) {
  double a = pen_share * s->pen_taken + (1.0 - pen_share) * s->summon_taken;
  if (!(r->imask & I_APOC)) return a;
  double w2, w4;
  inc_apoc_w(r, s, t, now, &w2, &w4);
  double b = pen_share * s->sk2[1] + (1.0 - pen_share) * s->sk2[0];
  double c = pen_share * s->sk4[1] + (1.0 - pen_share) * s->sk4[0];
  return (1.0 - w2 - w4) * a + w2 * b + w4 * c;
}
double skt(const Row* r, const St* s, double pen_share, int t, double now) { return inc_arm(r, t, skt_a(r, s, pen_share, t, now)); }
int summons_up(const St* s, double now) {
  for (int i = 0; i < s->kn; i++) if (s->k_end[i] > now) return 1;
  return 0;
}

void push(St* s, double when, int kind) {
  s->seq += 1u;
  if (s->qn >= MAXQ) { if (!s->status) s->status = 5; return; }
  int i = s->qn++;
  s->q_w[i] = when; s->q_s[i] = s->seq; s->q_k[i] = (uchar)kind;
}

double typed(const Row* r, int magical, double now) {
  double bonus = 1.0 + (magical ? r->magic_add : r->phys_add);
  if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(now);
  if (magical && (r->mask & S_TLUM)) bonus += 0.05 + 0.005 * r->mastery;
  if (r->glass) bonus *= 1.15;
  return bonus;
}

/* Blood Sacrifice I057: +0.5% max HP per instance (x1.25 magical) while HP > 25% */
double sacrifice(const Row* r, St* s, int magical, double count, double now) {
  if (!TM(r, T_BSAC)) return 0.0;
  if (s->hp_on) {
    /* the necro takes it from negm_0344 (a damage instance taken per hit) */
    if (s->hp_health <= 0.25 * s->hp_max) return 0.0;
    hp_add(s, -0.005 * s->hp_max * count);
    taken_event(r, s, now, count, 0.0);
    dinc_update(r, s);
    return 0.005 * s->hp_max * (magical ? 1.25 : 1.0);
  }
  if (s->hp <= 0.25 * r->hp) return 0.0;
  lose_hp(s, 0.005 * r->hp * count);
  return 0.005 * r->hp * (magical ? 1.25 : 1.0);
}

double dcs(const Row* r, const St* s) { return 14.0 + 0.75 * s->intel_i + r->damage; }

double explosion_raw(const Row* r, const St* s) {
  double value = 20.0 * RANK + 0.35 * s->intel_i + 0.01 * r->hp;
  if (SP_BLOOD) value *= 1.10 + 0.005 * s->mastery_i;
  return value;
}

/* hero_hit without the Corpse Explosion passive (the caller adds it, or is inside an explosion) */
/* tsel: the dummy hit (>= 0) or -1: count spread evenly over every dummy (AoE). pk: armour kind (P_*). */
double hero_core(const Row* r, St* s, int name, double raw, double now, int magical, int attack, double count,
                 double potency_scale, int pk, int tsel) {
  /* an attack has no damage type: Glass Cannon only (INC_OFF: the magic attack counted as Magical Type) */
  const int plain = attack && !INC_OFF;
  if (plain) magical = 0;
  double amount = raw + r->potency * potency_scale;
  amount += sacrifice(r, s, magical, count, now);
  amount *= plain ? (r->glass ? 1.15 : 1.0) : typed(r, magical, now);
  if (TM(r, T_BREAP)) amount *= 0.88;
  if (attack) amount *= crit_factor(r->crit, 2.0 + r->rating) * (1.0 + atk_inc(r, s, now));
  else if (r->spell_crit) amount *= crit_factor(r->crit, r->spell_mult + r->rating);
  double ex = exec_factor(r, now);
  if (!s->direct) {
    double dealt = amount * s->hero_taken * ex;
    add_src(s, name, dealt * count);
    note_damage_mana(r, s, count);
    return dealt;
  }
  /* direct path: per dummy armour kind, DamageIncrease pool, Progenitor Mallet (typed: x 0.5), per-damage procs */
  int lo = (tsel >= 0) ? tsel : 0, hi = (tsel >= 0) ? tsel + 1 : s->targets;
  double c = (tsel >= 0) ? count : count / (double)s->targets;
  double sum = 0.0;
  for (int t = lo; t < hi; t++) {
    double d = amount * INC_MALLET(r, 0) * tkt(r, s, pk, t, now) * pool_m(r, s, t, now) * ex;
    sum += d * c;
    if (!plain) inc_apoc(r, s, t, now, magical ? 1 : 0, c);
    inc_bv(s, t, now, c);
    if (s->hp_on) inc_dealt(r, s, now, d, c);
  }
  add_src(s, name, sum);
  if (magical && TM(r, T_BREAP)) s->br_sum += 0.03 * sum;  /* Blood Reaper: OnDamage_Heroes, the hero's magical damage */
  note_damage_mana(r, s, count);
  return (count > 0.0) ? sum / count : 0.0;
}

/* one summon_hit level without the passive and without Serration */
double summon_core(const Row* r, St* s, int name, double raw, double now, int magical, int attack, double count,
                   double crit_bonus, double pen_share, int tsel) {
  double amount = raw * inc_hive(r, s, now) + r->potency * ((attack && !INC_OFF) ? r->attack_potency : 1.0) + sacrifice(r, s, magical, count, now);
  amount *= 1.0 + r->pet_damage + inc_pet_bonus(r, s);
  if (!INC_OFF && r->glass) amount *= 1.15;  /* Glass Cannon: all damage of the player */
  if (attack) amount *= crit_factor(r->summon_crit + crit_bonus, 2.0 + r->summon_rating);
  if (!s->direct) {
    double taken = pen_share * s->pen_taken + (1.0 - pen_share) * s->summon_taken;
    double dealt = amount * taken * exec_factor(r, now);
    add_src(s, name, dealt * count);
    return dealt;
  }
  /* summons: no item penetration; the owner-read pool entries, Mark of the Wild, Rexxar; Progenitor Mallet x 0.5 */
  amount *= 1.0 + inc_summon_pool(r, s, 15.0, attack);
  double ex = exec_factor(r, now);
  int lo = (tsel >= 0) ? tsel : 0, hi = (tsel >= 0) ? tsel + 1 : s->targets;
  double c = (tsel >= 0) ? count : count / (double)s->targets;
  double sum = 0.0;
  for (int t = lo; t < hi; t++) {
    double d = amount * INC_MALLET(r, 0) * inc_x_smul(r, attack) * skt(r, s, pen_share, t, now) * ex;
    sum += d * c;
    inc_bv_summon(s, t, now, c);
    if (attack) inc_swim(r, s, t, now, c);
    if (s->hp_on) inc_dealt(r, s, now, d, c);
  }
  recover(r, s, now);
  inc_skyfeather(r, s, sum);
  add_src(s, name, sum);
  return (count > 0.0) ? sum / count : 0.0;
}

/* summon_hit inside an explosion (guard_ce: no passive), Serration levels 1..3 */
double summon_nce(const Row* r, St* s, int name, double raw, double now, int magical, int attack, double count,
                  double crit_bonus, double pen_share, int tsel) {
  double dealt = summon_core(r, s, name, raw, now, magical, attack, count, crit_bonus, pen_share, tsel);
  if (TM(r, T_SERR)) {
    double c = count;
    for (int depth = 0; depth < 3; depth++) {
      c = chance01(0.05 * (1.0 + r->luck)) * c;
      summon_core(r, s, N_SERR, 15.0 * RANK + 0.75 * dcs(r, s), now, 0, 0, c, 0.0, 0.0, tsel);
    }
  }
  return dealt;
}

/* One Corpse Explosion passive (AoE, magical) by the Necromancer (summon = 0) or a summon */
void explode(const Row* r, St* s, double now, int summon, double weight, int name) {
  if (weight <= 0.0) return;
  int was = s->guard_ce;
  s->guard_ce = 1;
  if (!summon) hero_core(r, s, name, explosion_raw(r, s), now, 1, 0, (double)s->targets * weight, 1.0, P_MAG, -1);
  else summon_nce(r, s, name, explosion_raw(r, s), now, 1, 0, (double)s->targets * weight, 0.0, 0.0, -1);
  s->guard_ce = was;
}

/* Corpse Explosion passive: 1.5% (3% Blood) x luck per owner damage instance */
void ce_proc(const Row* r, St* s, double count, double now) {
  if (s->guard_ce || count <= 0.0) return;
  double chance = chance01((SP_BLOOD ? 3.0 : 1.5) / 100.0 * (1.0 + r->luck));
  explode(r, s, now, 0, chance * count, N_CEP);
}

double hero_hit(const Row* r, St* s, int name, double raw, double now, int magical, int attack, double count,
                double potency_scale, int pk, int tsel) {
  double dealt = hero_core(r, s, name, raw, now, magical, attack, count, potency_scale, pk, tsel);
  ce_proc(r, s, count, now);
  return dealt;
}

double summon_hit(const Row* r, St* s, int name, double raw, double now, int magical, int attack, double count,
                  double crit_bonus, double pen_share, int tsel) {
  double dealt = summon_core(r, s, name, raw, now, magical, attack, count, crit_bonus, pen_share, tsel);
  ce_proc(r, s, count, now);
  if (TM(r, T_SERR)) {
    double c = count;
    for (int depth = 0; depth < 3; depth++) {
      c = chance01(0.05 * (1.0 + r->luck)) * c;
      summon_core(r, s, N_SERR, 15.0 * RANK + 0.75 * dcs(r, s), now, 0, 0, c, 0.0, 0.0, tsel);
      ce_proc(r, s, c, now);
    }
  }
  return dealt;
}

/* Grim Scythe passive on Necromancer attack damage (magical, per target) */
void gs_passive(const Row* r, St* s, double count, double now, int tsel) {
  double raw = 10.0 + 10.0 * RANK + 0.55 * s->intel_i;
  recover(r, s, now);
  if (TM(r, T_REAPER) && s->mana > 0.20 * r->mana_max) {
    raw += 0.02 * r->mana_max;
    double v = s->mana - 0.002 * r->mana_max * count;
    s->mana = (v > 0.0) ? v : 0.0;
  }
  if (SP_ESS) raw *= 1.10 + 0.01 * s->mastery_i;
  if (TM(r, T_EXSW)) raw *= 1.10;
  s->last_gs = raw;
  hero_hit(r, s, N_GSP, raw, now, 1, 0, count, 1.0, P_MAG, tsel);
  /* Blood Reaper I05T: each passive heals the allies in 500 (the hero: 10 + 10 x rank + 1% max HP + 3% max mana) */
  if (TM(r, T_BREAP) && s->hp_on) nheal(r, s, 10.0 + 10.0 * RANK + 0.01 * s->hp_max + 0.03 * r->mana_max, count);
}

void cls_on_code(const Row* r, St* s, int t, double when, double own, double echo, double stab, double crit, double dealt) {
  (void)own; (void)crit; (void)dealt;
  /* the Grim Scythe passive on the echo and the stab */
  if (echo + stab > 0.0) gs_passive(r, s, echo + stab, when, t);
  note_damage_mana(r, s, echo);
}

/* item_dmg of the incoming layer: a damage instance of the Necromancer's player per count on dummy t (Potency per
 * instance, Blood Sacrifice; magical 1: Magical Type, spell crit, Voidseeker; 2: Physical Type, Iron Cleaver; else
 * untyped: Glass Cannon), Blood Reaper x 0.88 on the hero's own, the pool, Progenitor Mallet; the Corpse Explosion
 * passive on non-DISEASE damage */
void item_dmg(const Row* r, St* s, int name, double raw, int t, double when, int magical_type, double count) {
  const int na = s->noarm;  /* DAMAGE_TYPE_MAGIC: no armour */
  s->noarm = 0;
  if (count <= 0.0 || when >= FIGHT) return;
  int disease = (name == N_BV || name == N_SIGIL || name == N_SWARMD || name == N_SCOURGE || name == N_DBLADE);
  double amount = raw / count + r->potency + sacrifice(r, s, magical_type == 1, count, when);
  if (magical_type) {
    amount *= typed(r, magical_type == 1, when);
    if (r->spell_crit) amount *= crit_factor(r->crit, r->spell_mult + r->rating);
  } else if (r->glass) amount *= 1.15;
  if (TM(r, T_BREAP) && name != N_SABER) amount *= 0.88;
  double dealt = amount * pool_m(r, s, t, when) * INC_MALLET(r, magical_type == 0 && INC_HERO_PLAIN(name))
                 * (na ? 1.0 : tkt(r, s, (magical_type == 1) ? P_MAG : (magical_type == 2) ? P_PHYS : P_PLAIN, t, when))
                 * exec_factor(r, when) * count;
  if (dealt != 0.0) add_src(s, name, dealt);
  if (INC_PROC_DMG(name)) inc_bv(s, t, when, count);
  note_damage_mana(r, s, count);
  if (magical_type == 1 && name != N_SABER && TM(r, T_BREAP)) s->br_sum += 0.03 * dealt;
  if (s->hp_on) inc_dealt(r, s, when, dealt / count, count);
  if (!disease) ce_proc(r, s, count, when);
}

/* Coldspine Rod I08P: Chill 4 s with probability p on dummy t (Ice Cleaver, Ancient Voodoo Doll) */
void cls_chill(const Row* r, St* s, int t, double when, double p) {
  inc_ice(r, s, t, when, p, 0);
  bmaybe(CH_ARGS(s, t), when, 4.0, p, p);
}
/* Dinokeeper's Warmace: a skeleton strikes for 1.6 x the hero's DCS (a summon attack, untyped); Shugi's Swimsuit: the
 * skeleton deals 75 (not an attack). Through the skeleton damage (Potency, Pet Damage, summon crit on the attack,
 * Bone penetration share, Mallet x 0.5) and the Corpse Explosion passive. */
void cls_dino(const Row* r, St* s, int t, double when, double w) {
  double pen = SP_BONE ? chance01((5.0 + s->mastery_i) / 100.0) : 0.0;
  summon_core(r, s, N_DINO, 1.6 * dcs(r, s), when, 0, 1, w, 0.0, pen, t);
  ce_proc(r, s, w, when);
}
void cls_swim(const Row* r, St* s, int t, double when, double w) {
  double pen = SP_BONE ? chance01((5.0 + s->mastery_i) / 100.0) : 0.0;
  summon_core(r, s, N_SWIM, 75.0, when, 0, 0, w, 0.0, pen, t);
  ce_proc(r, s, w, when);
}
void cls_taken(const Row* r, St* s, double now, double m, double axe) { (void)r; (void)s; (void)now; (void)m; (void)axe; }
void cls_attacked(const Row* r, St* s, int j, double now, double m) { (void)r; (void)s; (void)j; (void)now; (void)m; }
void cls_evade(const Row* r, St* s, int j, double now, double evaded) { (void)r; (void)s; (void)j; (void)now; (void)evaded; }
double cls_hit(const Row* r, St* s, double now) { (void)r; (void)s; (void)now; return 1.0; }
/* hooks of the code attacks' item effects (inc_code_flush) */
double cls_dcs(const Row* r, const St* s, double when) { (void)s; (void)when; return dcs(r, s); }
double cls_enh(const Row* r, St* s, int t, double when) { return INC_ENH(tkt(r, s, P_PLAIN, t, when)); }

double cls_primary(const Row* r) { return r->intel; }
void cls_lifesteal(const Row* r, St* s, double amount) { (void)r; (void)s; (void)amount; }
double cls_heal_flat(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
double cls_heal_mod(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
void cls_own_heal(const Row* r, St* s, double total) { (void)r; (void)s; (void)total; }

@INC_C2@

/* the hero's code / auto attack on dummy t, weight q (IsDamageAttack): lifesteal heals, Saberclaws, Deathblade,
 * Apocalypse's cripple, Dark Ranger's Longbow, Dinokeeper's Warmace (a skeleton up) */
void attack_fx(const Row* r, St* s, int t, double now, double q, double dealt, double power, int code) {
  if (code) inc_code(r, s, t, now, q, r->crit, 2.0 + r->rating, dealt * q, 0);  /* the item effects, lifesteal */
  if (!s->direct || q <= 0.0) return;
  if (s->hp_on && !code) attack_heal(r, s, now, dealt * q);
  { int oc = s->code_at; if (code) s->code_at = 1;
  inc_on_attack(r, s, t, now, q, r->crit, 2.0 + r->rating, r->intel, power);
  s->code_at = oc; }
  if (r->imask & I_LBOW) inc_longbow(r, s, now, t, q, q * chance01(r->crit / 100.0), power, s->targets);
  if ((r->imask & I_DINO) && summons_up(s, now)) inc_dino(r, s, t, now, q);
}

double skeleton_raw(const Row* r, const St* s) {
  return 6.0 + (double)(int)(4.0 * RANK + 0.20 * dcs(r, s));
}

void add_skeleton(St* s, int kind, double now, double life, double pen, double w) {
  if (s->kn >= MAXS) { if (!s->status) s->status = 6; return; }
  int i = s->kn++;
  s->k_kind[i] = (uchar)kind; s->k_next[i] = now; s->k_end[i] = now + life; s->k_pen[i] = pen; s->k_spec[i] = -1.0;
  s->k_w[i] = w;
}

void spawn(const Row* r, St* s, int kind, double now) {
  double life = 11.0 + (TM(r, T_HOUR) ? 3.0 : 0.0);
  double pen = SP_BONE ? chance01((5.0 + s->mastery_i) / 100.0) : 0.0;
  add_skeleton(s, kind, now, life, pen, 1.0);
  if (TM(r, T_ARCHER)) {
    double weight = chance01(0.25 * (1.0 + r->luck));
    if (weight > 0.0) add_skeleton(s, U_ARCHER, now, life, pen, weight);
  }
}

void remove_skeleton(St* s, int i) {
  for (int j = i + 1; j < s->kn; j++) {
    s->k_kind[j - 1] = s->k_kind[j]; s->k_next[j - 1] = s->k_next[j]; s->k_end[j - 1] = s->k_end[j];
    s->k_pen[j - 1] = s->k_pen[j]; s->k_spec[j - 1] = s->k_spec[j]; s->k_w[j - 1] = s->k_w[j];
  }
  s->kn--;
}

double attack_interval(const Row* r, St* s, double now) {
  double swing = 1.85 * ((r->mask & S_GALA) ? 1.20 : 1.0);
  double speed = r->aspd + 0.08 * (double)(s->teeth_lvl - 1) + ap_bonus(&s->ap, now);
  if (now < s->swift_until) speed += 0.30;
  if (TM(r, T_SANG) && now < s->globe_until) speed += 0.23;
  /* Warlord's Battlemask +28% attack speed 6 s; Bloodhowl base cooldown x (1 - 0.30 x missing health) */
  if (r->imask & I_BMASK) speed += 0.28 * bm_active(s, now);
  speed = ap_speed(speed);
  if (r->imask & I_BHOWL) swing *= 1.0 - (1.0 - hero_ratio(s, now)) * 0.30;
  return swing / (1.0 + speed);
}

double tomb_first(int count) { return (1.80 - 0.20 * RANK) / (1.0 + ((count > 1) ? 0.35 : 0.0)); }

double tomb_period(const Row* r, int count) {
  double rate = 1.0 + ((count > 1) ? 0.5 : 0.0);
  if (TM(r, T_CALL)) rate += 0.35 + 0.05 * r->potency;
  return 1.5 / rate;
}

double cooldown_of(double base, double haste, const Row* r, double flat) {
  double v = (base * r->cd_temp - (r->flat_cdr + inc_flat(r, base)) - flat) / (1.0 + haste);
  return (v > 0.5) ? v : 0.5;
}

double max3(double a, double b, double c) {
  double m = (b > a) ? b : a;
  return (c > m) ? c : m;
}

/* the removed necromancer._simulate(build, targets, spec, policy) -> dps */
#if REPORT
double sim_policy(const Row* r, int use_trans, int use_raise, int* status_out, St* keep) {
#else
double sim_policy(const Row* r, int use_trans, int use_raise, int* status_out) {
#endif
  St s;
#if REPORT
  s.nact = 0;
#endif
  if (r->targets > MAXT) { *status_out = 3; return 0.0; }
  s.targets = r->targets; s.status = 0; s.armed = 0;
  s.use_raise = use_raise && !SP_ESS;
  s.nord = 1; s.seen = 1UL; s.ord[0] = N_AUTO; s.src[N_AUTO] = 0.0;
  s.intel_i = (double)(int)r->intel;
  s.mastery_i = (double)(int)r->mastery;
  s.hero_taken = armor_mult(r, 15.0 - r->armor_pen);
  s.summon_taken = armor_mult(r, 15.0);
  s.pen_taken = armor_mult(r, 15.0 - 8.0);
  s.mana = r->mana_max; s.mana_time = 0.0; s.hp = r->hp;
  s.last_gs = 0.0; s.swift_until = -1.0; s.globe_until = -1.0; s.teeth_lvl = 1; s.rd_ticks = 0; s.guard_ce = 0;
  s.qn = 0; s.seq = 0u; s.kn = 0; s.tn = 0;
  ap_init(&s.ap, GM(r, G_FREN) ? frenzy_chance(r->luck) : 0.0, (r->mask & S_SILM) ? SILENT_AS : 0.0,
          (r->mask & S_SILM) ? SILENT_DUR : 0.0);
  /* Part B: the incoming layer; Dark Bargain and Blood Sacrifice read the hero's health */
  s.lm = 1.0 + r->luck; s.direct = r->direct; s.tnow = 0.0;
  {
    double m0 = armor_mult(r, 15.0), ma = armor_mult(r, 15.0 - r->armor_pen);
    s.tk[P_PLAIN] = m0;
    s.tk[P_MAG] = (r->mask & S_VOID) ? m0 / m0 * armor_mult(r, 15.0 - 2.0) : m0;
    s.tk[P_ATK] = (INC_OFF && (r->mask & S_ICLV)) ? ma / m0 * armor_mult(r, 15.0 - 3.0) : ma;
    s.tk[P_PHYS] = (r->mask & S_ICLV) ? m0 / m0 * armor_mult(r, 15.0 - 3.0) : m0;
    for (int d = 1; d <= 2; d++) {
      double a = 15.0 - 2.0 * (double)d;
      double n0 = armor_mult(r, a), na = armor_mult(r, a - r->armor_pen);
      double* tk = (d == 1) ? s.tk2 : s.tk4;
      tk[P_PLAIN] = n0;
      tk[P_MAG] = (r->mask & S_VOID) ? n0 / n0 * armor_mult(r, a - 2.0) : n0;
      tk[P_ATK] = (INC_OFF && (r->mask & S_ICLV)) ? na / n0 * armor_mult(r, a - 3.0) : na;
      tk[P_PHYS] = (r->mask & S_ICLV) ? n0 / n0 * armor_mult(r, a - 3.0) : n0;
      double* sk = (d == 1) ? s.sk2 : s.sk4;
      sk[0] = armor_mult(r, a); sk[1] = armor_mult(r, a - 8.0);
    }
    s.sk[0] = s.summon_taken; s.sk[1] = s.pen_taken;
  }
  for (int t = 0; t < MAXT; t++) { s.ch_n[t] = 0; s.ch_t[t] = 0.0; s.ch_lo[t] = INFINITY; }
  inc_init(r, &s, r->targets, (TM(r, T_DARK) || TM(r, T_BSAC)) ? 1 : 0, 0);
  s.bv_g = GM(r, G_BV) ? 1 : 0;
  s.bv_on = INC_BV_ON(r, s.bv_g);
#if INC_OFF
  s.hits_on = 0; s.hp_on = 0;
#endif
  s.br_sum = 0.0;
  /* Blood_Reaper_Magical: every 1.00 s the stored 3% heals the hero when hurt */
  s.br_next = (TM(r, T_BREAP) && s.hp_on) ? 1.0 : FAR;
  int hit_j = -1, hit_k = -1;
  double cast_time = CAST_POINT + CAST_BACKSWING;
  /* order = ["tomb", "ce", "gs"] + ["teeth"] if essence + ["trans"] if use_trans */
  int order[5];
  int norder = 0;
  order[norder++] = K_TOMB; order[norder++] = K_CE; order[norder++] = K_GS;
  if (SP_ESS) order[norder++] = K_TEETH;
  if (use_trans) order[norder++] = K_TRANS;
  for (int k = 0; k < 5; k++) { s.nxt[k] = 0.0; s.full_cd[k] = 0.0; }
  s.tomb_timer = FAR;
  if (s.use_raise) push(&s, 1.0 / (1.0 + r->haste), E_RD);
  double next_attack = 0.0, busy = 0.0, clock = 0.0;
  int loops = 0;
  inc_start(r, &s);
  while (1) {
    loops += 1;
    if (loops > 400000) break;
    if (s.status) break;
    inc_bv_flush(r, &s, r->intel, 0);
    if (r->x_dyn) s.mastery_i = (double)(int)r->mastery;
    /* Chromatic Hourglass: Q = Grim Scythe A0I6 */
    s.nxt[K_GS] = inc_hourglass(r, &s, s.last_w, s.nxt[K_GS], s.full_cd[K_GS]);
    double attack_at = max3(next_attack, busy, clock);
    double cast_at = FAR;
    int choice = -1;
    for (int o = 0; o < norder; o++) {
      int key = order[o];
      double ready = max3(s.nxt[key], busy, clock);
      if (ready < cast_at - 1e-9) { cast_at = ready; choice = key; }
    }
    double pending_at = FAR;
    for (int i = 0; i < s.qn; i++) if (s.q_w[i] < pending_at) pending_at = s.q_w[i];
    {
      int w = 0;
      for (int i = 0; i < s.kn; i++) {
        if (s.k_end[i] > clock - 1e-9) {
          if (w != i) {
            s.k_kind[w] = s.k_kind[i]; s.k_next[w] = s.k_next[i]; s.k_end[w] = s.k_end[i];
            s.k_pen[w] = s.k_pen[i]; s.k_spec[w] = s.k_spec[i]; s.k_w[w] = s.k_w[i];
          }
          w++;
        }
      }
      s.kn = w;
    }
    double summon_at = FAR;
    int sk = -1;
    for (int i = 0; i < s.kn; i++)
      if (s.k_next[i] < s.k_end[i] && s.k_next[i] < summon_at) { summon_at = s.k_next[i]; sk = i; }
    double moment = attack_at;
    if (cast_at < moment) moment = cast_at;
    if (pending_at < moment) moment = pending_at;
    if (summon_at < moment) moment = summon_at;
    if (s.tomb_timer < moment) moment = s.tomb_timer;
    {
      double next_inc = (s.hits_on || s.hp_on) ? inc_next(&s, s.targets, &hit_j, &hit_k) : FAR;
      if (next_inc <= moment && next_inc < FIGHT && next_inc <= s.br_next) {
        clock = (next_inc > clock) ? next_inc : clock;
        if (s.hp_on) regen_adv(r, &s, next_inc);
        inc_event(r, &s, next_inc, hit_j, hit_k, s.targets);
        continue;
      }
      if (s.br_next <= moment && s.br_next < FIGHT) {
        double now = s.br_next;
        clock = (now > clock) ? now : clock;
        s.tnow = now;
        regen_adv(r, &s, now);
        if (s.br_sum > 0.0 && hero_ratio(&s, now) < 1.0) { heal_ht(r, &s, s.br_sum, 1); s.br_sum = 0.0; dinc_update(r, &s); }
        s.br_next += 1.0;
        continue;
      }
    }
    if (moment >= FIGHT) break;
    clock = moment;
    s.tnow = moment;
    if (s.hp_on) regen_adv(r, &s, moment);
    if (moment == pending_at) {
      int b = 0;
      for (int i = 1; i < s.qn; i++)
        if (s.q_w[i] < s.q_w[b] || (s.q_w[i] == s.q_w[b] && s.q_s[i] < s.q_s[b])) b = i;
      int kind = s.q_k[b];
      s.qn--;
      s.q_w[b] = s.q_w[s.qn]; s.q_s[b] = s.q_s[s.qn]; s.q_k[b] = s.q_k[s.qn];
      if (kind == E_RD) {
        recover(r, &s, moment);
        if (s.mana >= 2.0 + 1.5 * RANK && pay(r, &s, 2.0 + 1.5 * RANK, moment, 0)) s.rd_ticks += 1;
        int need = SP_BONE ? 4 : 6;
        while (s.rd_ticks >= need) { s.rd_ticks -= need; spawn(r, &s, U_WARRIOR, moment); }
        push(&s, moment + 1.0 / (1.0 + r->haste), E_RD);
      } else if (kind == E_GS) {
        double raw = 60.0 * RANK - 20.0 + 1.5 * s.intel_i + 0.04 * r->hp;
        if (TM(r, T_EXSW)) raw *= 1.20;
        hero_hit(r, &s, N_GS, raw, moment, 1, 0, (double)s.targets, 1.0, P_MAG, -1);
        if (r->mask & S_SCYP) gs_passive(r, &s, (double)s.targets * chance01(0.50 * (1.0 + r->luck)), moment, -1);
        if (TM(r, T_BLOODY)) explode(r, &s, moment, 0, chance01(0.60 * (1.0 + r->luck)), N_BLOODY);
        if (TM(r, T_SWIFT)) s.swift_until = moment + 4.0;
        for (int i = 0; i < s.kn; i++) if (s.k_kind[i] != U_MAGE) s.k_spec[i] = moment + 4.0;
      } else {
        explode(r, &s, moment, 0, 1.0, N_CE);
      }
      continue;
    }
    if (moment == s.tomb_timer) {
      int w = 0;
      for (int i = 0; i < s.tn; i++) if (s.tombs[i] > moment) s.tombs[w++] = s.tombs[i];
      s.tn = w;
      if (w == 0) { s.tomb_timer = FAR; continue; }
      double raw = 8.0 * RANK + 0.01 * r->hp + 0.01 * r->mana_max;
      if (SP_BONE) summon_hit(r, &s, N_TOMB, raw, moment, 0, 0, (double)s.targets, 0.0, 0.0, -1);
      else hero_hit(r, &s, N_TOMB, raw, moment, 0, 0, (double)s.targets, 1.0, P_PHYS, -1);
      s.tomb_timer = moment + tomb_period(r, w);
      continue;
    }
    if (sk >= 0 && moment == summon_at && summon_at < attack_at && summon_at < cast_at) {
      int kind = s.k_kind[sk];
      double raw = skeleton_raw(r, &s);
      if (moment < s.k_spec[sk]) raw += 0.15 * s.last_gs;
      int label = (kind == U_WARRIOR) ? N_SKEL : (kind == U_ARCHER) ? N_ARCH : (kind == U_ASSASSIN) ? N_ASSA
                  : (kind == U_EXECUTOR) ? N_EXEC : N_MAGE;
      double dealt = summon_hit(r, &s, label, raw, moment, kind == U_MAGE, 1, s.k_w[sk],
                                (kind == U_ASSASSIN) ? 50.0 : 0.0, s.k_pen[sk], 0);
      if (kind == U_EXECUTOR) {
        /* OnDamage_Heroes u004: a code attack of the Necromancer */
        double ex_raw = 0.75 * dealt + ((!INC_OFF && (r->imask & I_SERA)) ? 0.01 * s.hp_max : 0.0);
        double xd = hero_hit(r, &s, N_ECHOX, ex_raw, moment, 1, 1, 1.0, INC_OFF ? 1.0 : r->attack_potency, P_ATK, 0);
        if (!INC_OFF) attack_fx(r, &s, 0, moment, 1.0, xd, dcs(r, &s), 1);
        gs_passive(r, &s, 1.0, moment, 0);
      }
      if (kind == U_MAGE && s.nxt[K_CE] > moment) {
        double v = s.nxt[K_CE] - 0.5;
        s.nxt[K_CE] = (v > moment) ? v : moment;
      }
      double swing = (kind == U_ASSASSIN) ? 1.53 : (kind == U_ARCHER) ? 1.2 : 1.8;
      s.k_next[sk] = moment + swing / (1.0 + inc_summon_speed(r));
      continue;
    }
    if (cast_at <= attack_at && choice >= 0 && moment == cast_at) {
      int key = choice;
      double cost = (key == K_GS || key == K_TEETH) ? 20.0 : 25.0;
      if (!pay(r, &s, cost, moment, 1)) { s.nxt[key] = moment + 0.25; continue; }
      double hit_at = moment + CAST_POINT;
      act(&s, moment, key);
      inc_cast(r, &s, hit_at, key);
      cast_heal(r, &s, hit_at, cost);
      busy = moment + cast_time + r->cast_lock;
      if (r->mask & S_SULF) { if (!s.armed) s.armed = 1; }
      double haste = r->haste;
      if (TM(r, T_DARK)) haste += 0.05 + 0.01 * ((100.0 - 100.0 * nhp_ratio(r, &s)) / 2.0);
      if (key == K_GS) {
        push(&s, hit_at + 0.20, E_GS);
      } else if (key == K_CE) {
        self_cost(r, &s, 0.08, moment);
        int ticks = 3 + (SP_BLOOD ? 1 : 0) + ((r->mask & S_CETK) ? 1 : 0);
        for (int i = 0; i < ticks; i++) push(&s, hit_at + (double)(i + 1) * 1.2 / (double)ticks, E_CE);
        if (TM(r, T_BBOMB)) {
          /* group = sorted(group skeletons, key=end) (stable); consume weight 3 */
          int idx[MAXS];
          int ng = 0;
          for (int i = 0; i < s.kn; i++) {
            if (s.k_kind[i] == U_MAGE) continue;
            int j = ng++;
            while (j > 0 && s.k_end[idx[j - 1]] > s.k_end[i]) { idx[j] = idx[j - 1]; j--; }
            idx[j] = i;
          }
          double need = 3.0;
          uchar gone[MAXS];
          for (int i = 0; i < s.kn; i++) gone[i] = 0;
          for (int g = 0; g < ng; g++) {
            if (need <= 1e-12) break;
            int i = idx[g];
            double take = (s.k_w[i] < need) ? s.k_w[i] : need;
            need -= take;
            s.k_w[i] -= take;
            if (s.k_w[i] <= 1e-12) gone[i] = 1;
            explode(r, &s, hit_at, 1, take, N_BBOMB);
          }
          int w = 0;
          for (int i = 0; i < s.kn; i++) {
            if (gone[i]) continue;
            if (w != i) {
              s.k_kind[w] = s.k_kind[i]; s.k_next[w] = s.k_next[i]; s.k_end[w] = s.k_end[i];
              s.k_pen[w] = s.k_pen[i]; s.k_spec[w] = s.k_spec[i]; s.k_w[w] = s.k_w[i];
            }
            w++;
          }
          s.kn = w;
        }
      } else if (key == K_TOMB) {
        if (s.tn >= MAXB) { if (!s.status) s.status = 7; continue; }
        s.tombs[s.tn++] = hit_at + (TM(r, T_GRAVE) ? 13.0 : 10.0);
        int w = 0;
        for (int i = 0; i < s.tn; i++) if (s.tombs[i] > hit_at) s.tombs[w++] = s.tombs[i];
        s.tn = w;
        s.tomb_timer = hit_at + tomb_first(s.tn);
        int count = (TM(r, T_GRAVE) ? 3 : 2) + ((r->mask & S_TOMBX) ? 1 : 0);
        for (int c = 0; c < count; c++) spawn(r, &s, U_WARRIOR, hit_at);
        if (TM(r, T_LORD)) spawn(r, &s, SP_BONE ? U_ASSASSIN : SP_BLOOD ? U_MAGE : U_EXECUTOR, hit_at);
      } else if (key == K_TEETH) {
        self_cost(r, &s, 0.08, moment);
        double raw = 20.0 + 0.80 * s.intel_i + 0.05 * r->hp;
        if (!INC_OFF && (r->imask & I_SERA)) raw += 0.01 * s.hp_max;
        double td = hero_hit(r, &s, N_TEETH, raw, hit_at, 0, 1, (double)s.targets, INC_OFF ? 1.0 : r->attack_potency, P_ATK, -1);
        if (INC_OFF) for (int t = 0; t < s.targets; t++) ap_attack(&s.ap, hit_at, r->crit);
        /* Teeth is a code attack (NextDamageIsAttack, ATTACK_TYPE_PIERCE) on every dummy */
        for (int t = 0; t < s.targets; t++) attack_fx(r, &s, t, hit_at, 1.0, td, dcs(r, &s), 1);
        gs_passive(r, &s, (double)s.targets, hit_at, -1);
        if (s.hp_on) nheal(r, &s, 0.04 * s.hp_max, (double)s.targets);
        else heal(r, &s, 0.04 * r->hp * (double)s.targets);
        s.teeth_lvl = (s.teeth_lvl + s.targets < 7) ? s.teeth_lvl + s.targets : 7;
      }
      if (key == K_TRANS || (key == K_GS && X5(r, X5_I01E))) {  /* Transfusion; Blood Mage Orb: a globe per Q */
        int globes = (key == K_TRANS) ? 1 + ((r->mask & S_GLOBX) ? 1 : 0) : 1;
        for (int g = 0; g < globes; g++) {
          if (s.hp_on) nheal(r, &s, 0.15 * s.hp_max, 1.0);
          else heal(r, &s, 0.15 * r->hp);
          s.globe_until = hit_at + 6.0;
          if (TM(r, T_EFB)) {
            gain_mana(r, &s, 0.05 * r->mana_max);
            for (int o = 0; o < norder; o++) {
              int other = order[o];
              if (s.nxt[other] > hit_at) {
                double v = s.nxt[other] - 0.06 * s.full_cd[other];
                s.nxt[other] = (v > hit_at) ? v : hit_at;
              }
            }
          }
          if (TM(r, T_LFD) && s.use_raise) s.rd_ticks += 2;
        }
      }
      double base = (key == K_GS) ? 6.0 : (key == K_CE) ? 12.0 : (key == K_TOMB) ? 13.0 : (key == K_TRANS) ? 5.0 : 6.0;
      double cd = cooldown_of(base, haste, r, (key == K_CE) ? ((r->mask & S_CECD) ? 2.0 : 0.0) : 0.0);
      s.full_cd[key] = cd;
      if (key != K_TRANS) {
        double v = moment + cd;
        s.nxt[key] = (v > s.nxt[key]) ? v : s.nxt[key];
      } else {
        s.nxt[key] = moment + cd;
      }
      next_attack = (busy > next_attack) ? busy : next_attack;
      continue;
    }
    /* Necromancer auto-attack (magic attack type) */
    moment = attack_at;
    recover(r, &s, moment);
    double power = dcs(r, &s);
    double before = s.src[N_AUTO];
    /* Blade of the Fallen Seraph: +1% max HP attack damage */
    double araw = ((r->imask & I_SERA) && s.direct) ? power + 0.01 * s.hp_max : power;
    double adealt = hero_hit(r, &s, N_AUTO, araw, moment, 1, 1, 1.0, r->attack_potency, P_ATK, 0);
    if (INC_AUTO(r) != 1.0) s.src[N_AUTO] = before + (s.src[N_AUTO] - before) * r->auto_pct;
    if (s.direct) {
      attack_fx(r, &s, 0, moment, 1.0, adealt * INC_AUTO(r), power, 0);
      if (r->imask & I_SERA) {
        if (s.hp_on) hp_add(&s, -0.01 * s.hp_max);
        taken_event(r, &s, moment, 1.0, 0.0);
        if (s.hp_on) dinc_update(r, &s);
      }
      /* Frost Orb chills the attacked dummy (4 s), Ice Cleaver's Ice Nova (18% x Luck) every dummy */
      if (r->imask & I_FORB) { bsure(CH_ARGS(&s, 0), moment, 4.0); inc_ice(r, &s, 0, moment, 1.0, 0); }
      if (r->imask & I_ICLE) {
        double c = chance01(0.18 * s.lm);
        for (int t = 0; t < s.targets; t++) {
          if (c > 0.0) bmaybe(CH_ARGS(&s, t), moment, 4.0, c, c);
          inc_ice(r, &s, t, moment, c, 0);
        }
      }
    }
    gs_passive(r, &s, 1.0, moment, 0);
    gain_mana(r, &s, attack_mana_gain(r));
    if ((r->mask & S_ORB) && !s.direct) {
      double splash = (20.0 + 0.35 * r->intel) * (double)s.targets * s.hero_taken * exec_factor(r, moment);
      add_src(&s, N_FIRE, splash);
      note_damage_mana(r, &s, (double)s.targets);
    } else if (r->mask & S_ORB) {
      /* Fire Orb splash (DAMAGE_TYPE_NORMAL, Spells, no type): 20 + 0.35 INT + Potency (+ Blood Sacrifice) per dummy,
       * Glass Cannon, Blood Reaper x 0.88, the pool, the real armour, Mallet x 1.5; no type bonus, no crit */
      double sac = sacrifice(r, &s, 0, (double)s.targets, moment);
      double total_f = 0.0;
      for (int t = 0; t < s.targets; t++) {
        double amount = (20.0 + 0.35 * r->intel + r->potency + sac) * (r->glass ? 1.15 : 1.0) * (TM(r, T_BREAP) ? 0.88 : 1.0);
        amount *= INC_MALLET(r, 1) * tkt(r, &s, P_PLAIN, t, moment) * exec_factor(r, moment) * pool_m(r, &s, t, moment);
        if (amount != 0.0) add_src(&s, N_FIRE, amount);
        inc_bv(&s, t, moment, 1.0);
        total_f += amount;
      }
      note_damage_mana(r, &s, (double)s.targets);
      if (s.hp_on) inc_dealt(r, &s, moment, total_f / (double)s.targets, (double)s.targets);
      ce_proc(r, &s, (double)s.targets, moment);
    }
    if ((r->mask & S_SULF) && s.direct) {
      double execute = exec_factor(r, moment);
      if (s.armed) {
        s.armed = 0;
        /* Magical Type DAMAGE_TYPE_NORMAL (Spells): INT + Potency per dummy, Voidseeker, the pool, spell crit */
        double sac = sacrifice(r, &s, 1, (double)s.targets, moment);
        double total_s = 0.0;
        for (int t = 0; t < s.targets; t++) {
          double splash = (r->intel + r->potency + sac) * INC_MALLET(r, 0) * typed(r, 1, moment) * tkt(r, &s, P_MAG, t, moment)
                          * pool_m(r, &s, t, moment) * execute * (TM(r, T_BREAP) ? 0.88 : 1.0);
          if (r->spell_crit) splash *= crit_factor(r->crit, r->spell_mult + r->rating);
          add_src(&s, N_SULF, splash);
          inc_apoc(r, &s, t, moment, 1, 1.0);
          inc_bv(&s, t, moment, 1.0);
          total_s += splash;
        }
        if (TM(r, T_BREAP)) s.br_sum += 0.03 * total_s;
        note_damage_mana(r, &s, (double)s.targets);
        if (s.hp_on) inc_dealt(r, &s, moment, total_s / (double)s.targets, (double)s.targets);
        ce_proc(r, &s, (double)s.targets, moment);
      }
      /* the echo: DAMAGE_TYPE_ENHANCED, no Potency, no penetration, no pool, no Mallet */
      double ew = 0.10 * (1.0 + r->luck);
      double echo = dcs(r, &s) * INC_ENH(tkt(r, &s, P_PLAIN, 0, moment)) * execute * ew;
      add_src(&s, N_ECHO, echo);
      inc_bv(&s, 0, moment, ew);
      inc_echo(r, &s, moment, r->crit, 2.0 + r->rating, echo);
      ce_proc(r, &s, ew, moment);
    } else if (r->mask & S_SULF) {
      double execute = exec_factor(r, moment);
      if (s.armed) {
        s.armed = 0;
        double splash = r->intel * typed(r, 1, moment) * s.hero_taken * execute * (double)s.targets;
        if (r->spell_crit) splash *= crit_factor(r->crit, r->spell_mult + r->rating);
        add_src(&s, N_SULF, splash);
        note_damage_mana(r, &s, (double)s.targets);
      }
      double echo = power * s.hero_taken * execute * (0.10 * (1.0 + r->luck));
      add_src(&s, N_ECHO, echo);
    }
    ap_attack(&s.ap, moment, r->crit);
    next_attack = moment + attack_interval(r, &s, moment);
  }
  if (s.status) { *status_out = s.status; return 0.0; }
  inc_bv_flush(r, &s, r->intel, 1);
  double total = 0.0;
  for (int i = 0; i < s.nord; i++) total += s.src[s.ord[i]];
#if REPORT
  recover(r, &s, FIGHT);
  *keep = s;
#endif
  return total / FIGHT;
}

/* necromancer.simulate: (Transfusion, Raise Dead) in POLICIES order, Essence without the no-Raise-Dead ones */
#if REPORT
double fight(const Row* r, int* status_out, St* keep_s) {
  St ts;
#define SIM(t, d, st) sim_policy(r, t, d, st, &ts)
#define KEEP() do { *keep_s = ts; } while (0)
#else
double fight(const Row* r, int* status_out) {
#define SIM(t, d, st) sim_policy(r, t, d, st)
#define KEEP() do { } while (0)
#endif
  double best = 0.0;
  int have = 0;
  for (int tr = 1; tr >= 0; tr--)
    for (int rd = 1; rd >= 0; rd--) {
      if (SP_ESS && !rd) continue;
      if (r->only >= 0 && r->only != (SP_ESS ? 1 - tr : 2 * (1 - tr) + (1 - rd))) continue;
      int st = 0;
      double d = SIM(tr, rd, &st);
      if (st) { *status_out = st; return 0.0; }
      if (!have || d > best + 1e-9) { best = d; have = 1; KEEP(); }
    }
  if (!have) *status_out = NOT_PLAYED;
  return best;
}
#undef SIM
#undef KEEP

#define IDX(item, slots, leg, orb, amp) (((((long)(item) * 7 + (slots)) * 2 + (leg)) * 2 + (orb)) * 2 + (amp))

typedef struct {
  __global const long* dp0; __global const long* dp1; long count_without; long total;
  int npieces; __global const int* pkind; __global const int* pamp;
  __global const double* fold; __global const double* uniq; __global const ulong* pmask; __global const int* psrc;
  __global const double* pal; __global const double* base; __global const double* negt;
  __global const ulong* pimask; __global const double* pinc;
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

/* the removed necromancer.stats_of(build) */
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
      luck += a[5];
      for (int j = 0; j < 4; j++) if (a[6 + j] != 0.0) health_flat += a[6 + j];
      for (int j = 0; j < 4; j++) if (a[10 + j] != 0.0) pet_damage += a[10 + j];
      INC_FOLD(r, T->pinc + (long)p * NINC);
    }
  }
  r->tmask = tmask; r->gmask = gmask; r->mask = mask; r->negt = T->negt;
  *group = (has_shop && has_drop) ? 3 : has_shop ? 1 : has_drop ? 2 : 0;
  if (GM(r, G_FORT)) intel += 4.0 + 2.0 * LEVEL;
  if (GM(r, G_SUPR)) mastery += 20.0;
  if (GM(r, G_ANIM)) { crit += 12.0; rating += 0.15; }
  if (GM(r, G_MIND)) haste += 0.07;
  if (GM(r, G_UNSL) && !(mask & S_UNSI)) { magic_add += 0.18; phys_add += 0.18; }
  if (GM(r, G_FORTUNE)) luck += 0.15;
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
  health_flat += 25.0 * LEVEL;  /* Final Service long-term stacks, 25 per level */
  double hp = (T->base[3] + 15.0 * strength) + health_flat;
  double summon_crit = 0.0, summon_rating = 0.0;
  if (GM(r, G_BFURY) || (mask & S_BFURY)) summon_crit += 25.0;
  if (mask & S_MOTW) summon_crit += 7.0;
  if (mask & S_THORN) summon_rating += 0.20;
  r->str = strength; r->agi = agility; r->intel = intel; r->potency = potency; r->mastery = mastery; r->damage = damage;
  r->crit = crit; r->rating = rating; r->haste = haste; r->aspd = aspd;
  r->magic_add = magic_add; r->phys_add = phys_add; r->armor_pen = armor_pen;
  r->spell_crit = spell_crit; r->spell_mult = spell_mult;
  r->auto_pct = auto_pct; r->attack_potency = attack_potency;
  r->cd_temp = cd_temp; r->flat_cdr = flat_cdr; r->luck = luck; r->mana_max = mana_max; r->mana_regen = stat * 0.80;
  r->cast_lock = cast_lock; r->hp = hp; r->pet_damage = pet_damage;
  r->summon_crit = summon_crit; r->summon_rating = summon_rating;
  r->cast_refund = 1.0 - keep; r->cast_refund_flat = rflat; r->cast_refund_mastery = rmast;
  r->attack_mana = aflat; r->attack_mana_pct = apct; r->attack_mana_crit = acrit ? 1.0 : 0.0; r->damage_mana_pct = dpct;
  r->nexec = nexec; r->targets = targets;
  r->glass = (GM(r, G_GLASS) || (mask & S_GLAS)) ? 1 : 0;
  /* incoming layer: O00H health 230 + 15 STR + items + Final Service; armour 0.1 AGI + items (base armour not in
   * the map files: 0, only Dragon Figurine reads it) */
  r->armor_hero = 0.1 * agility + r->item_armor;
  inc_sheet_finish(r, r->hp);
  r->summon_crit += inc_x_scrit(r);
  r->pool_on = ((r->imask & (I_GIANT | I_CRIM | I_IGM | I_FURN | I_BLS)) || r->pool_flat != 0.0 || r->voodoo != 0.0) ? 1 : 0;
  r->direct = (!INC_OFF && (r->x_any || r->imask != 0 || r->im2 != 0.0 || r->pool_flat != 0.0 || r->voodoo != 0.0 || r->armor_pen != 0.0
               || (mask & (S_ORB | S_SULF | S_VOID | S_ICLV)) || GM(r, G_BV)
               /* the hero's health decides these talents: the incoming layer */
               || TM(r, T_BSAC) || TM(r, T_DARK) || TM(r, T_BREAP))) ? 1 : 0;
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
    __global const double* pal, __global const double* base, __global const double* negt, \
    __global const ulong* pimask, __global const double* pinc

#define TAB_INIT \
  Tab T; T.dp0 = dp0; T.dp1 = dp1; T.count_without = count_without; T.total = total; \
  T.npieces = npieces; T.pkind = pkind; T.pamp = pamp; T.fold = fold; T.uniq = uniq; T.pmask = pmask; T.psrc = psrc; \
  T.pal = pal; T.base = base; T.negt = negt; T.pimask = pimask; T.pinc = pinc; T.only = -1;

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
#define NSTAT 29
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
  St ks; Row r;
  ks.nact = 0; ks.mana = 0.0; ks.nord = 0;
  if (!picks_ok(&T, picks, gid, chosen)) status = 1;
  else {
    sheet(&T, &r, chosen, tmasks[gid], gmasks[gid], pts, targets, &group);
    d = fight(&r, &status, &ks);
  }
  out_dps[gid] = d; out_group[gid] = (uchar)group; out_status[gid] = (uchar)status;
  out_nord[gid] = ks.nord;
  for (int i = 0; i < NSRC; i++) {
    out_ord[(long)gid * NSRC + i] = (i < ks.nord) ? ks.ord[i] : -1;
    out_src[(long)gid * NSRC + i] = (i < ks.nord) ? ks.src[ks.ord[i]] : 0.0;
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
    o[22] = (r.mask & S_GALA) ? 1.0 : 0.0; o[23] = r.glass ? 1.0 : 0.0; o[24] = r.cast_lock; o[25] = r.hp;
    o[26] = r.pet_damage; o[27] = r.summon_crit; o[28] = r.summon_rating;
  }
}
#endif
"""
KERNEL = KERNEL.replace("#pragma OPENCL FP_CONTRACT OFF\n", "#pragma OPENCL FP_CONTRACT OFF\n" + AP.C, 1)
KERNEL = (KERNEL.replace("@INC_HEAD@", INC.INC_HEAD + "#define NINC %d\n" % INC.NINC + INC.spell_code("necromancer"))
          .replace("@INC_ROW_FIELDS@", INC.INC_ROW_FIELDS).replace("@INC_ST_FIELDS@", INC.INC_ST_FIELDS)
          .replace("@INC_C1@", INC.INC_C1).replace("@INC_C2@", INC.INC_C2))

SPECIAL_BITS = {
    "I0BR": 0, "I07O": 1, "I0JO": 2, "I0QT": 3, "tlum": 4, "I0JA": 5, "I096": 6, "I03C": 7, "I00L": 8,
    "I00Y": 9, "I07P": 10, "I048": 11, "I0FW": 12, "I0AV": 13, "I0QN": 14, "I0OH": 15, "I06B": 16, "I05W": 17,
    "I0R5": 18, "I0R6": 19, "I0R7": 20, "I0R8": 21, "I0UN": 22, "I07Y": 23, "I055": 24,
}
TALENT_BITS = {
    "I09Q": 0, "I0LC": 1, "I0L8": 2, "I0LA": 3, "I0LB": 4, "I0LD": 5, "I0L9": 6, "I0LF": 7, "I086": 8,
    "I05T": 9, "I0FI": 10, "I0LE": 11, "I057": 12, "I0OK": 13, "I0OL": 14, "I0OM": 15, "I05Z": 16,
    # IGNORED_TALENTS (talent pages, Blood Rush): no effect on the fight
    "I078": 20, "I0MD": 21, "I0MC": 22,
}
GLYPH_BITS = {"I0H3": 20, "I0EN": 17, "I0H4": 18, "I0HB": 19, "I0H5": 16, "I0AV": 0, "I0JA": 1, "I07B": 2, "I0EK": 3, "I0HC": 4, "I0OF": 5, "I0EJ": 6, "I0GZ": 7, "I0H0": 8,
              "I0OH": 9, "I0H6": 10}
NO_EFFECT = frozenset()
SPECS = {"bone": 0, "blood": 1, "essence": 2}
NNEG = 32

# Part B (2026-12-08): the incoming layer and the direct path (per dummy armour / pool / procs), which every build with an
# incoming-layer item, a pool / Voodoo item, armour penetration, Fire Orb, Sulfuras, Voidseeker, Iron Cleaver or the
# Blood Violence glyph takes; Dark Bargain / Blood Sacrifice read the hero's health under the incoming hits.
INCOMING_TALENTS = frozenset({"I0OL", "I057"})
INCOMING_ITEMS = INC.INCOMING_ITEMS
# map fixes of the direct path and item effects the old model lacked (fixtures re-frozen as model_fix): penetration
# only on attacks (I0NT, I0QN), Fire Orb I07O, Sulfuras I0BR, Voidseeker I07Y, Iron Cleaver I055, the layer's items
MODEL_FIX_ITEMS = frozenset({"I07W", "I08P", "I06O", "I041", "I0DC", "ram1", "I0P2", "I0FF", "I0HH", "I09E", "I0HR",
                             "I06K", "I07U", "I0BR", "I07O", "I07Y", "I055", "I0NT", "I0QN", "lgdh", "I08J"})
MODEL_FIX_GLYPHS = frozenset({"I0H6"})

# Level-15 Necromancer O00H (map 2.5.2c), moved from the removed sunken_sim.necromancer model
LEVEL = 15
BASE_STR = int(14 + (LEVEL - 1) * 1.4)  # O00H ustr/ustp
BASE_AGI = int(10 + (LEVEL - 1) * 1.0)  # uagi (uagp missing in the w3u: 1.0 from a level-6 fit)
BASE_INT = int(26 + (LEVEL - 1) * 2.6)  # uint/uinp
BASE_HP = 230.0
BASE_MANA = 175.0


def level_stats(LEVEL: int) -> list:
    """[INT, STR, AGI] of the hero's sheet without items at a level."""
    BASE_STR = int(14 + (LEVEL - 1) * 1.4)
    BASE_AGI = int(10 + (LEVEL - 1) * 1.0)
    BASE_INT = int(26 + (LEVEL - 1) * 2.6)
    return [float(BASE_INT), float(BASE_STR), float(BASE_AGI)]


HERO_CLASS = "Necromancer"
WHITE_BASE = 14.0  # O00H ua1b 13 + 1d1
SWING = 1.85  # O00H ua1c
TALENT_NAMES = {
    "I09Q": "Blood Bomb", "I0LC": "Swift Harvest", "I0L8": "Sanguine Fury", "I0LA": "Gravedigger",
    "I0LB": "Skeletal Archer", "I0LD": "Essence from Blood", "I0L9": "Serration", "I0LF": "Reaper of Souls",
    "I086": "Executor's Swing", "I05T": "Blood Reaper", "I0FI": "Hour of the Dead", "I0LE": "Life from Death",
    "I057": "Blood Sacrifice", "I0OK": "Call of the Grave", "I0OL": "Dark Bargain", "I0OM": "Bloody Scythe",
    "I05Z": "Lord of the Dead",
}
# Pages are UI; Blood Rush is damage reduction only (before Part B a dummy dealt no damage).
IGNORED_TALENTS = frozenset({"I0MD", "I0MC", "I078"})


def necromancer_tables(space, items, sources) -> dict:
    """class_cl.character_tables (intellect primary) with the Necromancer per-piece columns."""
    import re

    from sunken_sim import pressure, shadow

    if shadow.LEVEL != LEVEL:
        raise ValueError("kernel constants assume the level-15 necromancer")
    if (shadow.CAST_POINT, shadow.CAST_BACKSWING, pressure.STR_HP) != (0.15, 0.30, 15.0):
        raise ValueError("kernel constants assume cast 0.15 + 0.30 and 15 health per strength")
    AP.check()
    t = C.character_tables(space, items, sources, SPECIAL_BITS, TALENT_BITS, GLYPH_BITS, NO_EFFECT,
                           [*level_stats(C.hero_level()), float(BASE_HP)],
                           "Necromancer")
    pieces = space.pieces
    n = len(pieces)
    fold = t["fold"].reshape(n, 2, C.NF).copy()
    pal = np.zeros((n, NPAL), dtype=np.float64)
    cv = shadow._copy_value
    for i, piece in enumerate(pieces):
        item = items[piece.code]
        code = item.rawcode
        for state, first in ((0, True), (1, False)):
            fold[i, state, 13] = cv(code, "haste", item.haste, first) / 100
        health = C.health_lines(item.tip)
        pet = [int(raw) / 100.0 for raw in re.findall(r"\+(\d+)% Pet Damage\b", item.tip)]
        if any(v == 0.0 for v in health + pet):
            raise ValueError(f"{code}: a zero Health / Pet Damage line")
        pal[i] = [
            shadow.MAGICAL_ADDS.get(code, 0.0),
            shadow.PHYSICAL_ADDS.get(code, 0.0),
            item.source_pct / 100.0,
            item.damage_pct / 100.0 - item.source_pct / 100.0,
            1.0 if (code in shadow.MAGICAL_ADDS or code in shadow.PHYSICAL_ADDS) else 0.0,
            shadow.item_luck(item),
            *C.pad(health, 0.0, "health", code),
            *C.pad(pet, 0.0, "pet damage", code),
        ]
    t["fold"] = np.ascontiguousarray(fold.reshape(-1))
    t["pal"] = np.ascontiguousarray(pal.reshape(-1))
    # negative armour (armour penetration above the dummy's 15): the Python value itself
    t["negt"] = np.asarray([shadow.armor_taken(float(-k)) for k in range(1, NNEG + 1)], dtype=np.float64)
    t.update(INC.inc_tables(space, items))
    return t


class NecromancerCL(C.ExactCL):
    hero = "necromancer"
    POLICIES = {"bone": 4, "blood": 4, "essence": 2}
    PYTHON = False  # sunken_sim.necromancer fight model removed 2026-12-07: fixtures + report mode
    KERNEL = KERNEL
    SPECS = SPECS
    TALENT_BITS = TALENT_BITS
    GLYPH_BITS = GLYPH_BITS
    NO_EFFECT = NO_EFFECT
    KEY_FREE = ()  # no timeline cache: every ESC trial is its own fight
    SOURCE_NAMES = ("Автоатака", "Corpse Explosion (пассив)", "Grim Scythe (пассив)", "Grim Scythe",
                    "Bloody Scythe (взрыв)", "Corpse Explosion", "Tombstone (аура)", "Скелеты (Raise Dead/Tombstone)",
                    "Skeletal Archer", "Assassin (Lord)", "Executor (Lord)", "Mage (Lord)", "Executor (эхо)", "Serration",
                    "Blood Bomb (взрыв скелета)", "Teeth", "Всплеск огня", "Sulfuras", "Sulfuras (удар)",
                    "Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard", "Bloodlord's Regalia",
                    "Ice Cleaver", "Dark Ranger's Longbow", "Saberclaws", "Glyph of Blood Violence", "Sigil of Al'ar",
                    "Black Raven", "Signet of the Swarm", "Signet of the Swarm (DISEASE)", "Crown of the Scourgelord",
                    "Sinister Deathblade", "Dinokeeper's Warmace", "Shugi's Swimsuit") + INC.EX_SOURCES
    ACTION_NAMES = ("Grim Scythe", "Corpse Explosion", "Tombstone", "Transfusion", "Teeth")
    STAT_KEYS = ("str", "agi", "int", "potency", "mastery", "damage", "crit", "rating", "haste", "attack_speed",
                 "magic_add", "phys_add", "armor_pen", "cd_temp", "flat_cdr", "luck", "mana_max", "mana_regen",
                 "auto_pct", "attack_potency", "spell_mult", "spell_crit", "galactic", "glass", "cast_stun_lock", "hp",
                 "pet_damage", "summon_crit", "summon_rating")
    BOOL_STATS = ()  # necromancer.stats_of keeps 1.0 / 0.0
    NSRC, MAXA = 43, 160
    TABLE_KEYS = ("dp0", "dp1", "count_without", "total", "npieces", "pkind", "pamp", "fold", "uniq", "pmask", "psrc",
                  "pal", "base", "negt", "pimask", "pinc")
    SCALARS = {"count_without": np.int64, "total": np.int64, "npieces": np.int32}

    @staticmethod
    def module():
        raise RuntimeError("necromancer: the Python fight model was removed (2026-12-07)")

    def tables(self, space, items, sources):
        return necromancer_tables(space, items, sources)

    def timeline_key(self, build):
        # the removed necromancer model had no timeline cache: every ESC point is its own fight
        from dataclasses import fields

        return tuple((f.name, getattr(build, f.name)) for f in fields(build) if f.name.endswith("_points"))


oracle = C.oracle
parity = C.parity
parity_full = C.parity_full
random_builds = C.random_builds
self_check = C.self_check
