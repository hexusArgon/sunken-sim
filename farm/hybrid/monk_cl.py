"""Exact float64 OpenCL kernel for Monk fights (Windwalker, Brewmaster, Mistweaver).

One work-item scores one fight: unrank the six items (or take explicit pieces), fold the sheet like the
removed ``sunken_sim.monk.stats_of`` (strength primary, Inner Harmony, Frenzied Assault) and run
all 24 rotation policies of the removed ``monk.simulate`` (hold x plain_mist x brew_first), keeping the
best (``dps > best + 1e-9``), with Ledger sums in insertion order (eight seeded sources, then
Sulfuras / Sulfuras echo in order of first write). Windwalker Power Strike echoes are a
small (time, chance) queue popped in tuple order; Battle Frenzy / Silent Messenger:
farm.hybrid.attack_procs_cl.

The Python model had no timeline cache, so every row is its own fight. Report mode (-DREPORT=1) keeps the
best policy's sources in Ledger order, casts, mana left and the stat sheet. Negative armour: the host's
shadow.armor_taken table. Rows with more than MAXT targets or an echo queue overflow return a non-zero
status (no Python fallback: the model was removed 2026-12-04, frozen fights in farm/hybrid/fixtures/monk.json).
Host side: farm.hybrid.class_cl.
"""

from __future__ import annotations

import numpy as np

from farm.hybrid import attack_procs_cl as AP
from farm.hybrid import class_cl as C
from farm.hybrid import incoming_cl as INC

NPAL = 10

KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

#ifndef TALENTS
#define TALENTS 1
#endif
/* spec: 0 windwalker, 1 brewmaster, 2 mistweaver (A040 levels 1 / 2 / 3) */
#ifndef SPEC
#define SPEC 0
#endif
#define SP_WW (SPEC == 0)
#define SP_BREW (SPEC == 1)
#define SP_MW (SPEC == 2)
/* REPORT 1: the report kernel also keeps the best policy's final state (sources in Ledger order, casts, mana) */
#ifndef REPORT
#define REPORT 0
#endif
#define MAXA 160
#define CLS_INT_HERO 0  /* Strength hero: the model heal comes from an ally */
#define CLS_AGI_HERO 0
#ifndef LEVEL
#define LEVEL 15.0  /* the build option of farm.hybrid.class_cl.level_opts */
#endif
@INC_HEAD@
/* INC_OFF 1 (tests only): no incoming hits and no hero health, as before 2026-12-04 */
#ifndef INC_OFF
#define INC_OFF 0
#endif
#define BS 8
#define MAXSG 64   /* Stagger contributions alive (5 s each) */
#define NEV 12     /* evasion components: (Celestial attacks, empowered Niuzao attacks) since the last evade */

#define FIGHT 30.0
#define CAST_POINT 0.15
#define CAST_BACKSWING 0.30
#define MAXE 6
#define NF 15
#define NU 48
#define NP 11
#define NPAL 10
#define NSRC 33
#define NOT_PLAYED 200
#define ALL_POLICIES 0xFFFFFFu
#ifndef MAXT
#define MAXT 10  /* class_cl.target_opts: 8 unless the fight has more targets */
#endif
#define MAXQ 8
#define RANK 1.0
#define FAR 300.0
#define NNEG 32  /* shadow.armor_taken(-k), k = 1..NNEG, filled by the host */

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
#define S_GAZE (1UL<<14)
#define S_WARS (1UL<<15)
#define S_SILM (1UL<<16)
#define S_VOID (1UL<<17)   /* Voidseeker Hood I07Y: Magical Type damage ignores 2 armour */
#define S_ICLV (1UL<<18)   /* Iron Cleaver I055: Physical Type damage ignores 3 armour */
#define S_SCEP (1UL<<19)   /* Scepter of Niuzao I0U9: Fortifying Brew heals 40% of Stagger and clears it */
#define S_BLOOM (1UL<<20)  /* Mistweaver's Bloom I0UB: Renewing Mist 8 s, its heal x 1.15 */
#define S_PADS (1UL<<21)   /* Shoulderpads I0UD: Renewing Mist heals 3 x its tick at once */

#define T_AXUEN (1u<<0)
#define T_ANIU (1u<<1)
#define T_ACHI (1u<<2)
#define T_MART (1u<<3)
#define T_FOF (1u<<4)
#define T_WAY (1u<<5)
#define T_INNER (1u<<6)
#define T_LEGACY (1u<<7)
#define T_FRENZ (1u<<8)
#define T_JAB (1u<<9)
#define T_FLURRY (1u<<10)
/* healing / incoming-hit talents (counted since 2026-12-04; bits kept from the Part-A masks) */
#define T_AYULON (1u<<22)  /* Avatar of Yu'lon I0U7 */
#define T_EXPEL (1u<<23)   /* Expel Harm I0L2 */
#define T_COMING (1u<<24)  /* Coming of Yu'lon I0PN */
#define T_SHADO (1u<<26)   /* Shado-Pan Teachings I09U */
#define T_RISING (1u<<27)  /* Rising Mist I04Y */
#define T_TIGER (1u<<28)   /* Tigereye Brew I0KY */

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

/* Ledger: eight seeded sources, then the rest in order of first write */
#define N_AUTO 0
#define N_FB 1
#define N_PS 2
#define N_PSW 3
#define N_CEL 4
#define N_WT 5
#define N_WRATH 6
#define N_FIRE 7
#define N_SPLASH N_FIRE
#define N_SULF 8
#define N_ECHO 9
/* incoming-hit sources (farm/hybrid/incoming_cl.py) */
#define N_REFL 10
#define N_SUNS 11
#define N_SOD 12
#define N_EVADE 13
#define N_BLOOD 14
#define N_ICE 15
#define N_LBOW 16   /* Dark Ranger's Longbow arrows */
#define N_TIGER 17  /* Tigereye Brew: Fist of the White Tiger counter attack */
#define N_SABER 18  /* Saberclaws I06K dummy */
#define N_BV 19  /* Glyph of Blood Violence I0H6 */
#define N_SIGIL 20  /* Sigil of Al'ar I09E */
#define N_RAVEN 21  /* Black Raven I0HR */
#define N_SWARM 22  /* Signet of the Swarm I07W periodic */
#define N_SWARMD 23  /* Signet of the Swarm DISEASE proc */
#define N_SCOURGE 24  /* Crown of the Scourgelord I041 */
#define N_DBLADE 25  /* Sinister Deathblade ram1 */

/* armour kinds (ArmorDamage_Increase): item penetration only on attacks (the auto attack, the Fortifying Brew attack
 * and the counter attack, ATTACK_TYPE_SIEGE / hero); the Monk's spells are ATTACK_TYPE_NORMAL (Spells) */
#define P_PLAIN 0   /* untyped, ENHANCED */
#define P_MAG 1     /* Magical Type spells: Voidseeker Hood */
#define P_ATK 2     /* attacks: item penetration + Iron Cleaver */
#define P_PHYS 3    /* Physical Type spells: Iron Cleaver */

/* stances / avatars */
#define X_NONE 0
#define X_XUEN 1
#define X_CHIJI 2
#define X_NIUZAO 3
#define X_YULON 4

/* keys, monk order ("ps", "cw", "fb", "rm") */
#define K_PS 0
#define K_CW 1
#define K_FB 2
#define K_RM 3

typedef struct {
  double str, agi, intel, potency, mastery, damage, crit, rating, haste, aspd;
  double magic_add, phys_add, armor_pen, spell_mult, auto_pct, attack_potency, cd_temp, flat_cdr, increase;
  double luck, mana_max, mana_regen, cast_lock, hp;
  double cast_refund, cast_refund_flat, cast_refund_mastery, attack_mana, attack_mana_pct, attack_mana_crit, damage_mana_pct;
  double ex_thr[MAXE], ex_pct[MAXE];
  int nexec, targets, glass, spell_crit;
  uint tmask, gmask;
  ulong mask;
  __global const double* negt;
  int pool_on;
@INC_ROW_FIELDS@
  int only;  /* play this policy alone (class_cl.ExactCL.bare), -1 = all */
} Row;

typedef struct {
  double src[NSRC]; int ord[NSRC]; int nord; ulong seen;
  double q_w[MAXQ], q_c[MAXQ]; int qn;
  double nxt[4];
  double mana, mana_time, ps_buff_until, wrath_until, fof, bx_until, by_until, taken;
  double strength, agility, mastery_i;
  int stance, emp, jab, fb_attack, avatar, ps_avatar, armed, status, targets;
  uint policy, same;  /* this policy's bit; the policies that have made the same choices so far */
  AP ap;
  double lm;
  double tk[4], tk2[4], tk4[4];  /* armour factor by kind; with Apocalypse's -2 / -4 */
  double ch_e[MAXT][BS + 1], ch_m[MAXT][BS + 1]; int ch_n[MAXT]; double ch_t[MAXT], ch_lo[MAXT];  /* Chill */
  double sg, sg_e[MAXSG], sg_v[MAXSG]; int sg_n;  /* Stagger: amount, contributions to take back 5 s later */
  int ev_c[2 * NEV + 2], ev_e[2 * NEV + 2]; double ev_w[2 * NEV + 2], ev_f[2 * NEV + 2]; int ev_n;
  double ev_m, ev_p, ev_a, ev_b;  /* evasion components */
  double b05x_from, b05x_until;  /* Fortifying Brew A0IL roar buff B05X (evasion x 1.5) */
  double rm_from, rm_until;      /* Renewing Mist buff B014 on the monk */
  double last_crits;             /* critical share of the last attack_hit */
@INC_ST_FIELDS@
#if REPORT
  double act_t[MAXA]; int act_id[MAXA]; int nact;
#endif
} St;

/* actions: Power Strike, Celestial Wrath, Fortifying Brew, Renewing Mist (host ACTION_NAMES, ids = K_*) */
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

/* shadow.armor_taken(a): the host's table for whole negative armour, the formula otherwise */
double hm(const Row* r, double a) {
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

#define CLS_ON_CODE 1
@INC_C1@
/* defined after the class hooks (INC_C2) */
void attack_heal(const Row* r, St* s, double now, double dealt);
void taken_event(const Row* r, St* s, double now, double m, double axe);
void inc_ice(const Row* r, St* s, int t, double now, double w, int freeze);

/* Mastery_Stat (an integer) with the expected Seal of the Black Empire stacks */
double mast_i(const Row* r, const St* s) {
  return (double)(int)r->mastery + ((r->imask & I_SEAL) ? seal_mean(s) : 0.0);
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

int pay(const Row* r, St* s, double cost, double now) {
  recover(r, s, now);
  if (s->mana < cost) return 0;
  s->mana -= cost;
  gain_mana(r, s, cost * r->cast_refund + r->cast_refund_flat + r->cast_refund_mastery * MAST(r, s));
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

/* Ancient Voodoo Doll: the debuffs on dummy t the kernel tracks (Chill) */
double cls_buffs(const Row* r, St* s, int t, double now) {
  return ((r->imask & (I_FORB | I_ICLE)) || INC2(r, I2_COLD)) ? CH_MASS(s, t, now) : 0.0;
}

/* DamageIncrease_Amount on dummy t: Inner Harmony + the incoming layer (Giantsbane reads the real armour 15) */
double pool_m(const Row* r, St* s, int t, double now) {
  if (!r->pool_on) return 1.0 + r->increase;
  return pool_of(r, s, t, now, 15.0) + r->increase;
}

double haste_at(const Row* r, const St* s, double now) {
  return r->haste + ((now < s->by_until) ? 0.18 : 0.0);
}

double cooldown_of(double base, double haste, const Row* r) {
  double v = (base * r->cd_temp - (r->flat_cdr + inc_flat(r, base)) - 0.0) / (1.0 + haste);
  return (v > 0.5) ? v : 0.5;
}

/* type bonus x DamageIncrease pool of dummy t (PreDamage_Increase) */
double typed(const Row* r, St* s, int magical, double now, int t) {
  double bonus = 1.0 + (magical ? r->magic_add : r->phys_add);
  if (r->mask & S_SULG) bonus += 0.13 + 0.25 * target_hp(now);
  if (magical && (r->mask & S_TLUM)) bonus += 0.05 + 0.005 * MAST(r, s);
  if (r->glass) bonus *= 1.15;
  return bonus * pool_m(r, s, t, now);
}

/* an attack has no damage type: Glass Cannon and the pool (INC_OFF: Physical Type) */
double untyped(const Row* r, St* s, double now, int t) {
  if (INC_OFF) return typed(r, s, 0, now, t);
  return (r->glass ? 1.15 : 1.0) * pool_m(r, s, t, now);
}

void cut_wrath(const Row* r, St* s, double crits, double now) {
  if ((r->mask & S_WARS) && crits > 0.0 && s->nxt[K_CW] > now) {
    double v = s->nxt[K_CW] - 0.30 * crits;
    s->nxt[K_CW] = (v > now) ? v : now;
  }
}

/* Fists of Fury (OnDamage_Heroes / Healing): 10% of the Monk's magical damage and healing, at most 50 x level */
void fof_gain(const Row* r, St* s, double amount) {
  if (TM(r, T_FOF)) {
    double v = s->fof + 0.10 * amount;
    s->fof = (v < 50.0 * LEVEL) ? v : 50.0 * LEVEL;
  }
}

/* magical spell damage from the Monk on dummy t; returns dealt per hit */
/* the armour factor of kind k on dummy t: Apocalypse's faerie fires mix the -2 / -4 armour states in */
double tkt_a(const Row* r, const St* s, int k, int t, double now) {
  if (!(r->imask & I_APOC)) return s->tk[k];
  double w2, w4;
  inc_apoc_w(r, s, t, now, &w2, &w4);
  return (1.0 - w2 - w4) * s->tk[k] + w2 * s->tk2[k] + w4 * s->tk4[k];
}
double tkt(const Row* r, const St* s, int k, int t, double now) { return inc_arm(r, t, tkt_a(r, s, k, t, now)); }

double magic_on(const Row* r, St* s, int name, double raw, double now, double count, int t) {
  double amount = (raw + r->potency) * typed(r, s, 1, now, t);
  double crits = 0.0;
  if (r->spell_crit) {
    amount *= crit_factor(r->crit, r->spell_mult + r->rating);
    crits = chance01(r->crit / 100.0) * count;
  }
  double dealt = amount * INC_MALLET(r, 0) * tkt(r, s, P_MAG, t, now) * exec_factor(r, now);
  add_src(s, name, dealt * count);
  inc_apoc(r, s, t, now, 1, count);
  inc_bv(s, t, now, count);
  note_damage_mana(r, s, count);
  if (TM(r, T_FOF)) {
    double v = s->fof + 0.10 * dealt * count;
    s->fof = (v < 50.0 * LEVEL) ? v : 50.0 * LEVEL;
  }
  if (s->hp_on) inc_dealt(r, s, now, dealt, count);
  (void)crits;  /* Warstaff of Chi'Ji: attack crits only (IsDamageAttack) */
  return dealt;
}

double magic(const Row* r, St* s, int name, double raw, double now, double count) {
  return magic_on(r, s, name, raw, now, count, 0);
}

/* the same spell on every dummy: one product when no pool entry reads the dummy, else dummy by dummy */
void magic_all(const Row* r, St* s, int name, double raw, double now) {
  if (!r->pool_on && !(r->imask & I_APOC) && !r->x_arm_on) { magic_on(r, s, name, raw, now, (double)s->targets, 0); return; }
  for (int t = 0; t < s->targets; t++) magic_on(r, s, name, raw, now, 1.0, t);
}

/* physical attack through PreDamage_Increase on dummy t: FoF add, crit, Red Crane */
double dcs(const Row* r, const St* s);
double attack_hit(const Row* r, St* s, int name, double raw, double now, int red_crane, double potency_scale, int t) {
  if (!INC_OFF && name != N_AUTO) {  /* code attacks: Predaplant Thorn and the Blood of the Seraph too */
    potency_scale = r->attack_potency;
    if (r->imask & I_SERA) raw += 0.01 * s->hp_max;
  }
  double amount = raw + r->potency * potency_scale;
  if (s->fof > 0.0) { amount += s->fof; s->fof = 0.0; }
  amount *= untyped(r, s, now, t) * (1.0 + atk_inc(r, s, now));
  double chance = r->crit;
  double rating = 2.0 + r->rating;
  double crits;
  if (red_crane) {
    amount *= (1.0 + chance / 100.0) * rating;
    crits = 1.0;
  } else {
    amount *= crit_factor(chance, rating);
    crits = chance01(chance / 100.0);
  }
  double dealt = amount * INC_MALLET(r, 0) * tkt(r, s, P_ATK, t, now) * exec_factor(r, now);
  add_src(s, name, dealt);
  if (INC_OFF) inc_apoc(r, s, t, now, 0, 1.0);
  inc_bv(s, t, now, 1.0);
  note_damage_mana(r, s, 1.0);
  cut_wrath(r, s, crits, now);
  s->last_crits = crits;
  if (s->hp_on) inc_dealt(r, s, now, dealt, 1.0);
  { int oc = s->code_at; if (name != N_AUTO) s->code_at = 1;
  inc_on_attack(r, s, t, now, 1.0, red_crane ? 100.0 : chance, rating, s->strength, dcs(r, s));
  s->code_at = oc; }
  if (name != N_AUTO) inc_code(r, s, t, now, 1.0, chance, rating, dealt, 0);
  return dealt;
}

/* ---- Stagger (StaggerCalculation, OnDamageEvent 4.01): every damage taken adds D x (1 / (1 - r) - 1), taken back
 * 5 s later (at least 0); the Stagger_Periodic dummy (an enemy unit) deals 20% of it to the Monk every second ---- */
void sg_expire(St* s, double now) {
  int k = 0;
  while (k < s->sg_n && s->sg_e[k] <= now) {
    double v = s->sg - s->sg_v[k];
    s->sg = (v <= 0.0) ? 0.0 : v;
    k++;
  }
  if (k > 0) {
    for (int i = k; i < s->sg_n; i++) { s->sg_e[i - k] = s->sg_e[i]; s->sg_v[i - k] = s->sg_v[i]; }
    s->sg_n -= k;
  }
}

/* GetStaggerReduction: 0.25 + 0.003% of max HP (Brewmaster 0.005%) */
#define STAGGER_R(s) (0.25 + (SP_BREW ? 0.00005 : 0.00003) * (s)->hp_max)
/* ArmorDamage_Reduce takes r of the damage off (the Monk loses 1 - r of it at once), StaggerCalculation stores
 * D x (1 / (1 - r) - 1) of the reduced D = r of the incoming damage x (user decision 2026-12-04: as on the map; x = the
 * dummy hit of 5% max HP, no other reduction modelled) */
#define CLS_TAKEN_SCALE(r, s) (1.0 - STAGGER_R(s))
void stagger_add(const Row* r, St* s, double now, double x) {
  if (x <= 0.0) return;
  (void)r;
  sg_expire(s, now);
  double red = STAGGER_R(s);
  double d = x * (1.0 - red);
  double c = d * ((1.0 / (1.0 - red)) - 1.0);
  s->sg += c;
  double until = now + 5.0;
  if (s->sg_n > 0 && s->sg_e[s->sg_n - 1] == until) s->sg_v[s->sg_n - 1] += c;
  else if (s->sg_n < MAXSG) { s->sg_e[s->sg_n] = until; s->sg_v[s->sg_n] = c; s->sg_n++; }
  else s->sg_v[s->sg_n - 1] += c;  /* full: taken back with the latest one */
}

void stagger_scale(St* s, double now, double f) {
  sg_expire(s, now);
  s->sg = s->sg * f;
}

/* ---- evasion (PreDamage_Reduce, A0IL rank 1): FortifyingBrew_Passive = 4% + 2% + 0.1% x AGI (Brewmaster + 4% +
 * 0.2% x Mastery), x 1.5 under the Fortifying Brew roar B05X; every Celestial attack since the last evade multiplies
 * the hit chance by (1 - 0.5 x passive), every empowered Niuzao attack by (1 - passive). The counts are a distribution
 * (components (c, e, mass)); an evade resets them. ---- */
double fb_passive(const Row* r, const St* s) {
  double p = (0.04 + 0.02 * 1.0) + (0.10 * (double)(int)r->agi) / 100.0;
  if (SP_BREW) p = p + (0.04 + (0.01 / 5.0) * mast_i(r, s));
  return p;
}

/* the factors (1 - 0.5 p)^c (1 - p)^e of the components for the current passive p (it moves only with the Seal of the
 * Black Empire's Mastery) */
void ev_refresh(const Row* r, St* s) {
  double p = fb_passive(r, s);
  if (p == s->ev_p) return;
  s->ev_p = p; s->ev_a = 1.0 - 0.50 * p; s->ev_b = 1.0 - p;
  for (int k = 0; k < s->ev_n; k++) {
    double f = 1.0;
    for (int i = 0; i < s->ev_c[k]; i++) f *= s->ev_a;
    for (int i = 0; i < s->ev_e[k]; i++) f *= s->ev_b;
    s->ev_f[k] = f;
  }
}

/* above NEV components the lightest one joins its nearest neighbour (counts) */
void ev_cap(St* s) {
  int n = s->ev_n;
  while (n > NEV) {
    int lo = 0;
    for (int i = 1; i < n; i++) if (s->ev_w[i] < s->ev_w[lo]) lo = i;
    int best = (lo == 0) ? 1 : 0, dist = 1 << 30;
    for (int i = 0; i < n; i++) {
      if (i == lo) continue;
      int d = abs(s->ev_c[i] - s->ev_c[lo]) + abs(s->ev_e[i] - s->ev_e[lo]);
      if (d < dist) { dist = d; best = i; }
    }
    s->ev_w[best] += s->ev_w[lo];
    n--;
    s->ev_c[lo] = s->ev_c[n]; s->ev_e[lo] = s->ev_e[n]; s->ev_w[lo] = s->ev_w[n]; s->ev_f[lo] = s->ev_f[n];
  }
  s->ev_n = n;
}

/* with probability q one more Celestial attack (dc) / empowered Niuzao attack (de) */
void ev_shift(const Row* r, St* s, int dc, int de, double q) {
  if (q <= 0.0 || !s->hits_on) return;
  ev_refresh(r, s);
  double m = (dc ? s->ev_a : 1.0) * (de ? s->ev_b : 1.0);
  int n = s->ev_n;
  if (q >= 1.0) {
    for (int i = 0; i < n; i++) { s->ev_c[i] += dc; s->ev_e[i] += de; s->ev_f[i] *= m; }
    return;
  }
  for (int i = 0; i < n; i++) {
    double w = s->ev_w[i];
    s->ev_w[i] = w * (1.0 - q);
    int c = s->ev_c[i] + dc, e = s->ev_e[i] + de;
    int k = -1;
    for (int j = 0; j < s->ev_n; j++) if (s->ev_c[j] == c && s->ev_e[j] == e) { k = j; break; }
    if (k >= 0) s->ev_w[k] += w * q;
    else { int t = s->ev_n++; s->ev_c[t] = c; s->ev_e[t] = e; s->ev_w[t] = w * q; s->ev_f[t] = s->ev_f[i] * m; }
  }
  ev_cap(s);
}

double cls_hit(const Row* r, St* s, double now) {
  ev_refresh(r, s);
  double p = s->ev_p;
  double fbe = (now >= s->b05x_from && now < s->b05x_until) ? p * 1.50 : p;
  double f = 0.0;
  for (int k = 0; k < s->ev_n; k++) f += s->ev_w[k] * s->ev_f[k];
  return (1.0 - fbe) * f;
}

/* an evade of mass m * (1 - hit chance): the counts of the evaded share go back to 0 */
void ev_evade(const Row* r, St* s, double now, double m) {
  ev_refresh(r, s);
  double p = s->ev_p;
  double fbe = (now >= s->b05x_from && now < s->b05x_until) ? p * 1.50 : p;
  double back = 0.0;
  int z = -1;
  for (int k = 0; k < s->ev_n; k++) {
    double h = (1.0 - fbe) * s->ev_f[k];
    double moved = s->ev_w[k] * m * (1.0 - h);
    s->ev_w[k] -= moved;
    back += moved;
    if (s->ev_c[k] == 0 && s->ev_e[k] == 0) z = k;
  }
  if (back <= 0.0) return;
  if (z >= 0) { s->ev_w[z] += back; return; }
  int t = s->ev_n++;
  s->ev_c[t] = 0; s->ev_e[t] = 0; s->ev_w[t] = back; s->ev_f[t] = 1.0;
  ev_cap(s);
}

/* ---- the Monk's healing (Trig_Healing, healer = target = the Monk); it also feeds Fists of Fury ---- */
void monk_heal(const Row* r, St* s, double amount, double count) {
  if (s->hp_on && amount > 0.0 && count > 0.0) heal_mod(r, s, amount, count, 1, 1, 1);
}

/* SetRenewingMistHeal on the Monk (rank 1): (20 + 0.25 STR + 0.5% max HP [x 2 Expel Harm]) x (1 + 0.5% INT);
 * Rising Mist x 1.5 on 40% x Luck; Mistweaver's Bloom x 1.15 */
double rm_amount(const Row* r, const St* s) {
  double base = 10.0 + 10.0 * 1.0;
  double ints = 0.25 * (double)(int)r->str;
  double hps = 0.005 * s->hp_max;
  if (TM(r, T_EXPEL)) hps = hps * 2.00;
  double a = (base + ints + hps) * (1.00 + 0.005 * (double)(int)r->intel);
  if (TM(r, T_RISING)) a = a * (1.0 + 0.5 * chance01(0.40 * s->lm));
  if (r->mask & S_BLOOM) a = a * 1.15;
  return a;
}

/* one run of Renewing_Mist_Periodic on the Monk (frac 0.40 for a Celestial attack), weight q; Mistweaver heals twice
 * on (5 + 0.8 x Mastery)%; Expel Harm: Stagger x 0.96 per heal */
void rm_tick(const Row* r, St* s, double now, double frac, double q) {
  if (q <= 0.0 || !(now >= s->rm_from && now < s->rm_until)) return;
  double p2 = SP_MW ? chance01((5.00 + 0.80 * mast_i(r, s)) / 100.0) : 0.0;
  if (s->hp_on) monk_heal(r, s, rm_amount(r, s) * frac, q * (1.0 + p2));
  if (TM(r, T_EXPEL) && s->hits_on) stagger_scale(s, now, 1.0 - q + q * ((1.0 - p2) * 0.96 + p2 * 0.96 * 0.96));
}

/* Wrath of Yu'lon on the Monk: 30 + 1.5 STR + 2 INT (x 0.5 from Coming of Yu'lon) */
void wrath_yulon(const Row* r, St* s, int halved) {
  double h = 30.00 + ((1.50 * (double)(int)r->str) + (2.00 * (double)(int)r->intel));
  if (halved) h = h * 0.50;
  monk_heal(r, s, h, 1.0);
}

/* GetPowerStrikeDamage; Shado-Pan Teachings (not on the Windwalker echo) takes 18% of Stagger into it, with
 * probability w (a counter attack) */
double ps_damage_w(const Row* r, St* s, double now, double w) {
  double value = (60.0 * RANK + 1.0 * s->strength) * (1.0 + 0.005 * s->agility);
  if (SP_WW) value *= 1.05 + 0.008 * (s->mastery_i + ((r->imask & I_SEAL) ? seal_mean(s) : 0.0));
  if (TM(r, T_SHADO) && s->hits_on && w > 0.0) {
    sg_expire(s, now);
    double keep = (w >= 1.0) ? 0.82 : 1.0 - 0.18 * w;
    double sh = s->sg - s->sg * keep;
    s->sg = s->sg * keep;
    value = value + sh;
  }
  return value;
}

double ps_damage(const Row* r, St* s, double now) { return ps_damage_w(r, s, now, 1.0); }

void white_tiger(const Row* r, St* s, double amount, double now) {
  magic_all(r, s, N_WT, 2.0 * amount, now);
}

void power_strike(const Row* r, St* s, double now, int proc, double weight) {
  double damage = proc ? ps_damage_w(r, s, now, 0.0) : ps_damage(r, s, now);
  if (proc) damage *= 0.50;
  else if (SP_WW) {
    if (s->qn >= MAXQ) { if (!s->status) s->status = 5; }
    else { s->q_w[s->qn] = now + 0.50; s->q_c[s->qn] = chance01(0.40 * (1.0 + r->luck)); s->qn++; }
  }
  if (s->ps_avatar == X_CHIJI && !proc) {
    s->ps_avatar = X_NONE;
    white_tiger(r, s, 0.15 * damage, now);
    damage *= 1.40;
  }
  if (proc) magic(r, s, N_PSW, damage, now, weight);
  else magic(r, s, N_PS, damage, now, 1.0);
  if (!proc && s->ps_avatar == X_YULON) {
    /* Avatar of Yu'lon: two runs of Renewing_Mist_Periodic */
    rm_tick(r, s, now, 1.0, 1.0);
    rm_tick(r, s, now, 1.0, 1.0);
  }
  if (!proc && s->ps_avatar == X_NIUZAO) inc_stunned(r, s, 0, now, 1.0, 0.0);  /* the avatar's stun */
  if (!proc && (s->ps_avatar == X_NIUZAO || s->ps_avatar == X_YULON)) s->ps_avatar = X_NONE;
  if ((r->mask & S_GAZE) && !proc) white_tiger(r, s, 0.15 * damage, now);
}

int emp_max(const Row* r) { return TM(r, T_MART) ? 3 : 2; }

void spend_emp(const Row* r, St* s, double now) {
  s->emp -= 1;
  if (s->emp <= 0) { s->emp = 0; s->stance = X_NONE; }
  if (TM(r, T_JAB)) {
    s->jab += 1;
    if (s->jab == 5) { s->jab = 0; power_strike(r, s, now, 0, 1.0); }
  }
}

void set_stance(const Row* r, St* s, int v) { s->stance = v; s->emp = emp_max(r); }

/* PreDamage_Heroes for a Monk attack (weight q = the chance it happens; code attacks never spend empowerments) */
void celestial_w(const Row* r, St* s, double now, int code, double q) {
  if (!(s->stance == X_XUEN || SP_WW)) return;
  double amount = 0.15 * ps_damage_w(r, s, now, q);
  if (s->stance == X_XUEN && !code) {
    spend_emp(r, s, now);
    white_tiger(r, s, amount, now);
  } else if (SP_WW) {
    magic(r, s, N_CEL, amount, now, q);
  }
  if (TM(r, T_FLURRY) && SP_WW) magic(r, s, N_CEL, amount, now, q * chance01(0.40 * (1.0 + r->luck)));
}

void celestial(const Row* r, St* s, double now, int code) { celestial_w(r, s, now, code, 1.0); }

/* the Brewmaster / Niuzao part of PreDamage_Heroes (Celestial attack counts for the evasion; Flurry Strikes 40%) */
void niuzao_counts(const Row* r, St* s, int empowered, double q) {
  if (empowered) ev_shift(r, s, 0, 1, q);
  else if (SP_BREW) ev_shift(r, s, 1, 0, q);
  if (TM(r, T_FLURRY) && SP_BREW) ev_shift(r, s, 1, 0, q * chance01(0.40 * s->lm));
}

void wrath_of_xuen(const Row* r, St* s, double dealt, double now) {
  if (now < s->wrath_until) {
    s->wrath_until = -1.0;
    magic_all(r, s, N_WRATH, 20.0 + 1.0 * s->strength + 0.50 * dealt, now);
  }
}

double dcs(const Row* r, const St* s) { return 14.0 + 0.75 * s->strength + r->damage; }

double attack_interval(const Row* r, St* s, double now) {
  double swing = 1.85 * ((r->mask & S_GALA) ? 1.20 : 1.0);
  double speed = r->aspd + ap_bonus(&s->ap, now);
  if (s->stance != X_NONE) speed += 0.40;
  if (now < s->bx_until) speed += 0.40;
  /* Frenzied Assault reads Mastery_Stat: the Seal of the Black Empire stacks */
  if (TM(r, T_FRENZ) && (r->imask & I_SEAL)) speed += 0.01 * seal_mean(s);
  /* Warlord's Battlemask +28% attack speed 6 s; Bloodhowl base cooldown x (1 - 0.30 x missing health) */
  if (r->imask & I_BMASK) speed += 0.28 * bm_active(s, now);
  speed = ap_speed(speed);
  if (r->imask & I_BHOWL) swing *= 1.0 - (1.0 - hero_ratio(s, now)) * 0.30;
  return swing / (1.0 + speed);
}

double gcd(const Row* r, const St* s, double now) {
  return (TM(r, T_LEGACY) ? 1.0 : 1.5) / (1.0 + haste_at(r, s, now));
}

/* the policies that may cast now, a bit each: hold * 4 + 2 * (no plain mist) + (no brew first) */
uint allowed(const Row* r, const St* s, int key, double now) {
  double cast_time = CAST_POINT + CAST_BACKSWING;
  if (key == K_PS && now < s->ps_buff_until) return 0u;
  if ((key == K_FB || key == K_RM) && s->avatar == X_CHIJI) return 0u;
  uint can = ALL_POLICIES;
  if (s->avatar == X_XUEN && (key == K_RM || key == K_CW) && s->nxt[K_FB] <= now + gcd(r, s, now) + cast_time) {
    if (key == K_RM) return 0u;
    can &= 0xAAAAAAu;  /* brew first waits for the brew */
  }
  if (key == K_RM && !(s->avatar == X_XUEN || s->avatar == X_CHIJI)) can &= 0x333333u;
  if ((s->stance == X_XUEN || s->stance == X_CHIJI) && s->emp > 0) {
    double late = now - s->nxt[key];
    if (late < FIGHT) can &= ~0x00000Fu;
    if (late < 1.4) can &= ~0x0000F0u;
    if (late < 0.7) can &= ~0x000F00u;
    if (emp_max(r) - s->emp < 2) can &= ~0x00F000u;
    if (key == K_FB || key == K_RM) can &= ~0x0F0000u;
  }
  return can;
}

double max3(double a, double b, double c) {
  double m = (b > a) ? b : a;
  return (c > m) ? c : m;
}

/* AfterDamage_Global for a code attack (IsDamageAttack) of the Monk: lifesteal, Red Court, Goredrinker (weight q) */
void code_attack_heal(const Row* r, St* s, double now, double dealt, double q) {
  if (!s->hp_on || q <= 0.0) return;
  s->tnow = now;
  double ls = r->lifesteal;
  if (r->imask & I_BREAV) ls += 0.13;
  else if (r->imask & I_SERA) ls += 0.10;
  double heal = ls * dealt;
  if (r->imask & I_REDC) heal += 10.0 + LEVEL;
  if (r->imask & I_GORE) {
    double part = (0.01 / 2.0) * 5300.0, cap = 0.03 * s->hp_max;
    heal += (part > cap) ? cap : part;
  }
  if (heal >= 1.0 && hero_ratio(s, now) < 1.0) {
    if (r->imask & I_REDC) heal_mod(r, s, heal, q, 1, 1, 1);
    else if (!((r->imask & I_CRIM) && hero_ratio(s, now) > 0.38)) heal_plain(s, heal * q);
  }
}

/* item_dmg of the incoming layer: a damage instance of the Monk per count on dummy t (Potency per instance;
 * magical: the Magical Type bonus, Voidseeker, spell crit, Fists of Fury; untyped: Glass Cannon) and the pool */
void item_dmg(const Row* r, St* s, int name, double raw, int t, double when, int magical_type, double count) {
  const int na = s->noarm;  /* DAMAGE_TYPE_MAGIC: no armour */
  s->noarm = 0;
  if (count <= 0.0 || when >= FIGHT) return;
  double amount = raw / count + r->potency;
  if (magical_type) {
    amount *= typed(r, s, (magical_type == 1) ? 1 : 0, when, t);  /* 2: Physical Type (Blood Violence + Bracers) */
    if (r->spell_crit) amount *= crit_factor(r->crit, r->spell_mult + r->rating);
  } else {
    if (r->glass) amount *= 1.15;
    amount *= pool_m(r, s, t, when);
  }
  double dealt = amount * INC_MALLET(r, magical_type == 0 && INC_HERO_PLAIN(name))
                 * (na ? 1.0 : tkt(r, s, (magical_type == 1) ? P_MAG : (magical_type == 2) ? P_PHYS : P_PLAIN, t, when))
                 * exec_factor(r, when) * count;
  if (dealt != 0.0) add_src(s, name, dealt);
  if (INC_PROC_DMG(name)) inc_bv(s, t, when, count);  /* the hero's item damage */
  note_damage_mana(r, s, count);
  if (magical_type == 1) fof_gain(r, s, dealt);
  if (s->hp_on) inc_dealt(r, s, when, dealt / count, count);
}

/* Coldspine Rod I08P: Chill 4 s with probability p on dummy t (gg_trg_Chill, CC_Hero = the hero): Ice Cleaver and
 * the class's chill effects */
void cls_chill(const Row* r, St* s, int t, double when, double p) {
  inc_ice(r, s, t, when, p, 0);
  bmaybe(CH_ARGS(s, t), when, 4.0, p, p);
}

/* Tigereye Brew (PreDamage_Reduce, an evaded attack on the Monk): 40% x Luck Fist of the White Tiger, a code attack
 * (NextDamageIsAttack, ATTACK_TYPE_SIEGE) of 1 x AGI on the attacker; q = expected counters. It runs PreDamage_Heroes
 * (Celestial attack, Shado-Pan, Brewmaster counts, the Mistweaver mist) and the attack effects (Fists of Fury, crit,
 * Warstaff, Dark Ranger's Longbow, lifesteal); it does not take the Power Strike buff or Wrath of Xuen (not modelled). */
void tiger_counter(const Row* r, St* s, int j, double now, double q) {
  if (q <= 0.0 || now >= FIGHT) return;
  s->tnow = now;
  celestial_w(r, s, now, 1, q);
  niuzao_counts(r, s, 0, q);
  if (SP_MW) rm_tick(r, s, now, 0.40, q);
  double amount = (double)(int)r->agi + r->potency * (INC_OFF ? 1.0 : r->attack_potency)
                  + ((!INC_OFF && (r->imask & I_SERA)) ? 0.01 * s->hp_max : 0.0);
  if (s->fof > 0.0) { amount += s->fof; s->fof = s->fof * (1.0 - q); }
  amount *= untyped(r, s, now, j) * (1.0 + atk_inc(r, s, now));
  double chance = r->crit, rating = 2.0 + r->rating;
  amount *= crit_factor(chance, rating);
  double crits = q * chance01(chance / 100.0);
  double dealt = amount * INC_MALLET(r, 0) * tkt(r, s, P_ATK, j, now) * exec_factor(r, now);
  add_src(s, N_TIGER, dealt * q);
  if (INC_OFF) inc_apoc(r, s, j, now, 0, q);
  inc_bv(s, j, now, q);
  note_damage_mana(r, s, q);
  cut_wrath(r, s, crits, now);
  if (s->hp_on) { inc_dealt(r, s, now, dealt, q); }
  inc_code(r, s, j, now, q, chance, rating, dealt * q, 0);  /* the item effects of the code attack, lifesteal */
  if (r->imask & I_LBOW) inc_longbow(r, s, now, j, q, crits, dcs(r, s), s->targets);
  { int oc = s->code_at; if (1) s->code_at = 1;
  inc_on_attack(r, s, j, now, q, chance, rating, s->strength, dcs(r, s));
  s->code_at = oc; }
}

void cls_on_code(const Row* r, St* s, int t, double when, double own, double echo, double stab, double crit, double dealt) {
  (void)own; (void)crit; (void)dealt;
  /* the echo and the stab: Celestial attack, Shado-Pan, the Brewmaster counts, the Mistweaver mist, as tiger_counter */
  double n = echo + stab;
  if (n <= 0.0) return;
  s->tnow = when;
  celestial_w(r, s, when, 1, n);
  niuzao_counts(r, s, 0, n);
  if (SP_MW) rm_tick(r, s, when, 0.40, n);
  if (stab > 0.0) cut_wrath(r, s, crit * stab, when);
  note_damage_mana(r, s, echo);
}

void cls_taken(const Row* r, St* s, double now, double m, double axe) { (void)r; (void)s; (void)now; (void)m; (void)axe; }
/* Hero_Attacked: the landed share of the hit goes into Stagger */
void cls_attacked(const Row* r, St* s, int j, double now, double m) {
  (void)j;
  s->ev_m = m;
  stagger_add(r, s, now, m * hit_chance(r, s, now) * 0.05 * s->hp_max);
}
void cls_evade(const Row* r, St* s, int j, double now, double evaded) {
  ev_evade(r, s, now, s->ev_m);
  if (TM(r, T_TIGER)) tiger_counter(r, s, j, now, evaded * chance01(0.40 * s->lm));
}
/* hooks of the code attacks' item effects (inc_code_flush) */
double cls_dcs(const Row* r, const St* s, double when) { (void)s; (void)when; return dcs(r, s); }
double cls_enh(const Row* r, St* s, int t, double when) { return INC_ENH(tkt(r, s, P_PLAIN, t, when)); }

double cls_primary(const Row* r) { return r->str; }
void cls_lifesteal(const Row* r, St* s, double amount) { (void)r; (void)s; (void)amount; }
double cls_heal_flat(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
double cls_heal_mod(const Row* r, St* s) { (void)r; (void)s; return 0.0; }
void cls_own_heal(const Row* r, St* s, double total) { fof_gain(r, s, total); }

@INC_C2@

/* the Stagger_Periodic / Renewing_Mist_Periodic second (both 1.00 s timers) */
void monk_second(const Row* r, St* s, double now) {
  s->tnow = now;
  if (s->hits_on) {
    sg_expire(s, now);
    if (s->sg > 0.0) {
      if (s->hp_on) hp_add(s, -0.20 * s->sg);
      taken_event(r, s, now, 1.0, 0.0);
      if (s->hp_on) dinc_update(r, s);
    }
  }
  rm_tick(r, s, now, 1.0, 1.0);
}

/* monk._simulate(build, targets, spec, policy) -> dps */
#if REPORT
double sim_policy(const Row* r, uint policy, uint* same, int* status_out, St* keep) {
#else
double sim_policy(const Row* r, uint policy, uint* same, int* status_out) {
#endif
  St s;
#if REPORT
  s.nact = 0;
#endif
  if (r->targets > MAXT) { *status_out = 3; return 0.0; }
  s.targets = r->targets; s.status = 0; s.armed = 0;
  s.policy = policy; s.same = ALL_POLICIES;
  s.nord = 8; s.seen = 0xFFu;
  for (int i = 0; i < 8; i++) { s.ord[i] = i; s.src[i] = 0.0; }
  s.strength = (double)(int)r->str;
  s.agility = (double)(int)r->agi;
  s.mastery_i = (double)(int)r->mastery;
  {
    /* real armour 15 for spells; attacks with the item penetration (+ Iron Cleaver); Voidseeker on Magical Type */
    double m0 = hm(r, 15.0);
    double ma = hm(r, 15.0 - r->armor_pen);
    s.tk[P_PLAIN] = m0;
    s.tk[P_MAG] = (r->mask & S_VOID) ? m0 / m0 * hm(r, 15.0 - 2.0) : m0;
    s.tk[P_ATK] = (INC_OFF && (r->mask & S_ICLV)) ? ma / m0 * hm(r, 15.0 - 3.0) : ma;
    s.tk[P_PHYS] = (r->mask & S_ICLV) ? m0 / m0 * hm(r, 15.0 - 3.0) : m0;
    /* Apocalypse's faerie fires: the same factors at armour 13 / 11 */
    for (int d = 1; d <= 2; d++) {
      double a = 15.0 - 2.0 * (double)d;
      double n0 = hm(r, a), na = hm(r, a - r->armor_pen);
      double* tk = (d == 1) ? s.tk2 : s.tk4;
      tk[P_PLAIN] = n0;
      tk[P_MAG] = (r->mask & S_VOID) ? n0 / n0 * hm(r, a - 2.0) : n0;
      tk[P_ATK] = (INC_OFF && (r->mask & S_ICLV)) ? na / n0 * hm(r, a - 3.0) : na;
      tk[P_PHYS] = (r->mask & S_ICLV) ? n0 / n0 * hm(r, a - 3.0) : n0;
    }
    s.taken = ma;
  }
  s.mana = r->mana_max; s.mana_time = 0.0;
  s.stance = X_NONE; s.emp = 0; s.jab = 0; s.ps_buff_until = -1.0; s.fb_attack = 0;
  s.avatar = X_NONE; s.ps_avatar = X_NONE; s.wrath_until = -1.0; s.fof = 0.0;
  s.bx_until = -1.0; s.by_until = -1.0; s.qn = 0;
  for (int k = 0; k < 4; k++) s.nxt[k] = 0.0;
  s.lm = 1.0 + r->luck; s.tnow = 0.0; s.last_crits = 0.0;
  for (int t = 0; t < MAXT; t++) { s.ch_n[t] = 0; s.ch_t[t] = 0.0; s.ch_lo[t] = INFINITY; }
  s.sg = 0.0; s.sg_n = 0;
  s.ev_n = 1; s.ev_c[0] = 0; s.ev_e[0] = 0; s.ev_w[0] = 1.0; s.ev_f[0] = 1.0; s.ev_m = 0.0; s.ev_p = -1.0;
  s.b05x_from = FAR; s.b05x_until = -1.0; s.rm_from = FAR; s.rm_until = -1.0;
  inc_init(r, &s, r->targets, TM(r, T_FOF) ? 1 : 0, (TM(r, T_TIGER) || TM(r, T_SHADO)) ? 1 : 0);
  s.bv_g = GM(r, G_BV) ? 1 : 0;
  s.bv_on = INC_BV_ON(r, s.bv_g);
#if INC_OFF
  s.hits_on = 0; s.hp_on = 0;
#endif
  ap_init(&s.ap, GM(r, G_FREN) ? frenzy_chance(r->luck) : 0.0, (r->mask & S_SILM) ? SILENT_AS : 0.0,
          (r->mask & S_SILM) ? SILENT_DUR : 0.0);
  double cast_time = CAST_POINT + CAST_BACKSWING;
  double next_attack = 0.0, busy = 0.0, clock = 0.0;
  /* the 1.00 s timers: Stagger_Periodic (with hits) and Renewing_Mist_Periodic (with health or Expel Harm) */
  int seconds = s.hits_on || s.hp_on;
  double next_sec = seconds ? 1.0 : FAR;
  /* the next incoming event changes only when an incoming event, a second or a self-damage ran (inc_dirty) */
  int inc_dirty = 1, hit_j = -1, hit_k = -1;
  double next_inc = 1.0e9;
  int guard = 0;
  inc_start(r, &s);
  while (1) {
    guard += 1;
    if (guard > 400000) break;
    if (s.status) break;
    inc_bv_flush(r, &s, s.strength, 0);
    if (r->x_dyn) s.mastery_i = (double)(int)r->mastery;
    s.nxt[K_PS] = inc_hourglass(r, &s, s.last_w, s.nxt[K_PS], cooldown_of(6.0, haste_at(r, &s, s.last_w), r));  /* Q: Power Strike A0JS */
    double attack_at = max3(next_attack, busy, clock);
    double cast_at = FAR;
    int choice = -1;
    for (int key = 0; key < 4; key++) {
      double ready = max3(s.nxt[key], busy, clock);
      if (ready < cast_at - 1e-9) {
        uint can = allowed(r, &s, key, ready);
        int mine = (can & s.policy) != 0u;
        s.same &= mine ? can : ~can;
        if (mine) { cast_at = ready; choice = key; }
      }
    }
    double pending_at = FAR;
    for (int i = 0; i < s.qn; i++) if (s.q_w[i] < pending_at) pending_at = s.q_w[i];
    double moment = attack_at;
    if (cast_at < moment) moment = cast_at;
    if (pending_at < moment) moment = pending_at;
    if (inc_dirty) {
      next_inc = (s.hits_on || s.hp_on) ? inc_next(&s, s.targets, &hit_j, &hit_k) : 1.0e9;
      inc_dirty = 0;
    }
    if (next_inc <= moment && next_inc < FIGHT) {
      clock = (next_inc > clock) ? next_inc : clock;
      if (s.hp_on) regen_adv(r, &s, next_inc);
      inc_event(r, &s, next_inc, hit_j, hit_k, s.targets);
      inc_dirty = 1;
      continue;
    }
    if (next_sec <= moment && next_sec < FIGHT) {
      clock = (next_sec > clock) ? next_sec : clock;
      if (s.hp_on) regen_adv(r, &s, next_sec);
      monk_second(r, &s, next_sec);
      next_sec += 1.0;
      inc_dirty = 1;
      continue;
    }
    if (moment >= FIGHT) break;
    clock = moment;
    s.tnow = moment;
    if (s.hp_on) regen_adv(r, &s, moment);
    if (moment == pending_at) {
      int b = 0;
      for (int i = 1; i < s.qn; i++)
        if (s.q_w[i] < s.q_w[b] || (s.q_w[i] == s.q_w[b] && s.q_c[i] < s.q_c[b])) b = i;
      double c = s.q_c[b];
      for (int i = b + 1; i < s.qn; i++) { s.q_w[i - 1] = s.q_w[i]; s.q_c[i - 1] = s.q_c[i]; }
      s.qn--;
      power_strike(r, &s, moment, 1, c);
      continue;
    }
    if (cast_at <= attack_at && choice >= 0 && moment == cast_at) {
      int key = choice;
      if (!pay(r, &s, INC_OFF ? 12.0 : 13.0 + LEVEL, moment)) { s.nxt[key] = moment + 0.25; continue; }
      double hit_at = moment + CAST_POINT;
      act(&s, moment, key);
      busy = moment + cast_time + r->cast_lock;
      if (r->mask & S_SULF) { if (!s.armed) s.armed = 1; }
      inc_cast(r, &s, moment, key);
      cast_heal(r, &s, moment, 12.0);
      if (key == K_PS) {
        if (s.avatar != X_NONE) { s.ps_avatar = s.avatar; s.avatar = X_NONE; }
        if (TM(r, T_AXUEN)) { s.ps_avatar = X_NONE; s.avatar = X_XUEN; }
        if (TM(r, T_WAY)) set_stance(r, &s, (SPEC == 0) ? X_CHIJI : (SPEC == 1) ? X_NIUZAO : X_YULON);
        else set_stance(r, &s, X_XUEN);
        s.ps_buff_until = hit_at + 4.0;
      } else if (key == K_CW) {
        s.avatar = X_NONE;
        if (SP_WW) s.wrath_until = hit_at + 3.0;
        /* Celestial Wrath of Niuzao (A0R7): Stagger x 0.60; of Yu'lon (A0R6): Wrath of Yu'lon on the Monk */
        if (SP_BREW && s.hits_on) stagger_scale(&s, hit_at, 0.60);
        if (SP_MW) wrath_yulon(r, &s, 0);
        if (TM(r, T_ACHI)) { s.ps_avatar = X_NONE; s.avatar = X_CHIJI; }
        set_stance(r, &s, X_CHIJI);
      } else if (key == K_FB) {
        s.fb_attack = 1;
        /* the roar A0IL: B05X 4 s on the Monk */
        s.b05x_from = hit_at; s.b05x_until = hit_at + 4.0;
        if (s.avatar == X_XUEN) {
          s.avatar = X_NONE;
          double amount = 0.15 * ps_damage(r, &s, hit_at);
          white_tiger(r, &s, amount, hit_at);
          white_tiger(r, &s, amount, hit_at);
        } else if (s.avatar != X_NONE) {
          /* Avatar of Yu'lon: the Yu'lon dummy heals the Monk 50 + 12% max HP + 12% max mana */
          if (s.avatar == X_YULON) monk_heal(r, &s, 50.00 + ((0.12 * s.hp_max) + (0.12 * r->mana_max)), 1.0);
          s.avatar = X_NONE;
        }
        /* Scepter of Niuzao: heals 40% of Stagger, Stagger x 0.60 */
        if ((r->mask & S_SCEP) && s.hits_on) {
          sg_expire(&s, hit_at);
          monk_heal(r, &s, s.sg - s.sg * 0.60, 1.0);
          s.sg = s.sg * 0.60;
        }
        if (TM(r, T_ANIU)) { s.ps_avatar = X_NONE; s.avatar = X_NIUZAO; }
        set_stance(r, &s, X_NIUZAO);
      } else {
        /* Renewing Mist on the Monk: B014 6 s (Mistweaver's Bloom 8 s); Coming of Yu'lon: Wrath of Yu'lon at 50%;
         * Shoulderpads: 3 x the tick at once; Avatar of Yu'lon */
        s.rm_from = hit_at; s.rm_until = hit_at + ((r->mask & S_BLOOM) ? 8.0 : 6.0);
        if (TM(r, T_COMING)) wrath_yulon(r, &s, 1);
        if (s.avatar == X_XUEN) s.bx_until = hit_at + 6.0;
        else if (s.avatar == X_CHIJI) s.by_until = hit_at + 6.0;
        s.avatar = X_NONE;
        if (r->mask & S_PADS) monk_heal(r, &s, 3.00 * rm_amount(r, &s), 1.0);
        if (TM(r, T_AYULON)) { s.ps_avatar = X_NONE; s.avatar = X_YULON; }
        set_stance(r, &s, X_YULON);
      }
      s.nxt[key] = moment + cooldown_of(6.0, haste_at(r, &s, moment), r);
      double spread = moment + gcd(r, &s, moment);
      for (int other = 0; other < 4; other++)
        if (other != key && s.nxt[other] < spread) s.nxt[other] = spread;
      next_attack = (busy > next_attack) ? busy : next_attack;
      continue;
    }
    moment = attack_at;
    recover(r, &s, moment);
    double power = dcs(r, &s);
    if (moment < s.ps_buff_until) {
      s.ps_buff_until = -1.0;
      power_strike(r, &s, moment, 0, 1.0);
    }
    if (s.fb_attack) {
      s.fb_attack = 0;
      double fb_dealt = attack_hit(r, &s, N_FB, 25.0 * RANK + 0.50 * power, moment, 0, 1.0, 0);
      double fb_crits = s.last_crits;
      celestial(r, &s, moment, 1);
      niuzao_counts(r, &s, 0, 1.0);
      if (SP_MW) rm_tick(r, &s, moment, 0.40, 1.0);
      wrath_of_xuen(r, &s, fb_dealt, moment);
      /* a code attack: lifesteal, Dark Ranger's Longbow */
      if (r->imask & I_LBOW) inc_longbow(r, &s, moment, 0, 1.0, fb_crits, power, s.targets);
    }
    celestial(r, &s, moment, 0);
    if (s.stance == X_NIUZAO) { spend_emp(r, &s, moment); niuzao_counts(r, &s, 1, 1.0); }
    else if (s.stance == X_YULON) {
      spend_emp(r, &s, moment);
      niuzao_counts(r, &s, 0, 1.0);
      rm_tick(r, &s, moment, 1.0, 1.0);
    } else {
      niuzao_counts(r, &s, 0, 1.0);
      if (SP_MW) rm_tick(r, &s, moment, 0.40, 1.0);
    }
    int red_crane = 0;
    if (s.stance == X_CHIJI) { red_crane = 1; spend_emp(r, &s, moment); }
    double before = s.src[N_AUTO];
    double raw = power;
    /* Blade of the Fallen Seraph: +1% max HP attack damage */
    if (r->imask & I_SERA) raw += 0.01 * s.hp_max;
    double dealt = attack_hit(r, &s, N_AUTO, raw, moment, red_crane, r->attack_potency, 0);
    if (INC_AUTO(r) != 1.0) s.src[N_AUTO] = before + (s.src[N_AUTO] - before) * r->auto_pct;
    if (s.hp_on) attack_heal(r, &s, moment, s.src[N_AUTO] - before);
    if (r->imask & I_SERA) {
      if (s.hp_on) hp_add(&s, -0.01 * s.hp_max * CLS_TAKEN_SCALE(r, &s));
      taken_event(r, &s, moment, 1.0, 0.0);
      inc_dirty = 1;
      if (s.hits_on) stagger_add(r, &s, moment, 0.01 * s.hp_max);
      if (s.hp_on) dinc_update(r, &s);
    }
    wrath_of_xuen(r, &s, dealt, moment);
    gain_mana(r, &s, attack_mana_gain(r));
    /* Frost Orb chills the attacked dummy (4 s), Ice Cleaver's Ice Nova (18% x Luck) every dummy */
    if (r->imask & I_FORB) { bsure(CH_ARGS(&s, 0), moment, 4.0); inc_ice(r, &s, 0, moment, 1.0, 0); }
    if (r->imask & I_ICLE) {
      double c = chance01(0.18 * s.lm);
      for (int t = 0; t < s.targets; t++) {
        if (c > 0.0) bmaybe(CH_ARGS(&s, t), moment, 4.0, c, c);
        inc_ice(r, &s, t, moment, c, 0);
      }
    }
    if (r->mask & S_ORB) {
      /* Fire Orb splash (DAMAGE_TYPE_NORMAL, Spells, no type): 20 + 0.35 STR + Potency per dummy, Glass Cannon,
       * the DamageIncrease pool (Inner Harmony + the incoming layer), the real armour; no type bonus, no crit */
      double total_f = 0.0;
      for (int t = 0; t < s.targets; t++) {
        double amount = (20.0 + 0.35 * r->str + r->potency) * (r->glass ? 1.15 : 1.0);
        amount *= INC_MALLET(r, 1) * tkt(r, &s, P_PLAIN, t, moment) * exec_factor(r, moment) * pool_m(r, &s, t, moment);
        if (amount != 0.0) add_src(&s, N_FIRE, amount);
        inc_bv(&s, t, moment, 1.0);
        total_f += amount;
      }
      note_damage_mana(r, &s, (double)s.targets);
      if (s.hp_on) inc_dealt(r, &s, moment, total_f / (double)s.targets, (double)s.targets);
    }
    if (r->mask & S_SULF) {
      double execute = exec_factor(r, moment);
      if (s.armed) {
        s.armed = 0;
        /* Magical Type DAMAGE_TYPE_NORMAL: STR + Potency per dummy (PreDamage_Increase), Voidseeker, the pool, spell
         * crit; Fists of Fury gains from it */
        double total_s = 0.0;
        for (int t = 0; t < s.targets; t++) {
          double splash = (r->str + r->potency) * INC_MALLET(r, 0) * typed(r, &s, 1, moment, t) * tkt(r, &s, P_MAG, t, moment) * execute;
          if (r->spell_crit) splash *= crit_factor(r->crit, r->spell_mult + r->rating);
          add_src(&s, N_SULF, splash);
          inc_apoc(r, &s, t, moment, 1, 1.0);  /* the hero's Magical Type splash */
          inc_bv(&s, t, moment, 1.0);
          fof_gain(r, &s, splash);
          total_s += splash;
        }
        note_damage_mana(r, &s, (double)s.targets);
        if (s.hp_on) inc_dealt(r, &s, moment, total_s / (double)s.targets, (double)s.targets);
      }
      /* the echo: DAMAGE_TYPE_ENHANCED, no Potency, no penetration, no DamageIncrease pool */
      double echo = dcs(r, &s) * INC_ENH(tkt(r, &s, P_PLAIN, 0, moment)) * execute * (0.10 * (1.0 + r->luck));
      add_src(&s, N_ECHO, echo);
      inc_bv(&s, 0, moment, 0.10 * (1.0 + r->luck));
      inc_echo(r, &s, moment, red_crane ? 100.0 : r->crit, 2.0 + r->rating, echo);
    }
    ap_attack(&s.ap, moment, red_crane ? 100.0 : r->crit);
    next_attack = moment + attack_interval(r, &s, moment);
  }
  if (s.status) { *status_out = s.status; return 0.0; }
  *same = s.same;
  inc_bv_flush(r, &s, s.strength, 1);
  double total = 0.0;
  for (int i = 0; i < s.nord; i++) total += s.src[s.ord[i]];
#if REPORT
  recover(r, &s, FIGHT);
  *keep = s;
#endif
  return total / FIGHT;
}

/* monk.simulate: best of the 24 policies, (hold, plain_mist, brew_first) in monk.POLICIES order */
#if REPORT
double fight(const Row* r, int* status_out, uint* seen, St* keep_s) {
  St ts;
#define SIM(policy, same, st) sim_policy(r, policy, same, st, &ts)
#define KEEP() do { *keep_s = ts; } while (0)
#else
double fight(const Row* r, int* status_out, uint* seen) {
#define SIM(policy, same, st) sim_policy(r, policy, same, st)
#define KEEP() do { } while (0)
#endif
  double best = 0.0;
  int have = 0;
  for (int hold = 0; hold < 6; hold++)
    for (int pm = 1; pm >= 0; pm--)
      for (int bf = 1; bf >= 0; bf--) {
        /* brew_first only reads Avatar of Xuen: without the talent bf = 0 fights exactly as bf = 1 (a tie keeps the
         * first), so it is skipped */
        if (bf == 0 && !TM(r, T_AXUEN)) continue;
        if (r->only >= 0 && r->only != (TALENTS ? hold * 4 + 2 * (1 - pm) + (1 - bf) : hold * 2 + (1 - pm))) continue;
        int st = 0;
        /* a policy that made every choice of one already played is the same fight */
        int at = hold * 4 + 2 * (1 - pm) + (1 - bf);
        uint same = 0u;
        if ((*seen >> at) & 1u) continue;
        double d = SIM(1u << at, &same, &st);
        *seen |= same;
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

/* monk.stats_of(build) */
void sheet(Tab* T, Row* r, const int* chosen, uint tmask, uint gmask, const int* pts, int targets, int* group) {
  r->only = T->only;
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
  inc_sheet_init(r); r->heal_power += INC_ESC_HEAL(pts); r->pet_sum = INC_ESC_PET(pts);
  int n_core = 0, n_sulg = 0, has_shop = 0, has_drop = 0, nexec = 0;
  for (int si = 0; si < 6; si++) {
    int p = chosen[si];
    if (p < 0) { first[si] = 0; continue; }  /* explicit pieces: empty slot */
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
      luck += a[5];
      for (int j = 0; j < 4; j++) health_flat += a[6 + j];
      INC_FOLD(r, T->pinc + (long)p * NINC);
    }
  }
  r->tmask = tmask; r->gmask = gmask; r->mask = mask; r->negt = T->negt;
  *group = (has_shop && has_drop) ? 3 : has_shop ? 1 : has_drop ? 2 : 0;
  if (TM(r, T_INNER)) { strength += 5.0; agility += 5.0; intel += 5.0; }
  if (GM(r, G_FORT)) strength += 4.0 + 2.0 * LEVEL;
  if (GM(r, G_SUPR)) mastery += 20.0;
  if (GM(r, G_ANIM)) { crit += 12.0; rating += 0.15; }
  if (GM(r, G_MIND)) haste += 0.07;
  if (GM(r, G_UNSL) && !(mask & S_UNSI)) { magic_add += 0.18; phys_add += 0.18; }
  if (GM(r, G_FORTUNE)) luck += 0.15;
  if (TM(r, T_FRENZ)) aspd += 0.10 + 0.01 * (double)(int)mastery;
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
  double increase = 0.0;
  if (TM(r, T_INNER)) {
    int lo = (int)strength;
    if ((int)agility < lo) lo = (int)agility;
    if ((int)intel < lo) lo = (int)intel;
    increase = (0.05 / 25.0) * (double)lo;
  }
  r->str = strength; r->agi = agility; r->intel = intel; r->potency = potency; r->mastery = mastery; r->damage = damage;
  r->crit = crit; r->rating = rating; r->haste = haste; r->aspd = aspd;
  r->magic_add = magic_add; r->phys_add = phys_add; r->armor_pen = armor_pen;
  r->spell_crit = spell_crit; r->spell_mult = spell_mult;
  r->auto_pct = auto_pct; r->attack_potency = attack_potency; r->increase = increase;
  r->cd_temp = cd_temp; r->flat_cdr = flat_cdr; r->luck = luck; r->mana_max = mana_max; r->mana_regen = stat * 0.80;
  r->cast_lock = cast_lock;
  r->hp = (T->base[3] + 15.0 * strength) + health_flat;  /* pressure.max_hp(300, STR) + item health lines */
  /* incoming layer: N04R health 300 + 15 STR + items; armour 0.1 AGI + items (the base armour is not in the map
   * files: taken as 0, only Dragon Figurine reads it); Primalist Ring 0.4% Physical Type per point of HP
   * regeneration for Strength heroes */
  r->armor_hero = 0.1 * agility + r->item_armor;
  double regen_stat = inc_sheet_finish(r, r->hp);
  if (r->imask & I_PRIM) r->phys_add += 0.004 * regen_stat;
  r->pool_on = ((r->imask & (I_GIANT | I_CRIM | I_IGM | I_FURN | I_BLS)) || r->pool_flat != 0.0 || r->voodoo != 0.0) ? 1 : 0;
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
    __global const double* pal, __global const double* base, __global const double* negt, \
    __global const ulong* pimask, __global const double* pinc

#define TAB_INIT \
  Tab T; T.dp0 = dp0; T.dp1 = dp1; T.count_without = count_without; T.total = total; \
  T.npieces = npieces; T.pkind = pkind; T.pamp = pamp; T.fold = fold; T.uniq = uniq; T.pmask = pmask; T.psrc = psrc; \
  T.pal = pal; T.base = base; T.negt = negt; T.pimask = pimask; T.pinc = pinc; T.only = -1;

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
#define NSTAT 28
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
  St ks; Row r;
  ks.nact = 0; ks.mana = 0.0; ks.nord = 0;
  if (!picks_ok(&T, picks, gid, chosen)) status = 1;
  else {
    sheet(&T, &r, chosen, tmasks[gid], gmasks[gid], pts, targets, &group);
    d = fight(&r, &status, &seen, &ks);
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
    o[18] = r.increase; o[19] = r.auto_pct; o[20] = r.attack_potency; o[21] = r.spell_mult;
    o[22] = r.spell_crit ? 1.0 : 0.0; o[23] = (r.mask & S_GALA) ? 1.0 : 0.0; o[24] = r.glass ? 1.0 : 0.0;
    o[25] = r.cast_lock; o[26] = r.hp; o[27] = r.armor_hero;
  }
}
#endif
"""
KERNEL = (KERNEL.replace("@INC_HEAD@", INC.INC_HEAD + "#define NINC %d\n" % INC.NINC + INC.spell_code("monk"))
          .replace("@INC_ROW_FIELDS@", INC.INC_ROW_FIELDS).replace("@INC_ST_FIELDS@", INC.INC_ST_FIELDS)
          .replace("@INC_C1@", INC.INC_C1).replace("@INC_C2@", INC.INC_C2))
KERNEL = KERNEL.replace("#pragma OPENCL FP_CONTRACT OFF\n", "#pragma OPENCL FP_CONTRACT OFF\n" + AP.C, 1)

SPECIAL_BITS = {
    "I0BR": 0, "I07O": 1, "I0JO": 2, "I0QT": 3, "tlum": 4, "I0JA": 5, "I096": 6, "I03C": 7, "I00L": 8,
    "I00Y": 9, "I07P": 10, "I048": 11, "I0FW": 12, "I0AV": 13, "I0UA": 14, "I0UC": 15, "I0QN": 16,
    "I07Y": 17, "I055": 18, "I0U9": 19, "I0UB": 20, "I0UD": 21,
}
TALENT_BITS = {
    "I0U6": 0, "I0PP": 1, "I0U8": 2, "I0KW": 3, "I0KX": 4, "I0HX": 5, "I0L0": 6, "I0KZ": 7, "I0PQ": 8,
    "I0PO": 9, "I0PR": 10,
    # 20 / 21 talent pages, 25 Drunken Haze (no effect); 22-24, 26-28 healing / incoming-hit talents (since 2026-12-04)
    "I0MD": 20, "I0MC": 21, "I0U7": 22, "I0L2": 23, "I0PN": 24, "I0L1": 25, "I09U": 26, "I04Y": 27, "I0KY": 28,
}
GLYPH_BITS = {"I0H3": 20, "I0EN": 17, "I0H4": 18, "I0HB": 19, "I0H5": 16, "I0AV": 0, "I0JA": 1, "I07B": 2, "I0EK": 3, "I0HC": 4, "I0OF": 5, "I0EJ": 6, "I0GZ": 7, "I0H0": 8, "I0H6": 9}
NO_EFFECT = {"I0OH"}
SPECS = {"windwalker": 0, "brewmaster": 1, "mistweaver": 2}
NNEG = 32

# Level-15 Monk N04R (map 2.5.2c), moved from the removed sunken_sim.monk model
LEVEL = 15
BASE_STR = int(24 + (LEVEL - 1) * 2.4)
BASE_AGI = int(13 + (LEVEL - 1) * 1.3)
BASE_INT = int(13 + (LEVEL - 1) * 1.3)
BASE_HP = 300.0


def level_stats(LEVEL: int) -> list:
    """[INT, STR, AGI] of the hero's sheet without items at a level."""
    BASE_STR = int(24 + (LEVEL - 1) * 2.4)
    BASE_AGI = int(13 + (LEVEL - 1) * 1.3)
    BASE_INT = int(13 + (LEVEL - 1) * 1.3)
    return [float(BASE_INT), float(BASE_STR), float(BASE_AGI)]


HERO_CLASS = "Monk"
WHITE_BASE = 14.0  # N04R ua1b 13 + 1d1
SWING = 1.85  # N04R ua1c
TALENT_NAMES = {
    "I0U6": "Avatar of Xuen", "I0PP": "Avatar of Niuzao", "I0U7": "Avatar of Yu'lon", "I0U8": "Avatar of Chi'Ji",
    "I0KW": "Martial Artist", "I0L2": "Expel Harm", "I0KX": "Fists of Fury", "I0HX": "Way of the Tiger",
    "I0L0": "Inner Harmony", "I0KZ": "Legacy of the Emperor", "I0PN": "Coming of Yu'lon", "I0PQ": "Frenzied Assault",
    "I0PO": "Jab", "I0L1": "Drunken Haze", "I09U": "Shado-Pan Teachings", "I04Y": "Rising Mist",
    "I0KY": "Tigereye Brew", "I0PR": "Flurry Strikes",
}
# Pages are UI; Drunken Haze only makes the dummies miss (an engine miss: own damage reduction, not modelled).
IGNORED_TALENTS = frozenset({"I0MD", "I0MC", "I0L1"})


def monk_tables(space, items, sources) -> dict:
    """class_cl.character_tables with the strength primary fold and the Monk per-piece columns."""

    from sunken_sim import pressure, shadow
    from sunken_sim.stacking import stack_fields

    if shadow.LEVEL != LEVEL:
        raise ValueError("kernel constants assume the level-15 monk")
    if (shadow.CAST_POINT, shadow.CAST_BACKSWING, pressure.STR_HP) != (0.15, 0.30, 15.0):
        raise ValueError("kernel constants assume cast 0.15 + 0.30 and 15 health per strength")
    AP.check()
    t = C.character_tables(space, items, sources, SPECIAL_BITS, TALENT_BITS, GLYPH_BITS, NO_EFFECT,
                           [*level_stats(C.hero_level()), float(BASE_HP)], "Monk")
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
        pal[i] = [
            shadow.MAGICAL_ADDS.get(code, 0.0),
            shadow.PHYSICAL_ADDS.get(code, 0.0),
            item.source_pct / 100.0,
            item.damage_pct / 100.0 - item.source_pct / 100.0,
            1.0 if (code in shadow.MAGICAL_ADDS or code in shadow.PHYSICAL_ADDS) else 0.0,
            shadow.item_luck(item),
            *C.pad(C.health_lines(item.tip), 0.0, "health", code),
        ]
    t["fold"] = np.ascontiguousarray(fold.reshape(-1))
    t["pal"] = np.ascontiguousarray(pal.reshape(-1))
    # negative armour (armour penetration above the dummy's 15): the Python value itself
    t["negt"] = np.asarray([shadow.armor_taken(float(-k)) for k in range(1, NNEG + 1)], dtype=np.float64)
    t.update(INC.inc_tables(space, items))
    return t


class MonkCL(C.ExactCL):
    hero = "monk"
    SEEN_STEP = 2
    POLICIES = {"windwalker": 12, "brewmaster": 12, "mistweaver": 12}
    PYTHON = False  # sunken_sim.monk fight model removed 2026-12-04: fixtures + report mode
    KERNEL = KERNEL
    SPECS = SPECS
    TALENT_BITS = TALENT_BITS
    GLYPH_BITS = GLYPH_BITS
    NO_EFFECT = NO_EFFECT
    KEY_FREE = ()  # no timeline cache: every ESC trial is its own fight
    SOURCE_NAMES = ("Автоатака", "Fortifying Brew (удар)", "Power Strike", "Power Strike (WW-повтор)",
                    "Celestial Attack (Xuen)", "White Tiger", "Wrath of Xuen", "Всплеск огня", "Sulfuras",
                    "Sulfuras (удар)", "Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard",
                    "Bloodlord's Regalia", "Ice Cleaver", "Dark Ranger's Longbow", "Tigereye Brew (контратака)", "Saberclaws", "Glyph of Blood Violence", "Sigil of Al'ar", "Black Raven", "Signet of the Swarm", "Signet of the Swarm (DISEASE)", "Crown of the Scourgelord", "Sinister Deathblade") + INC.EX_SOURCES
    ACTION_NAMES = ("Power Strike", "Celestial Wrath", "Fortifying Brew", "Renewing Mist")
    STAT_KEYS = ("str", "agi", "int", "potency", "mastery", "damage", "crit", "rating", "haste", "attack_speed",
                 "magic_add", "phys_add", "armor_pen", "cd_temp", "flat_cdr", "luck", "mana_max", "mana_regen",
                 "increase", "auto_pct", "attack_potency", "spell_mult", "spell_crit", "galactic", "glass",
                 "cast_stun_lock", "hp", "armor")
    BOOL_STATS = ()  # monk.stats_of keeps 1.0 / 0.0
    NSRC, MAXA = 33, 160
    TABLE_KEYS = ("dp0", "dp1", "count_without", "total", "npieces", "pkind", "pamp", "fold", "uniq", "pmask", "psrc",
                  "pal", "base", "negt", "pimask", "pinc")
    SCALARS = {"count_without": np.int64, "total": np.int64, "npieces": np.int32}

    @staticmethod
    def module():
        raise RuntimeError("monk: the Python fight model was removed (2026-12-04)")

    def tables(self, space, items, sources):
        return monk_tables(space, items, sources)

    def timeline_key(self, build):
        # the removed monk model had no timeline cache: every ESC point is its own fight
        from dataclasses import fields

        return tuple((f.name, getattr(build, f.name)) for f in fields(build) if f.name.endswith("_points"))


oracle = C.oracle
parity = C.parity
parity_full = C.parity_full
random_builds = C.random_builds
self_check = C.self_check


# Items / talents whose effect depends on the incoming-hit model (docs/defense-model.md)
INCOMING_TALENTS = frozenset({"I0KY", "I09U", "I0KX", "I0L2", "I0PN", "I04Y"})  # Tigereye, Shado-Pan, FoF healing, heals
INCOMING_ITEMS = INC.INCOMING_ITEMS | {"I0U9", "I0UB", "I0UD"}  # Scepter of Niuzao, Mistweaver's Bloom, Shoulderpads
# map fixes after the Python model was removed: penetration only on attacks (I0NT, I0QN), Voidseeker / Iron Cleaver,
# Fire Orb splash per dummy with Potency and the pool, Sulfuras splash per dummy with Potency (+ Fists of Fury), the echo
# without penetration, Ice Cleaver, Dark Ranger's Longbow on the code attacks
MODEL_FIX_ITEMS = frozenset({"I07W", "I08P", "I06O", "I041", "I0DC", "ram1", "I0HH", "I09E", "I0HR", "I06K", "I07U", "I0NT", "I0QN", "I07Y", "I055", "I07O", "I0BR", "lgdh", "I08J"})
MODEL_FIX_GLYPHS = frozenset({"I0H6"})
# Avatar of Yu'lon I0U7: Renewing Mist clears the pending Power Strike avatar (PowerStrike_Avatar = 0)
MODEL_FIX_TALENTS = frozenset({"I0U7"})
