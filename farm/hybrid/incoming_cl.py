"""Shared incoming-hit layer of the exact OpenCL kernels (docs/defense-model.md).

The dummies attack the hero; effects of those hits (reflects, on-hit damage and buffs, evasion, mana), the
hero's expected health (hits, self-damage, the model heal, regeneration, lifesteal, Healing Type effects) and
the DamageIncrease pool are the same for every class, so they live here. A class kernel includes

    INC_ROW_FIELDS   inside its Row struct          INC_ST_FIELDS  inside its St struct
    INC_C1           after St (health, evasion, healing, pool helpers)
    INC_C2           after it defines the hooks below (hit stream, heals on attacks / casts)

and provides, before INC_C2:
    void item_dmg(const Row* r, St* s, int name, double raw, int i, double when, int magical, double count);
                                                                            count = expected damage instances
    void cls_taken(const Row* r, St* s, double now, double m, double axe);   class effects of one damage instance
    double cls_buffs(const Row* r, St* s, int i, double now);               buffs on dummy i (Ancient Voodoo Doll)
    double cls_heal_mod(const Row* r, St* s);                               class healing-received modifiers
    double cls_primary(const Row* r);                                       primary attribute
    N_REFL, N_SUNS, N_SOD, N_EVADE, N_BLOOD source ids, MAXT, LEVEL, CLS_INT_HERO (1 = Intelligence hero),
    recover(r, s, now), chance01(v), s->lm, s->mana, r->mana_max, r->intel, r->potency, r->targets.

Host side: ``inc_tables(space, items)`` gives the per-piece ``pimask`` (ulong) and ``pinc`` (NINC doubles) that
the class kernel folds (first copy of an item only) with ``INC_FOLD`` and finishes with ``inc_sheet``.
"""

from __future__ import annotations

import re

import numpy as np

# item -> bit of Row.imask
INC_BITS = {
    "I0BC": 0, "stre": 0,                    # Spiked Carapace A083: 10% of melee damage back
    "I0BD": 1, "I0GX": 1, "I0JK": 1,         # Thorns Aura A0NH: 10% of melee damage back
    "I02Q": 2,                               # Dragonscale Aura: 10% of attack damage taken
    "I04M": 3,                               # Sunstrider Crown: 15% of attack damage taken, magical
    "I0B5": 4,                               # Shield of Death: 8% x Luck, 125 on attack
    "I0GE": 5,                               # Warlord's Battlemask: 8% x Luck, +28% AS 6 s
    "I09X": 6,                               # Seal of the Black Empire: 25% x Luck, +1 Mastery (20)
    "I0F2": 7,                               # Plasma-Core Belt: +3 mana per attack against the hero
    "I015": 8,                               # Icecrown Ring: mana per attack, freezes the attacker
    "I06N": 9,                               # Nerubian Scales: 5% x Luck stun 1.5 s
    "I07C": 10,                              # Shado-Pan Faceguard: evasion + 100 spell damage on evade
    "I0IS": 11,                              # Gladiator's Insignia: evasion + 2.5% max HP on evade (Healing Type)
    "I06J": 12,                              # Dark Iron Ale: 18% evasion at <= 40% HP, regen by missing HP
    "I024": 13, "arsc": 14, "I079": 15, "fgun": 16,  # DamageIncrease pool by hero health
    "I05N": 17,                              # Bloodhowl: base attack cooldown x (1 - 0.30 missing)
    "I00J": 18,                              # Blade of the Fallen Seraph: +1% max HP per attack, self-damage
    "I0D4": 19,                              # Eversong Defender: 5% x Luck heal 8% max mana on attack
    "I05V": 20,   # Bloodlord's Regalia: stores Healing Type healing, bursts every 3 s
    "I025": 21,   # Titan's Breastplate: regeneration disabled (and -50% Healing Type, pinc)
    "I02K": 22,   # Cursed Skull: regeneration damages the hero instead
    "I02R": 23,   # Edge of the Red Court: lifesteal is Healing Type, +10 + level per lifesteal
    "I04H": 24,   # Goredrinker: lifesteal + 0.5% target max HP, at most 3% own max HP
    "I0NU": 25,   # Bloodreaver Scythe: Vampiric Aura 13% (owner), Seraph's aura 10%
    "I0D0": 26,   # Dragon Figurine: +1% healing received per armor
    "I0EC": 27,   # Bloodstone: Sanguine Aura, 2.5% of damage enemies take (doubled < 40%)
    "I074": 28,   # Seal of Vampirism: damage dealt 3% x Luck -> +40 health
    "I0IB": 29,   # Masochist Mask: attacks against the hero restore 0.3% max HP
    "I0P3": 30,   # Primalist Ring: +0.5% (Strength heroes 0.4%) Physical Type damage per point of HP regeneration
    "I06C": 31,   # Staff of Idrassil: damage taken -> Blessing 5 s, 1% + 1% max HP per second
    "I0SL": 32,   # Jade Forest Mantle: 20% x Luck heal 40% of damage taken
    "engr": 33,   # Amber's Gaze: spellcasts restore 50 (doubled < 40%)
    "I0UH": 34,   # Earthliving Weapon: attacks restore 10 + 20% primary + 3% max mana
    "I058": 35,   # Moon Scythe: attacks restore 3.5% max mana
    "I0HY": 36,   # Idol of the Forest: Healing Aura +10 HP regeneration
    "I02B": 37,   # Signet of the Scourge: Unholy Aura +5 HP regeneration (+15% regen, pinc)
    "sor1": 38,   # Crusader's Chestplate: spellcasts restore their mana cost
    "I0HN": 39,   # Tribal Staff: Healing Aura +10 regen; spellcasts restore 25% primary
    "I0SR": 40,   # Seraphim Staff: spellcasts restore 25 + 75% primary
    "I066": 41,   # Crown of the Highlord: spellcasts restore 3% max HP
    "I07N": 42,   # Holy Scepter: spellcasts restore 2% max HP
    "I0CZ": 43,   # Giantsbane: DamageIncrease + 0.75% per point of target armor
    "wneu": 44,   # Chaos Shard: 12 to every attacker
    "I0BM": 45,   # Mantle of the Pathfinder-like (PreDamage_Reduce 0.90, 50 spell damage on evade)
    "lgdh": 46,   # Ice Cleaver: 18% x Luck Ice Nova on attack; chilling 3% / freezing 6% max mana magical damage
    "I0NS": 47,   # Elemental Orb (Frost): attacks Chill the target 4 s (gg_trg_Chill)
    "I0SU": 48,   # Dark Veil Mantle: evading an attack restores 4% max mana
    "I08J": 49,   # Dark Ranger's Longbow: ranged attacks Curse 3 s; ranged crits fire 2 arrows, 40% attack damage
    "I06K": 50,   # Saberclaws: 50% x Luck on a hero attack, the dummy deals 1.5 x primary (x (1 + Rating) on a crit)
    "I07U": 51,   # Apocalypse: Physical / Magical Type hero damage -2 armour each on the target (3 s), attacks cripple
    "I0IK": 52,   # Amplifying Bracers (Magical): Glyph of Blood Violence x 1.5, Magical Type
    "I0P1": 53,   # Amplifying Bracers (Physical): Glyph of Blood Violence x 1.5, Physical Type
    "I09E": 54,   # Sigil of Al'ar: 3% x Luck on any non-DISEASE damage, the hero deals 50 + 2 x primary (DISEASE)
    "I0HR": 55,   # Black Raven: the hero's damage, once per 2 s: 7 x 30 untyped magic damage to the target
    "I0HH": 56,   # Progenitor Mallet: the hero's untyped non-attack damage x 1.5, every other damage of the player x 0.5
    "I0P2": 57,   # Dinokeeper's Warmace: 25% x Luck on a hero attack, the biggest summon attacks for 1.6 x DCS (0.2 s cd)
    "I0FF": 58,   # Shugi's Swimsuit: 10% x Luck on a summon's attack, the summon deals 75 more
    "I052": 59,   # Aruzal: Attack_Increase + 0.18 against a target at <= 25% health (attacks of the hero only)
    "sbok": 60,   # Goblin Hand Cannon: Attack_Increase + 0.15 against a standing target (the dummies never move)
    "I0NP": 61,   # Magic Shiv: Attack_Increase + 0.12 x mana%
    "I0BR": 62,   # Sulfuras: armed splash, echo (on every IsDamageAttack)
    "I07O": 63,   # Elemental Orb (Fire): splash on every IsDamageAttack
}

# item -> bit of Row.im2 (Row.imask is full): carried as a pinc column (a double holding the bits, first copy only)
INC_BITS2 = {
    "I07W": 0,    # Signet of the Swarm: B00S aura; every 1.25 s 10 + 0.2 x primary (x2 by the dummy's missing life);
                  # 3% x Luck on non-DISEASE damage: 25 + 5 x level DISEASE
    "I08P": 1,    # Coldspine Rod: Magical Type damage (5 + 1% max mana)% x Luck: Chill 4 s
    "I06O": 2,    # Chromatic Hourglass: any damage 6% x Luck: the Q ability's cooldown -20%
    "I041": 3,    # Crown of the Scourgelord: non-DISEASE damage 2.5% x Luck: Carrion Swarm, 0.75 x (AGI+STR+INT) DISEASE
    "I0DC": 4,    # Legacy of the Hanged: any damage 2% x Luck: stun 1.5 s
    "ram1": 5,    # Sinister Deathblade: an attack 6% x Luck: 1.5 x DCS DISEASE code attack
    "I06B": 6,    # Mark of the Wild: summons DamageIncrease + 0.18; + 40 max mana, without mana + 7 crit
    "I04A": 7,    # Rexxar's Hunting Guise: summons' attacks DamageIncrease + 0.50 (B049; the aura A0EX skips heroes)
    "I0GQ": 8,    # Packleader's Talisman: summons + 25% attack speed
    "I0NL": 9,    # Huntmaster's Sigil: summons + 15% attack speed
    "I0T2": 10,   # Skyfeather Gloves: summon damage restores the hero 1% x (1 + 1% per 25 max mana);
                  # up to + 10% Pet Damage by current mana
    "I04Q": 11,   # Dinokeeper's Axe: each attack of the hero + 1% Pet Damage, at most 25%
    "schl": 12,   # Tiger's Visage: the hero's DamageIncrease + 0.5 x Pet Damage (items and ESC points)
    "I05W": 13,   # Predaplant Thorn: Potency x 2 on attacks of the hero and the summons, summon crit damage + 0.20
}

# per-piece doubles (pinc), first copy only
NINC = 18
# evasion hit-chance factors of PreDamage_Reduce (multiplicative)
HIT_FACTOR = {"I07A": 0.88, "I07C": 0.87, "I0IS": 0.84, "I0SU": 0.84, "I0DL": 0.82, "evtl": 0.95, "rwiz": 0.95,
              "rump": 0.95, "dust": 0.95, "I051": 0.92, "I0BM": 0.90, "I0U9": 0.90}
RECV_MOD = {"I0C4": 0.15, "I06I": 0.18, "I05V": 0.10, "fgrd": -0.30, "I025": -0.50, "oven": 0.12}
OWN_EXTRA = {"I06I": 0.12}            # Husk of Nordrassil: 30% for the hero's own Healing Type effects
HT_ATTACK = {"I0NE": (0.0, 0.03), "I06F": (10.0, 0.01)}  # attacks restore flat + % max HP (Healing Type)
REGEN_MAXHP = {"I06L": 0.01, "modt": 0.01}
HEAL_FLAT = {"I07D": 8.0, "I062": 5.0, "rde3": 3.0, "I03N": 5.0}
HEAL_FLAT_INT = {"I062": 0.05}
HEAL_POT = {"I0EZ": 0.5}
POOL_FLAT = {"I0AM": 0.03}            # Voodoo Doll
VOODOO = {"spsh": 1.0}                # Ancient Voodoo Doll

# Builds with any of these items depend on the incoming-hit model.
INCOMING_ITEMS = frozenset(INC_BITS) | set(INC_BITS2) | set(HIT_FACTOR) | set(RECV_MOD) | set(HT_ATTACK) | set(REGEN_MAXHP) \
    | set(HEAL_FLAT) | set(HEAL_POT) | set(POOL_FLAT) | set(VOODOO)


def inc_columns(item) -> list:
    code, tip = item.rawcode, item.tip
    num = lambda raw: float(raw.replace(",", "."))
    regen = sum(num(v) for v in re.findall(r"\+(\d+(?:[.,]\d+)?) Health per [Ss]econd", tip))
    regen_pct = sum(num(v) for v in re.findall(r"Increases your Health Regeneration by (\d+(?:[.,]\d+)?)%", tip)) / 100.0
    power = sum(num(v) for v in re.findall(r"\+(\d+(?:[.,]\d+)?)% Healing Power", tip)) / 100.0
    steal = sum(num(v) for v in re.findall(r"\+(\d+(?:[.,]\d+)?)% Lifesteal", tip)) / 100.0
    flat, pct = HT_ATTACK.get(code, (0.0, 0.0))
    return [regen, regen_pct, power, steal, RECV_MOD.get(code, 0.0), OWN_EXTRA.get(code, 0.0), pct, flat,
            REGEN_MAXHP.get(code, 0.0), HEAL_FLAT.get(code, 0.0), HEAL_FLAT_INT.get(code, 0.0), HEAL_POT.get(code, 0.0),
            POOL_FLAT.get(code, 0.0), VOODOO.get(code, 0.0), HIT_FACTOR.get(code, 1.0),
            float(getattr(item, "armor", 0) or 0), float(1 << INC_BITS2[code]) if code in INC_BITS2 else 0.0,
            sum(int(v) for v in re.findall(r"\+(\d+)% Pet Damage\b", tip)) / 100.0]  # Pet Damage: every copy (INC_COPY)


def inc_tables(space, items) -> dict:
    n = len(space.pieces)
    pimask = np.zeros(n, dtype=np.uint64)
    pinc = np.zeros((n, NINC), dtype=np.float64)
    for i, piece in enumerate(space.pieces):
        item = items[piece.code]
        if piece.code in INC_BITS:
            pimask[i] = np.uint64(1 << INC_BITS[piece.code])
        pinc[i] = inc_columns(item)
    return {"pimask": pimask, "pinc": np.ascontiguousarray(pinc.reshape(-1))}


def _defines() -> str:
    names = {0: "SPIKE", 1: "THORN", 2: "DSCALE", 3: "SUN", 4: "SOD", 5: "BMASK", 6: "SEAL", 7: "PCB", 8: "ICE",
             9: "NERUB", 10: "EV13", 11: "EV16A", 12: "ALE", 13: "CRIM", 14: "IGM", 15: "FURN", 16: "BLS", 17: "BHOWL",
             18: "SERA", 19: "EVD", 20: "BLOOD", 21: "TITAN", 22: "CSKULL", 23: "REDC", 24: "GORE", 25: "BREAV",
             26: "FIGUR", 27: "SANG", 28: "SVAMP", 29: "MASO", 30: "PRIM", 31: "IDRA", 32: "JADE", 33: "AMBER",
             34: "EARTH", 35: "MOON", 36: "HAURA", 37: "UNHOLY", 38: "CRUS", 39: "TRIBAL", 40: "SERAPH", 41: "HIGHL",
             42: "HOLYS", 43: "GIANT", 44: "CHAOS", 45: "PATH", 46: "ICLE", 47: "FORB", 48: "DVEIL",
             49: "LBOW", 50: "SABER", 51: "APOC", 52: "BRM", 53: "BRP", 54: "SIGIL", 55: "RAVEN", 56: "MALLET", 57: "DINO", 58: "SWIM",
             59: "ARUZ", 60: "STILL", 61: "SHIV", 62: "SULF", 63: "ORB"}
    two = {0: "SWARM", 1: "COLD", 2: "HOURG", 3: "SCOURGE", 4: "HANGED", 5: "DBLADE",
           6: "MOTW", 7: "REXX", 8: "PACK", 9: "HUNTM", 10: "SKYF", 11: "DAXE", 12: "TIGER", 13: "THORN"}
    return ("\n".join(f"#define I_{name} (1UL<<{bit})" for bit, name in sorted(names.items())) + "\n"
            + "\n".join(f"#define I2_{name} (1UL<<{bit})" for bit, name in sorted(two.items())) + "\n"
            + "#define INC2(r, x) ((((ulong)(r)->im2) & (x)) != 0)\n")


INC_ROW_FIELDS = r"""
  ulong imask;
  double regen, regen_pct, heal_power, lifesteal, recv_mod, own_extra, ht_atk_pct, ht_atk_flat, heal_flat, heal_flat_int;
  double heal_pot, pool_flat, voodoo, armor_hero, regen_hp, hitmul, item_armor, im2;
  double pet_sum, beast;  /* Pet Damage of items and ESC points; the Beastfury glyph (summon crit chance + 25) */
"""

INC_ST_FIELDS = r"""
  double hp_max, hp_health, hp_next_heal, hp_cap; int hp_on, hits_on;
  double db[MAXT], dm[MAXT][INC_NG];
  double dinc;
  double bm_t[INC_NBM], bm_q[INC_NBM]; int bm_n;
  double seal[21];
  double ice_ready;
  double rg_t, bl_store, ida_end, ida_next;
  double tnow;  /* moment of the event being processed (class hooks without a time argument) */
  double cu_e[MAXT][5], cu_m[MAXT][5]; int cu_n[MAXT];  /* Dark Ranger's Longbow Curse A0IY (3 s) per dummy */
  double ap_e[MAXT][3][5], ap_m[MAXT][3][5]; int ap_n[MAXT][3], ap_on;  /* Apocalypse B08A / B08B / B08C (3 s) per dummy */
  double bv_p[MAXT], bv_w[MAXT]; int bv_on, bv_g;  /* per-damage procs: pending damage instances per dummy, their time */
  double rv_ready, rv_w; int rv_t;  /* Black Raven: the player's 2 s timer, the hero's last damage (time, dummy) */
  double dn_p[MAXT], sw_p[MAXT], dn_ready;  /* Dinokeeper / Swimsuit: pending procs per dummy; the 0.2 s cooldown */
  double cold_p[MAXT], hg_n, swarm_next, last_w;  /* Coldspine pending Magical hits; Hourglass procs; Swarm timer */
  double ax_n;  /* attacks of the hero so far (Dinokeeper's Axe) */
  int noarm;  /* the next item_dmg is DAMAGE_TYPE_MAGIC (item_magic) */
  double ca_p[MAXT], ca_e[MAXT], ca_q[MAXT], ca_x[MAXT], ca_c[MAXT], ca_m[MAXT], ca_d[MAXT], ca_w[MAXT]; int ca_on;  /* pending code attacks (inc_code) */
"""

INC_HEAD = "#ifndef INC_OFF\n#define INC_OFF 0\n#endif\n#define INC_NG 8\n#define INC_NBM 160\n" + _defines() + r"""
/* The engine takes armour off DAMAGE_TYPE_NORMAL only; DAMAGE_TYPE_DISEASE gets the plain armour from PreDamage_Increase
 * (Func041). ENHANCED (the Sulfuras echo, cleaves), MAGIC ("Spell Damage" of the map's legend) and UNIVERSAL ignore it.
 * INC_ENH(x): the armour factor x of ENHANCED / MAGIC damage (INC_OFF: the frozen Part A model kept it). */
#define INC_NO_ARMOUR (!INC_OFF)
#define INC_ENH(x) (INC_NO_ARMOUR ? 1.0 : (x))
/* ESC points (map R004 / HealingPower_Items): + 30 max health and + 1% Healing Power each */
#define INC_ESC_HP(pts) (INC_OFF ? 0.0 : 30.0 * (double)(pts)[0])
#define INC_ESC_HEAL(pts) (INC_OFF ? 0.0 : 0.01 * (double)(pts)[2])
#define INC_ESC_PET(pts) (0.015 * (double)(pts)[10])
/* incoming-hit effects that make the hit stream matter (class kernels add their own) */
#define I_HP_DEP (I_ALE | I_CRIM | I_IGM | I_FURN | I_BLS | I_BHOWL | I_BLOOD | I_ICE)
#define I_HIT_DEP (I_SPIKE | I_THORN | I_DSCALE | I_SUN | I_SOD | I_BMASK | I_SEAL | I_PCB | I_ICE | I_EVD | I_CHAOS | I_DVEIL \
    | I_EV13 | I_PATH)  /* on-evade damage: Shado-Pan Faceguard, I0BM (2026-11-27: was missing) */
/* every copy of an item (not only the first one): effect bits and the Pet Damage stat line */
#define INC_COPY(r, T, p) do { (r)->imask |= (T)->pimask[p]; (r)->pet_sum += (T)->pinc[(long)(p) * NINC + 17]; } while (0)
#define INC_FOLD(r, a) do { (r)->regen += (a)[0]; (r)->regen_pct += (a)[1]; (r)->heal_power += (a)[2]; \
    (r)->lifesteal += (a)[3]; (r)->recv_mod += (a)[4]; (r)->own_extra += (a)[5]; (r)->ht_atk_pct += (a)[6]; \
    (r)->ht_atk_flat += (a)[7]; (r)->regen_hp += (a)[8]; (r)->heal_flat += (a)[9]; (r)->heal_flat_int += (a)[10]; \
    (r)->heal_pot += (a)[11]; (r)->pool_flat += (a)[12]; (r)->voodoo += (a)[13]; (r)->hitmul *= (a)[14]; \
    (r)->item_armor += (a)[15]; (r)->im2 += (a)[16]; } while (0)
"""

INC_C1 = r"""
/* ---- incoming hits (docs/defense-model.md; user model 2026-11-17/20/21/27) ----------------------------
 * Dummy j (0..targets-1) attacks the hero every 1 s, first at 0.2 * (j % 5 + 1) s; dummies 0 .. melee-1
 * are melee, melee = round(targets * 122 / 176). A hit is 5% of max HP (no damage reduction). The hero
 * heals 75% of max HP every 3 s (Healing Type; from itself for Intelligence heroes, else from an ally),
 * never above the heal ceiling, never below 1 HP. Chance effects are expectations: a stun moves that share
 * of the dummy's next attack 1.5 s later instead of 1 s, an Icecrown freeze 2.5 s. Health is the expected
 * health. */
void inc_sheet_init(Row* r) {
  r->imask = 0; r->regen = 0.0; r->regen_pct = 0.0; r->heal_power = 0.0; r->lifesteal = 0.0; r->recv_mod = 0.0;
  r->own_extra = 0.0; r->ht_atk_pct = 0.0; r->ht_atk_flat = 0.0; r->heal_flat = 0.0; r->heal_flat_int = 0.0;
  r->heal_pot = 0.0; r->pool_flat = 0.0; r->voodoo = 0.0; r->armor_hero = 0.0; r->regen_hp = 0.0; r->hitmul = 1.0;
  r->item_armor = 0.0; r->im2 = 0.0; r->pet_sum = 0.0; r->beast = 0.0;
}

/* after the class folded hp: auras, % max HP regeneration; returns the HP regeneration stat */
double inc_sheet_finish(Row* r, double hp) {
  r->regen += ((r->imask & (I_HAURA | I_TRIBAL)) ? 10.0 : 0.0) + ((r->imask & I_UNHOLY) ? 5.0 : 0.0);
  r->regen_hp = r->regen_hp * hp;
#ifndef CLS_TIGER_OWN  /* the Feral Druid folds it itself (not with Primal Instinct) */
  if (!INC_OFF && INC2(r, I2_TIGER)) r->pool_flat += 0.50 * r->pet_sum;
#endif
  if (r->imask & I_TITAN) return 0.0;
  return r->regen * (1.0 + r->regen_pct) + r->regen_hp;
}

int melee_count(int targets) { return (2 * targets * 122 + 176) / 352; }

double hero_ratio(St* s, double t) {
  (void)t;
  if (!s->hp_on) return 1.0;
  return s->hp_health / s->hp_max;
}

void hp_add(St* s, double delta) {
  double h = s->hp_health + delta;
  if (delta > 0.0) {
    double ceiling = s->hp_max * s->hp_cap;
    if (s->hp_health >= ceiling) return;
    h = (h < ceiling) ? h : ceiling;
  }
  s->hp_health = (h > 1.0) ? h : 1.0;
}

double dummy_next(const St* s, int j, int* k) {
  for (int i = 0; i < INC_NG; i++) if (s->dm[j][i] > 0.0) { *k = i; return s->db[j] + 0.5 * (double)i; }
  *k = -1;
  return 1.0e9;
}

void dummy_push(St* s, int j, int k, double mass) {
  if (k < INC_NG && mass > 0.0) s->dm[j][k] += mass;
}

double seal_mean(const St* s) {
  double e = 0.0;
  for (int k = 1; k <= 20; k++) e += (double)k * s->seal[k];
  return e;
}

#define MAST(r, s) ((r)->mastery + (((r)->imask & I_SEAL) ? seal_mean(s) : 0.0))

double bm_active(St* s, double t) {
  double q = 1.0;
  int w = 0;
  for (int i = 0; i < s->bm_n; i++) {
    if (t < s->bm_t[i] + 6.0) { s->bm_t[w] = s->bm_t[i]; s->bm_q[w] = s->bm_q[i]; w++; q *= s->bm_q[i]; }
  }
  s->bm_n = w;
  return 1.0 - q;
}

/* DamageIncrease_Amount by hero health (PreDamage_Increase): Crimson Fury / Immortal Gladiator's Mask
 * +15% at <= 40%, The Furnace + missing% / 500, Belt of Living Strength +12% at >= 75%. */
void dinc_update(const Row* r, St* s) {
  if (!(r->imask & (I_CRIM | I_IGM | I_FURN | I_BLS))) { s->dinc = 0.0; return; }
  double pct = 100.0 * hero_ratio(s, 0.0);
  double d = 0.0;
  if ((r->imask & I_CRIM) && pct <= 40.0) d += 0.15;
  if ((r->imask & I_IGM) && pct <= 40.0) d += 0.15;
  if (r->imask & I_FURN) d += ((100.0 - pct) / 50.0) / 10.0;
  if ((r->imask & I_BLS) && pct >= 75.0) d += 0.12;
  s->dinc = d;
}

/* evasion: product of the hit-chance factors of PreDamage_Reduce */
double cls_hit(const Row* r, St* s, double now);
double hit_chance(const Row* r, St* s, double now) {
  double h = r->hitmul;
  if ((r->imask & I_ALE) && hero_ratio(s, 0.0) <= 0.40) h *= 0.82;
  return h * cls_hit(r, s, now);
}

/* Healing (trigger Healing): Healing Type amount (+ the healer's flat item adds) x (1 + received modifiers
 * [+ the healer owner's Healing Power] [+ Husk's own-heal extra] + class modifiers); Bloodlord's Regalia
 * stores 100% of own (healer == target) and 20% of other Healing Type healing. count = expected number of
 * such heals (each one gets the flat adds and the >= 1 check). flat: the healer is the hero (its items);
 * power: the healer belongs to the hero's player; own: healer == target. */
double cls_heal_mod(const Row* r, St* s);
double cls_heal_flat(const Row* r, St* s);
void cls_own_heal(const Row* r, St* s, double total);
void heal_mod(const Row* r, St* s, double amount, double count, int flat, int power, int own) {
  if (!s->hp_on || amount <= 0.0 || count <= 0.0) return;
  if (flat) amount += r->heal_flat + r->heal_flat_int * r->intel + r->heal_pot * r->potency;
  amount += cls_heal_flat(r, s);
  double m = (power && own) ? r->recv_mod + (r->heal_power + r->own_extra)
           : power ? r->recv_mod + r->heal_power : r->recv_mod + 0.0;
  if (r->imask & I_FIGUR) m += 0.01 * r->armor_hero;
  m += cls_heal_mod(r, s);
  if (m < -1.0) return;
  amount *= 1.0 + m;
  double total = amount * count;
  if (own) cls_own_heal(r, s, total);
  if (r->imask & I_BLOOD) s->bl_store += (own ? 1.0 : 0.20) * total;
  if (amount >= 1.0) hp_add(s, total);
}

void heal_ht(const Row* r, St* s, double amount, int self) { heal_mod(r, s, amount, 1.0, self, self, self); }

void heal_plain(St* s, double amount) {
  if (s->hp_on && amount > 0.0) hp_add(s, amount);
}

/* HP regeneration between events; Titan's Breastplate disables it, Cursed Skull turns it into damage. */
void regen_adv(const Row* r, St* s, double t) {
  if (!s->hp_on) return;
  double dt = t - s->rg_t;
  s->rg_t = t;
  if (dt <= 0.0 || (r->imask & I_TITAN)) return;
  double pct = r->regen_pct;
  if (r->imask & I_ALE) pct += (100.0 * (1.0 - hero_ratio(s, t)) / 3.0) / 100.0;
  double rate = r->regen * (1.0 + pct) + r->regen_hp;
  if (rate <= 0.0) return;
  hp_add(s, (r->imask & I_CSKULL) ? -rate * dt : rate * dt);
}

/* DamageIncrease_Amount: 1 + hero-health entries + Voodoo Doll + Ancient Voodoo Doll (4% + 2% per other
 * buff on the target) + Giantsbane 0.75% per point of target armor. */
double cls_buffs(const Row* r, St* s, int i, double now);
/* Dark Ranger's Longbow Curse: expected number of curse debuffs on dummy t (one buff, so at most 1) */
double inc_curse_mass(const St* s, int t, double now) {
  double m = 0.0;
  for (int k = 0; k < s->cu_n[t]; k++) if (now <= s->cu_e[t][k]) m += s->cu_m[t][k];
  return (m < 1.0) ? m : 1.0;
}

/* Apocalypse I07U (PreDamage_Items_Glyphs, stage 3, before the crit retypes the damage; the source is the hero holding
 * it, not with Primal Instinct): Physical Type damage casts A0C3 faerie fire (B08A, -2 armour, 3 s), Magical Type
 * damage A0Q8 (B08B, -2 armour, 3 s); IsDamageAttack casts A0Q9 cripple (B08C, 3 s: -12% attack speed of the dummy,
 * not modelled). k = 0 B08A, 1 B08B, 2 B08C; p = probability of the application. Summon damage (B08D) and the
 * x 1.12 with all four buffs, the dummies' -12% / x 0.88 / x 0.85 are not modelled. */
double inc_apoc_mass(const St* s, int t, int k, double now) {
  double m = 0.0;
  for (int q = 0; q < s->ap_n[t][k]; q++) if (now <= s->ap_e[t][k][q]) m += s->ap_m[t][k][q];
  return (m < 1.0) ? m : 1.0;
}

void inc_apoc(const Row* r, St* s, int t, double now, int k, double p) {
  /* Coldspine Rod: every Magical Type damage instance of the hero (the kernels call inc_apoc for them) */
  if (k == 1 && s->bv_on && p > 0.0 && now < FIGHT && INC2(r, I2_COLD)) { s->cold_p[t] += p; s->bv_w[t] = now; }
  if (!(r->imask & I_APOC) || p <= 0.0 || now >= FIGHT) return;
  if (p > 1.0) p = 1.0;
  int c = 0;
  for (int q = 0; q < s->ap_n[t][k]; q++)
    if (now <= s->ap_e[t][k][q]) { s->ap_e[t][k][c] = s->ap_e[t][k][q]; s->ap_m[t][k][c] = s->ap_m[t][k][q] * (1.0 - p); c++; }
  if (c == 5) {
    s->ap_m[t][k][1] += s->ap_m[t][k][0];
    for (int q = 0; q < 4; q++) { s->ap_e[t][k][q] = s->ap_e[t][k][q + 1]; s->ap_m[t][k][q] = s->ap_m[t][k][q + 1]; }
    c = 4;
  }
  s->ap_e[t][k][c] = now + 3.0; s->ap_m[t][k][c] = p; c++;
  s->ap_n[t][k] = c;
}

/* the faerie fires on dummy t as armour states: w2 = P(-2), w4 = P(-4) (B08A and B08B independent) */
void inc_apoc_w(const Row* r, const St* s, int t, double now, double* w2, double* w4) {
  *w2 = 0.0; *w4 = 0.0;
  if (!(r->imask & I_APOC)) return;
  double a = inc_apoc_mass(s, t, 0, now), b = inc_apoc_mass(s, t, 1, now);
  *w4 = a * b;
  *w2 = a + b - 2.0 * a * b;
}

/* Progenitor Mallet I0HH (PreDamage_Increase Func035Func002; not ENHANCED / UNIVERSAL, before the crit retypes the
 * damage): any damage of the holder's player x 0.5, except the holder's own damage that is neither Magical nor
 * Physical Type nor an attack (IsDamageAttack): x 1.5. hero_plain = 1 for that damage (summons, dummies: 0). */
#define INC_MALLET(r, hero_plain) (((r)->imask & I_MALLET) ? ((hero_plain) ? 1.5 : 0.5) : 1.0)

/* Attack_Increase entries of the items (PreDamage_Increase: 1 + the sum, on every IsDamageAttack of the hero holding
 * them; the class adds its own entries to the same sum): Ardite Impaler / Barbarian Battlesword (auto_pct), Aruzal
 * + 0.18 at <= 25% target health, Goblin Hand Cannon + 0.15 (the dummies stand), Magic Shiv + 0.12 x mana%.
 * INC_OFF: 0 (the removed Python models scaled the auto attack's count by auto_pct, INC_AUTO, and had Aruzal as an
 * execute factor on all damage). */
#define INC_AUTO(r) (INC_OFF ? (r)->auto_pct : 1.0)
double atk_inc(const Row* r, const St* s, double now) {
  if (INC_OFF) return 0.0;
  double d = r->auto_pct - 1.0;
  if ((r->imask & I_ARUZ) && target_hp(now) <= 0.25) d += 0.18;
  if (r->imask & I_STILL) d += 0.15;
  if (r->imask & I_SHIV) d += 0.12 * ((s->mana < r->mana_max) ? s->mana / r->mana_max : 1.0);
  return d;
}

/* a code attack of the hero (NextDamageIsAttack: class strikes, the Sulfuras echo, Sinister Deathblade): it runs every
 * item effect of an attack. They wait here (item_dmg inside a damage function would be call-graph recursion) and
 * inc_code_flush deals them from the event loop. n = expected instances on dummy t, chance / mult = the crit of the
 * attack, dealt = its total damage, echo = 1 for the Sulfuras echo (it never echoes
 * again, Sulfuras_Boo; ENHANCED: it never crits), 2 for the Sinister Deathblade's stab. */
void inc_code(const Row* r, St* s, int t, double when, double n, double chance, double mult, double dealt, int echo) {
  if (INC_OFF || !s->ca_on || n <= 0.0 || when >= FIGHT) return;
  if (echo == 1) s->ca_e[t] += n; else s->ca_p[t] += n;
  if (echo == 2) s->ca_q[t] += n;
  if (echo) s->ca_x[t] += dealt;
  s->ca_c[t] = chance; s->ca_m[t] = mult; s->ca_d[t] += dealt; s->ca_w[t] = when;
#ifndef CLS_NO_AP
  ap_attack_w(&s->ap, when, (echo == 1) ? 0.0 : chance, n);  /* Battle Frenzy, Silent Messenger: at once, the next swing reads them */
#endif
}

/* PetDamage_Bonus: Skyfeather Gloves up to + 10% by current mana, Dinokeeper's Axe + 1% per attack, at most 25% */
double inc_pet_bonus(const Row* r, const St* s) {
  if (INC_OFF) return 0.0;
  double d = 0.0;
  if (INC2(r, I2_SKYF)) d += 0.10 * ((s->mana < r->mana_max) ? s->mana / r->mana_max : 1.0);
  if (INC2(r, I2_DAXE)) d += 0.01 * ((s->ax_n < 25.0) ? s->ax_n : 25.0);
  return d;
}
double inc_thorn(const Row* r, int attack) { return (!INC_OFF && attack && INC2(r, I2_THORN)) ? 2.0 : 1.0; }

#ifdef CLS_SUMMONS
/* DamageIncrease entries of a summon's damage (non-hero unit of the player, PreDamage_Increase): Mark of the Wild
 * + 0.18, on attacks Rexxar's Fury + 0.50, and the entries read from the owner's items: Giantsbane, Crimson Fury and
 * Immortal Gladiator's Mask at <= 40% hero health. The class adds its own entries. */
double inc_summon_pool(const Row* r, St* s, double armor, int attack) {
  if (INC_OFF) return 0.0;
  double d = 0.0;
  if (INC2(r, I2_MOTW)) d += 0.18;
  if (attack && INC2(r, I2_REXX)) d += 0.50;
  if (r->imask & I_GIANT) d += (0.03 / 4.0) * armor;
  if ((r->imask & (I_CRIM | I_IGM)) && s->hp_on && 100.0 * hero_ratio(s, 0.0) <= 40.0) {
    if (r->imask & I_CRIM) d += 0.15;
    if (r->imask & I_IGM) d += 0.15;
  }
  return d;
}
/* PreDamage_Increase of a summon's untyped damage: Potency (x 2 on attacks with Predaplant Thorn), x (1 + Pet Damage),
 * the DamageIncrease pool (extra = the class's own entries), Glass Cannon, the summon crit on attacks (0 + Beastfury 25
 * + Mark of the Wild 7 without mana + the class's own chance; x (2 + 0.20 with Predaplant Thorn)). INC_OFF: raw. */
double inc_summon_dmg(const Row* r, St* s, double raw, double potency, int attack, double crit, double armor, double extra,
                      int glass) {
  if (INC_OFF) return raw;
  double a = (raw + potency * inc_thorn(r, attack)) * (1.0 + r->pet_sum + inc_pet_bonus(r, s));
  a *= 1.0 + inc_summon_pool(r, s, armor, attack) + extra;
  if (glass) a *= 1.15;
  if (attack) {
    double c = (r->beast + (INC2(r, I2_MOTW) ? 7.0 : 0.0) + crit) / 100.0;
    if (c > 1.0) c = 1.0;
    a *= 1.0 + c * (1.0 + (INC2(r, I2_THORN) ? 0.20 : 0.0));
  }
  return a;
}
/* Attack_Speed_Tooltip of a summon (Summons_AS A0QG): Packleader's Talisman + 25%, Huntmaster's Sigil + 15% */
double inc_summon_speed(const Row* r) {
  if (INC_OFF) return 0.0;
  return (INC2(r, I2_PACK) ? 0.25 : 0.0) + (INC2(r, I2_HUNTM) ? 0.15 : 0.0);
}
/* Skyfeather Gloves: the hero restores 1% of summon damage x (1 + 1% per 25 max mana) */
void inc_skyfeather(const Row* r, St* s, double dealt) {
  if (INC_OFF || !INC2(r, I2_SKYF) || dealt <= 0.0) return;
  double v = s->mana + 0.01 * dealt * (1.0 + 0.01 * (r->mana_max / 25.0));
  s->mana = (v < r->mana_max) ? v : r->mana_max;
}
#endif

/* Procs on any damage instance of the player (PreDamage_Items_Glyphs, stage 3; Func002: amount >= 1, the source has
 * max life >= 5 and no A0BZ: the hero or a summon, never a dummy):
 * - Glyph of Blood Violence I0H6 (Func009Func004): not DAMAGE_TYPE_DISEASE, 3% x Luck: the hero deals 20 + 1.6 x
 *   primary (GetHeroStatBJ with bonuses), ATTACK_TYPE_NORMAL / DAMAGE_TYPE_DISEASE, not an attack; Amplifying Bracers
 *   I0IK: x 1.5 and Magical Type, I0P1: x 1.5 and Physical Type.
 * - Sigil of Al'ar I09E (Func009Func008Func035): not DISEASE, 3% x Luck: the hero deals 50 + 2 x primary, DISEASE.
 * - Black Raven I0HR (Func009Func008Func013): the source holds it (the hero), the player's 2 s timer has run out: the
 *   hero deals 7 x 30 DAMAGE_TYPE_MAGIC without a NextDamageType (untyped, each with Potency) to the target.
 * Kernels call inc_bv where the hero damages dummy t (inc_bv_summon for summons; n expected non-DISEASE instances);
 * the procs wait in bv_p and inc_bv_flush deals them from the event loop through item_dmg (item_dmg inside a damage
 * function would be call-graph recursion). INC_OFF (the kernel before the incoming layer): none of them. */
/* item_dmg names that are not non-DISEASE damage of the hero (no per-damage procs: the Saberclaws dummy, the DISEASE
 * procs) and names that are not the hero's untyped non-attack damage for Progenitor Mallet */
#define INC_PROC_DMG(name) ((name) != N_BV && (name) != N_SIGIL && (name) != N_SABER && (name) != N_SWARMD \
                            && (name) != N_SCOURGE && (name) != N_DBLADE)
#define INC_HERO_PLAIN(name) ((name) != N_SABER && (name) != N_DBLADE)
#if INC_OFF
#define INC_BV_ON(r, g) 0
#else
#define INC_BV2 (I2_SWARM | I2_COLD | I2_HOURG | I2_SCOURGE | I2_HANGED)
#ifdef CLS_SUMMONS
#define INC_BV_ON(r, g) (((g) || ((r)->imask & (I_SIGIL | I_RAVEN | I_DINO | I_SWIM)) || INC2(r, INC_BV2)) ? 1 : 0)
#else
#define INC_BV_ON(r, g) (((g) || ((r)->imask & (I_SIGIL | I_RAVEN)) || INC2(r, INC_BV2)) ? 1 : 0)
#endif
#endif
/* Summon items (classes with summons define CLS_SUMMONS and cls_dino / cls_swim; the procs wait like the ones above):
 * - Dinokeeper's Warmace I0P2 (Func002Func005Func012Func008): an IsDamageAttack of the holder, 25% x Luck, the
 *   player's Summons_Group not empty, the player's 0.2 s cooldown: the summon with the most max life deals 1.6 x the
 *   holder's DCS to the target, NextDamageIsAttack (a summon attack), ATTACK_TYPE_NORMAL / DAMAGE_TYPE_NORMAL.
 *   The class calls inc_dino(t, n) on the hero's attack instances while a summon is up.
 * - Shugi's Swimsuit I0FF (Func002Func005Func016Func064): an IsDamageAttack of a unit in Summons_Group, 10% x Luck:
 *   that unit deals 75 to the target (untyped, not an attack). The class calls inc_swim(t, n) on summon attacks. */
void inc_dino(const Row* r, St* s, int t, double when, double n) {
  if (!(r->imask & I_DINO) || n <= 0.0 || when >= FIGHT) return;
  s->dn_p[t] += n;
  s->bv_w[t] = when;
}
void inc_swim(const Row* r, St* s, int t, double when, double n) {
  if (!(r->imask & I_SWIM) || n <= 0.0 || when >= FIGHT) return;
  s->sw_p[t] += n;
  s->bv_w[t] = when;
}

void inc_bv_summon(St* s, int t, double when, double n) {
  if (!s->bv_on || n <= 0.0 || when >= FIGHT) return;
  s->bv_p[t] += n;
  s->bv_w[t] = when;
  if (when > s->last_w) s->last_w = when;
}
void inc_bv(St* s, int t, double when, double n) {
  if (!s->bv_on || n <= 0.0 || when >= FIGHT) return;
  s->bv_p[t] += n;
  s->bv_w[t] = when;
  if (when > s->last_w) s->last_w = when;
  if (when >= s->rv_w) { s->rv_w = when; s->rv_t = t; }
}

/* Legacy of the Hanged (stun 1.5 s) with probability p on dummy j at now: that share of its attacks before
 * now + 1.5 s waits until then (the half-second grid of the incoming hits) */
void inc_stun(St* s, int j, double now, double p) {
  if (!s->hits_on || p <= 0.0) return;
  if (p > 1.0) p = 1.0;
  double until = now + 1.5;
  int kn = (int)ceil((until - s->db[j]) / 0.5 - 1e-9);
  if (kn >= INC_NG) kn = INC_NG - 1;
  if (kn <= 0) return;
  for (int i = 0; i < kn; i++) {
    double moved = s->dm[j][i] * p;
    if (moved <= 0.0) continue;
    s->dm[j][i] -= moved;
    s->dm[j][kn] += moved;
  }
}

/* a Curse with probability p at `now` (3 s): the older windows keep (1 - p) of their mass */
void inc_curse(St* s, int t, double now, double p) {
  if (p <= 0.0) return;
  if (p > 1.0) p = 1.0;
  int c = 0;
  for (int k = 0; k < s->cu_n[t]; k++)
    if (now <= s->cu_e[t][k]) { s->cu_e[t][c] = s->cu_e[t][k]; s->cu_m[t][c] = s->cu_m[t][k] * (1.0 - p); c++; }
  if (c == 5) {  /* merge the two earliest windows into the later one */
    s->cu_m[t][1] += s->cu_m[t][0];
    for (int k = 0; k < 4; k++) { s->cu_e[t][k] = s->cu_e[t][k + 1]; s->cu_m[t][k] = s->cu_m[t][k + 1]; }
    c = 4;
  }
  s->cu_e[t][c] = now + 3.0; s->cu_m[t][c] = p; c++;
  s->cu_n[t] = c;
}

void inc_echo(const Row* r, St* s, double now, double chance, double mult, double dealt);  /* INC_C2 */
double pool_of(const Row* r, St* s, int i, double now, double armor) {
  if (!(r->imask & I_GIANT) && r->pool_flat == 0.0 && r->voodoo == 0.0 && s->dinc == 0.0) return 1.0;
  double d = 1.0 + s->dinc + r->pool_flat;
  if (r->imask & I_GIANT) d += (0.03 / 4.0) * armor;
  if (r->voodoo != 0.0) {
    double buffs = cls_buffs(r, s, i, now);
    if (r->imask & I_LBOW) buffs += inc_curse_mass(s, i, now);
    if (r->imask & I_APOC) buffs += inc_apoc_mass(s, i, 0, now) + inc_apoc_mass(s, i, 1, now) + inc_apoc_mass(s, i, 2, now);
    d += 0.04 + 0.02 * buffs;
  }
  return d;
}

/* Sanguine Aura / Seal of Vampirism on damage dealt (call with the damage of one hit and its expected count) */
void inc_dealt(const Row* r, St* s, double when, double dealt, double count) {
  if (!s->hp_on) return;
  if (r->imask & I_SVAMP) heal_plain(s, count * chance01(0.03 * s->lm) * 40.0);
  if (r->imask & I_SANG) heal_plain(s, 0.025 * ((hero_ratio(s, when) < 0.40) ? 2.0 : 1.0) * dealt);
}

void inc_init(const Row* r, St* s, int targets, int cls_hp, int cls_hits) {
  s->dinc = 0.0;
  s->rg_t = 0.0; s->bl_store = 0.0; s->ida_end = -1.0; s->ida_next = 1.0e9;
  s->hp_max = r->hp; s->hp_health = r->hp; s->hp_cap = (r->imask & I_CRIM) ? 0.38 : 1.0;
  s->hp_on = (r->hp > 1.0) && ((r->imask & I_HP_DEP) || cls_hp);
  s->hits_on = s->hp_on || (r->imask & I_HIT_DEP) || cls_hits;
  s->hp_next_heal = 3.0;
  s->bm_n = 0; s->ice_ready = 0.0;
  for (int j = 0; j < MAXT; j++) { s->cu_n[j] = 0; s->ap_n[j][0] = 0; s->ap_n[j][1] = 0; s->ap_n[j][2] = 0; }
  s->ap_on = (r->imask & I_APOC) ? 1 : 0;
  s->bv_on = 0; s->bv_g = 0;  /* the class sets them: bv_g = its Blood Violence glyph bit, bv_on = INC_BV_ON */
  for (int j = 0; j < MAXT; j++) { s->bv_p[j] = 0.0; s->bv_w[j] = 0.0; }
  s->rv_ready = 0.0; s->rv_w = -1.0; s->rv_t = 0;
  for (int j = 0; j < MAXT; j++) { s->dn_p[j] = 0.0; s->sw_p[j] = 0.0; }
  s->dn_ready = 0.0;
  for (int j = 0; j < MAXT; j++) s->cold_p[j] = 0.0;
  s->noarm = 0; s->hg_n = 0.0; s->swarm_next = 1.25; s->last_w = 0.0;
  for (int j = 0; j < MAXT; j++) { s->ca_p[j] = 0.0; s->ca_e[j] = 0.0; s->ca_q[j] = 0.0; s->ca_x[j] = 0.0; s->ca_d[j] = 0.0; }
  s->ca_on = !INC_OFF; s->ax_n = 0.0;
  for (int k = 0; k <= 20; k++) s->seal[k] = 0.0;
  s->seal[0] = 1.0;
  for (int j = 0; j < MAXT; j++) {
    s->db[j] = 0.2 * (double)(j % 5 + 1);
    for (int k = 0; k < INC_NG; k++) s->dm[j][k] = 0.0;
    if (j < targets) s->dm[j][0] = 1.0;
  }
}
void inc_echo_curse(const Row* r, St* s, double now);
#ifdef N_LBOW
void inc_longbow(const Row* r, St* s, double now, int t, double hit_n, double crit_n, double dcs, int targets);
#endif
#ifdef N_BV
void inc_bv_flush(const Row* r, St* s, double primary, int final);
#endif
void inc_ice(const Row* r, St* s, int t, double now, double w, int freeze);
void cls_chill(const Row* r, St* s, int t, double when, double p);
/* Chromatic Hourglass: the class's Q ability is cut by 20% of its cooldown cd per proc while it cools down;
 * returns the new ready time (consumes the procs gathered by inc_bv_flush) */
double inc_hourglass(const Row* r, St* s, double now, double ready, double cd) {
  double n = s->hg_n;
  s->hg_n = 0.0;
  if (!INC2(r, I2_HOURG) || n <= 0.0 || ready <= now) return ready;
  double v = ready - 0.20 * cd * n;
  return (v > now) ? v : now;
}
#ifdef CLS_SUMMONS
void cls_dino(const Row* r, St* s, int t, double when, double w);
void cls_swim(const Row* r, St* s, int t, double when, double w);
#endif
#ifdef N_SABER
void inc_on_attack(const Row* r, St* s, int t, double now, double n, double chance, double mult, double primary, double dcs);
#endif
"""

INC_C2 = r"""
/* the share of a landed dummy hit the hero loses at once (Monk: 1 - Stagger reduction; the rest goes into Stagger) */
#ifndef CLS_TAKEN_SCALE
#define CLS_TAKEN_SCALE(r, s) 1.0
#endif
/* item damage of DAMAGE_TYPE_MAGIC: item_dmg without the armour factor (each class reads and clears s->noarm) */
void item_magic(const Row* r, St* s, int name, double raw, int i, double when, double count) {
  if (count <= 0.0) return;
  s->noarm = INC_NO_ARMOUR;
  item_dmg(r, s, name, raw, i, when, 0, count);
  s->noarm = 0;
}

/* Ice Cleaver (OnChill / OnFreeze, CC_Hero = the hero): every chill 3%, every freeze 6% of max mana as magical
 * damage to the chilled / frozen unit; w = expected number of such applications. Classes call it for their own
 * chills and freezes (Frost Orb, Ice Nova, class spells); the Icecrown Ring freeze of an attacker is here. */
void inc_ice(const Row* r, St* s, int t, double now, double w, int freeze) {
  if ((r->imask & I_ICLE) && w > 0.0)
    item_dmg(r, s, N_ICE, (freeze ? 0.06 : 0.03) * r->mana_max * w, t, now, 1, w);
}

/* the Sulfuras echo of an auto attack (dealt = its expected damage) is a code attack (NextDamageIsAttack): Dark Ranger's
 * Longbow Curses the main target (no crit, so no arrows) and every on-attack item effect runs again (inc_code_flush) */
void inc_echo(const Row* r, St* s, double now, double chance, double mult, double dealt) {
  double w = chance01(0.10 * s->lm);
  if ((r->imask & I_LBOW) && r->voodoo != 0.0 && now < FIGHT) inc_curse(s, 0, now, w);
  inc_code(r, s, 0, now, w, chance, mult, dealt, 1);
}

#ifdef N_LBOW
/* Dark Ranger's Longbow (OnDamage_Items_Glyphs, IsDamageAttack and ranged / code): every such attack on dummy t Curses
 * it (A0IY, 3 s: only the Ancient Voodoo Doll reads it); a critical one makes the n06L dummy fan up to 2 arrows at
 * enemies within 800 (all dummies stand by the hero: each of them with 2 / targets), and PreDamage_Dummies has the hero
 * deal 0.40 x DCS to each (ATTACK_TYPE_NORMAL untyped code damage: Potency, the pool, no penetration, no crit) and
 * Curse it. hit_n / crit_n = expected attacks / critical attacks, dcs = the hero's attack damage (DCS). */
void inc_longbow(const Row* r, St* s, double now, int t, double hit_n, double crit_n, double dcs, int targets) {
  if (!(r->imask & I_LBOW) || now >= FIGHT) return;
  if (r->voodoo != 0.0) inc_curse(s, t, now, hit_n);
  if (crit_n <= 0.0 || targets <= 0) return;
  double k = (targets < 2) ? (double)targets : 2.0;
  double w = crit_n * k / (double)targets;
  for (int u = 0; u < targets; u++) {
    item_dmg(r, s, N_LBOW, 0.40 * dcs * w, u, now, 0, w);
    if (r->voodoo != 0.0) inc_curse(s, u, now, w);
  }
}
#endif

/* the item effects of the pending code attacks (PreDamage_Items_Glyphs / OnDamage_Items_Glyphs / AfterDamage_Global,
 * all on IsDamageAttack): attack mana, Fire Orb, Frost Orb, Ice Cleaver, on-attack heals and lifesteal, the Sulfuras
 * splash (a whole attack only: a share of an attack leaves it to the next one) and echo, the Blade of the Fallen
 * Seraph's self-damage. The class calls inc_on_attack / inc_longbow / inc_dino at
 * its own code attacks; for the echo they are called here. */
double cls_dcs(const Row* r, const St* s, double when);
double cls_enh(const Row* r, St* s, int t, double when);  /* the factor of ENHANCED damage: INC_ENH(armour) */
void attack_heal_n(const Row* r, St* s, double now, double dealt, double n);
void taken_event(const Row* r, St* s, double now, double m, double axe);
#ifndef CLS_ADD_SRC
#define CLS_ADD_SRC(s, id, v) add_src(s, id, v)
#endif
#ifndef CLS_SRC
#define CLS_SRC(s, id) (((s)->seen & (1UL << (id))) ? (s)->src[id] : 0.0)
#endif
#ifndef CLS_AXE
#define CLS_AXE(s) 0.0
#endif
#ifdef N_SABER
void inc_on_attack(const Row* r, St* s, int t, double now, double n, double chance, double mult, double primary, double dcs);
#endif
/* the class's own on-attack effects (PreDamage_Heroes, OnDamage_Heroes: IsDamageAttack) of the pending attacks on dummy
 * t: own = the class's code attacks, echo / stab = the Sulfuras echo and the Deathblade's stab (the class code never saw
 * them), crit = the crit share of own and stab (the echo never crits), dealt = the damage of echo + stab */
#ifdef CLS_ON_CODE
void cls_on_code(const Row* r, St* s, int t, double when, double own, double echo, double stab, double crit, double dealt);
#endif
#ifndef CLS_ECHO_DMG  /* class effects of any damage, for the echo of a code attack (the auto attack's: the class) */
#define CLS_ECHO_DMG(r, s, t, when, w, hit)
#endif
void inc_code_flush(const Row* r, St* s, double primary) {
  if (INC_OFF || !s->ca_on) return;
  for (int t = 0; t < r->targets; t++) {
    double p = s->ca_p[t], e = s->ca_e[t], n = p + e;
    if (n <= 0.0) continue;
    double when = s->ca_w[t], chance = s->ca_c[t], mult = s->ca_m[t], dealt = s->ca_d[t];
    double stab = s->ca_q[t], extra = s->ca_x[t];
    s->ca_p[t] = 0.0; s->ca_e[t] = 0.0; s->ca_d[t] = 0.0; s->ca_q[t] = 0.0; s->ca_x[t] = 0.0;
    double share = (chance < 100.0) ? chance / 100.0 : 1.0;
    if (share < 0.0) share = 0.0;
#ifdef CLS_ON_CODE
    cls_on_code(r, s, t, when, p - stab, e, stab, share, extra);
#else
    (void)stab; (void)extra;
#endif
    double one = (n < 1.0) ? n : 1.0;
    double gain = r->attack_mana + r->attack_mana_pct * r->mana_max;
    if (r->attack_mana_crit != 0.0) {
      gain *= 1.0 + share * p / n;  /* Magic Shiv x 2 on a critical strike */
    }
    if (gain > 0.0) { double v = s->mana + gain * n; s->mana = (v < r->mana_max) ? v : r->mana_max; }
    if (s->hp_on) attack_heal_n(r, s, when, dealt, n);
    if ((r->imask & I_SERA) && p > 0.0) {  /* the echo is ENHANCED: PreDamage_Increase skips it */
      if (s->hp_on) hp_add(s, -0.01 * s->hp_max * p);
      taken_event(r, s, when, p, CLS_AXE(s));
      if (s->hp_on) dinc_update(r, s);
    }
#ifdef N_SABER
    if (e > 0.0) inc_on_attack(r, s, t, when, e, chance, mult, primary, cls_dcs(r, s, when));
#endif
#ifdef CLS_SUMMONS
    if (e > 0.0) inc_dino(r, s, t, when, e);
#endif
    if (r->imask & I_FORB) cls_chill(r, s, t, when, one);
    if (r->imask & I_ICLE) {
      double q = one * chance01(0.18 * s->lm);
      for (int u = 0; u < r->targets; u++) cls_chill(r, s, u, when, q);
    }
    if (r->imask & I_ORB)
      for (int u = 0; u < r->targets; u++) item_dmg(r, s, N_SPLASH, (20.0 + 0.35 * primary) * n, u, when, 0, n);
    if (r->imask & I_SULF) {
      if (s->armed && n >= 1.0 - 1e-9) {
        s->armed = 0;
        for (int u = 0; u < r->targets; u++) {
          item_dmg(r, s, N_SULF, primary, u, when, 1, 1.0);
          inc_apoc(r, s, u, when, 1, 1.0);
        }
      }
      if (p > 0.0) {
        double w = p * chance01(0.10 * s->lm);
        double hit = cls_dcs(r, s, when) * cls_enh(r, s, t, when) * w;
        CLS_ADD_SRC(s, N_ECHO, hit);
        inc_bv(s, t, when, w);
        CLS_ECHO_DMG(r, s, t, when, w, hit);
        if ((r->imask & I_LBOW) && r->voodoo != 0.0) inc_curse(s, t, when, w);
        inc_code(r, s, t, when, w, chance, mult, hit, 1);
      }
    }
  }
}

#ifdef N_BV
/* deal the pending per-damage procs (primary: the hero's primary attribute now) */
void inc_bv_flush(const Row* r, St* s, double primary, int final) {
  inc_code_flush(r, s, primary);
  if (final) inc_code_flush(r, s, primary);  /* the echoes of the last code attacks */
  if (!s->bv_on) return;
  /* Signet of the Swarm: the 1.25 s periodic (every dummy has the B00S aura buff and stands within 500 of the hero:
   * the hero deals 10 + 0.2 x primary, and again on ((100 - life%) / 4)% x Luck), ticks up to the latest damage time
   * (final: to the end of the fight) */
  if (INC2(r, I2_SWARM)) {
    double upto = final ? FIGHT : s->last_w;
    while (s->swarm_next <= upto && s->swarm_next < FIGHT) {
      double tk = s->swarm_next;
      s->swarm_next += 1.25;
      for (int j = 0; j < r->targets; j++) {
        double w = 1.0 + chance01(0.25 * (1.0 - target_hp(tk)) * s->lm);
        item_dmg(r, s, N_SWARM, (10.0 + 0.2 * primary) * w, j, tk, 0, w);
      }
    }
  }
  /* Black Raven first: its 7 hits are damage instances of the hero themselves (they wait for the next flush) */
  if ((r->imask & I_RAVEN) && s->rv_w >= 0.0 && s->rv_w >= s->rv_ready && s->rv_w < FIGHT) {
    double when = s->rv_w;
    s->rv_ready = when + 2.0;
    item_magic(r, s, N_RAVEN, 7.0 * 30.0, s->rv_t, when, 7.0);
  }
  double c = chance01(0.03 * s->lm);
  int kind = (r->imask & I_BRM) ? 1 : (r->imask & I_BRP) ? 2 : 0;
  double base = (20.0 + 1.6 * primary) * ((kind != 0) ? 1.5 : 1.0);
  double scourge = 0.0, scourge_when = 0.0;
  for (int t = 0; t < MAXT; t++) {
    if (s->bv_p[t] <= 0.0) continue;
    double n = s->bv_p[t], w = n * c, when = s->bv_w[t];
    s->bv_p[t] = 0.0;
    if (w <= 0.0) continue;
    /* Signet of the Swarm: 3% x Luck, the hero deals 25 + 5 x level DISEASE */
    if (INC2(r, I2_SWARM)) item_dmg(r, s, N_SWARMD, (25.0 + 5.0 * LEVEL) * w, t, when, 0, w);
    /* Crown of the Scourgelord: 2.5% x Luck, Carrion Swarm over the dummies */
    if (INC2(r, I2_SCOURGE)) { scourge += n * chance01(0.025 * s->lm); scourge_when = when; }
    /* Legacy of the Hanged: 2% x Luck, stun 1.5 s */
    if (INC2(r, I2_HANGED)) inc_stun(s, t, when, 1.0 - pow(1.0 - chance01(0.02 * s->lm), n));
    /* Chromatic Hourglass: 6% x Luck per damage instance, the class cuts its Q cooldown (inc_hourglass) */
    if (INC2(r, I2_HOURG)) s->hg_n += n * chance01(0.06 * s->lm);
    if (s->bv_g) {
      item_dmg(r, s, N_BV, base * w, t, when, kind, w);
      if (kind != 0) inc_apoc(r, s, t, when, (kind == 1) ? 1 : 0, w);
    }
    if (r->imask & I_SIGIL) item_dmg(r, s, N_SIGIL, (50.0 + 2.0 * primary) * w, t, when, 0, w);
  }
  /* Crown of the Scourgelord: the n065 dummy's Carrion Swarm (from the hero towards the target) crosses every dummy;
   * PreDamage_Dummies has the hero deal 0.75 x (AGI + STR + INT) DISEASE to each unit it hits */
  if (scourge > 0.0)
    for (int j = 0; j < r->targets; j++)
      item_dmg(r, s, N_SCOURGE, 0.75 * (r->agi + r->str + r->intel) * scourge, j, scourge_when, 0, scourge);
  /* Coldspine Rod: (5 + 1% max mana)% x Luck per Magical Type hit: Chill 4 s (the class's chill: cls_chill) */
  if (INC2(r, I2_COLD))
    for (int t = 0; t < MAXT; t++) {
      if (s->cold_p[t] <= 0.0) continue;
      double w = s->cold_p[t] * chance01((0.05 + 0.0001 * r->mana_max) * s->lm);
      s->cold_p[t] = 0.0;
      if (w > 0.0) cls_chill(r, s, t, s->bv_w[t], (w < 1.0) ? w : 1.0);
    }
#ifdef CLS_SUMMONS
  /* Dinokeeper: the expected procs of this flush (one damage event), at most one (the 0.2 s cooldown) */
  double dn = 0.0, dn_when = 0.0;
  for (int t = 0; t < MAXT; t++) if (s->dn_p[t] > 0.0) { dn += s->dn_p[t]; dn_when = s->bv_w[t]; }
  if (dn > 0.0) {
    double c = chance01(0.25 * s->lm);
    double p = 1.0 - pow(1.0 - c, dn);  /* the 0.2 s cooldown: one proc per damage event (attacks are slower) */
    for (int t = 0; t < MAXT; t++) {
      if (s->dn_p[t] <= 0.0) continue;
      double w = p * s->dn_p[t] / dn;
      s->dn_p[t] = 0.0;
      if (w > 0.0) cls_dino(r, s, t, s->bv_w[t], w);
    }
    (void)dn_when;
  }
  for (int t = 0; t < MAXT; t++) {
    if (s->sw_p[t] <= 0.0) continue;
    double w = s->sw_p[t] * chance01(0.10 * s->lm);
    s->sw_p[t] = 0.0;
    if (w > 0.0) cls_swim(r, s, t, s->bv_w[t], w);
  }
#endif
}
#endif

#ifdef N_SABER
/* hero attack instances (IsDamageAttack) on dummy t: Apocalypse's cripple and Saberclaws.
 * Saberclaws I06K (PreDamage_Items_Glyphs Func002Func005Func012Func041: IsDamageAttack, amount >= 1, the source holds
 * I06K): 50% x Luck the player's Saberclaws dummy deals 1.5 x the hero's primary attribute (GetHeroStatBJ with
 * bonuses) to the target, x (1 + CriticalStrike_Rating) on the player's CriticalStrike_Chance (the values PreDamage_
 * Increase just set for this attack: Rating = the attack crit multiplier - 2). ATTACK_TYPE_NORMAL / DAMAGE_TYPE_NORMAL
 * code damage of an ally dummy: untyped, Potency, the pool, no penetration (not an attack), no crit of its own.
 * n = expected attack instances on dummy t, chance = the attack's crit chance, mult = its crit multiplier,
 * primary = the hero's primary attribute at that moment, dcs = the attack's DCS (Sinister Deathblade). */
void inc_on_attack(const Row* r, St* s, int t, double now, double n, double chance, double mult, double primary, double dcs) {
  if (n <= 0.0 || now >= FIGHT) return;
  inc_apoc(r, s, t, now, 2, n);  /* Apocalypse cripple B08C */
  s->ax_n += n;
  /* Sinister Deathblade ram1 (Func002Func005Func016Func002: a non-DISEASE attack of the holder, 6% x Luck): the hero
   * deals 1.5 x DCS, ATTACK_TYPE_CHAOS / DAMAGE_TYPE_DISEASE with NextDamageIsAttack: an attack, so it crits like
   * one (the attack's chance and multiplier); DISEASE: the plain armour, no penetration, no type, no Blood Violence. */
  if (INC2(r, I2_DBLADE)) {
    double cd = (100.0 <= chance) ? 100.0 : chance;
    cd = ((0.0 >= cd) ? 0.0 : cd) / 100.0;
    double w = n * chance01(0.06 * s->lm);
    /* every benefit of an attack: Attack_Increase, Predaplant Thorn, the crit (item_dmg adds one plain Potency) */
    double hit = (1.5 * dcs + r->potency * inc_thorn(r, 1)) * (1.0 + cd * (mult - 1.0)) * (1.0 + atk_inc(r, s, now)) - r->potency;
    if (INC_OFF) hit = 1.5 * dcs * (1.0 + cd * (mult - 1.0));
    double had = CLS_SRC(s, N_DBLADE);
    item_dmg(r, s, N_DBLADE, hit * w, t, now, 0, w);
    inc_code(r, s, t, now, w, chance, mult, CLS_SRC(s, N_DBLADE) - had, 2);  /* its item and class effects, lifesteal */
  }
  if (!(r->imask & I_SABER)) return;
  double c = (100.0 <= chance) ? 100.0 : chance;
  c = ((0.0 >= c) ? 0.0 : c) / 100.0;
  double w = n * chance01(0.50 * s->lm);
  /* the dummy is not a hero: PreDamage_Increase multiplies (raw + Potency) by 1 + Pet Damage */
  double pet = INC_OFF ? 0.0 : r->pet_sum + inc_pet_bonus(r, s);
  double raw = 1.5 * primary * (1.0 + c * (mult - 2.0));
  item_dmg(r, s, N_SABER, (raw + pet * (raw + r->potency)) * w, t, now, 0, w);
}
#endif

/* PreDamage_Enemies (PreDamageEvent 4, before evasion): one damage instance of mass m taken at now.
 * axe = the class's Axe-Mastery-like chance of this instance (passed through to cls_taken). */
void taken_event(const Row* r, St* s, double now, double m, double axe) {
  if (m <= 0.0) return;
  if ((r->imask & I_IDRA) && s->hp_on) {
    if (now >= s->ida_end) s->ida_next = now + 1.0;
    s->ida_end = now + 5.0;
  }
  cls_taken(r, s, now, m, axe);
  if (r->imask & I_BMASK) {
    /* same moment: one window, the misses multiply (exact) */
    if (s->bm_n > 0 && s->bm_t[s->bm_n - 1] == now) s->bm_q[s->bm_n - 1] *= 1.0 - m * chance01(0.08 * s->lm);
    else {
      if (s->bm_n >= INC_NBM) bm_active(s, now);
      if (s->bm_n < INC_NBM) { s->bm_t[s->bm_n] = now; s->bm_q[s->bm_n] = 1.0 - m * chance01(0.08 * s->lm); s->bm_n++; }
      else if (!s->status) s->status = 2;
    }
  }
  if (r->imask & I_SEAL) {
    double p = m * chance01(0.25 * s->lm);
    for (int k = 19; k >= 0; k--) { double move = s->seal[k] * p; s->seal[k] -= move; s->seal[k + 1] += move; }
  }
}

/* One attack of dummy j, mass m, at now (Hero_Attacked, PreDamage 4, evasion, landing, OnDamage). */
void cls_attacked(const Row* r, St* s, int j, double now, double m);
void cls_evade(const Row* r, St* s, int j, double now, double evaded);
void dummy_attack(const Row* r, St* s, int j, double m, double now) {
  s->tnow = now;
  int melee = j < melee_count(r->targets);
  double hit = 0.05 * s->hp_max;
  recover(r, s, now);
  double gain = 0.0;
  if (r->imask & I_PCB) gain += 3.0;
  if (r->imask & I_ICE) gain += 2.0 + (0.01 / 5.0) * r->mana_max;
  if (gain > 0.0) { double v = s->mana + m * gain; s->mana = (v < r->mana_max) ? v : r->mana_max; }
  if (r->imask & I_EVD) heal_plain(s, m * chance01(0.05 * s->lm) * 0.08 * r->mana_max);
  if (r->imask & I_MASO) heal_plain(s, m * 0.003 * s->hp_max);
  if (r->imask & I_SOD) item_magic(r, s, N_SOD, 125.0 * m * chance01(0.08 * s->lm), j, now, m * chance01(0.08 * s->lm));
  if (r->imask & I_CHAOS) item_magic(r, s, N_REFL, 12.0 * m, j, now, m);
  taken_event(r, s, now, m, chance01(0.05 * s->lm));
  cls_attacked(r, s, j, now, m);
  double land = m * hit_chance(r, s, now);
  double evaded = m - land;
  if (evaded > 0.0) {
    if (r->imask & I_DVEIL) { double v = s->mana + evaded * 0.04 * r->mana_max; s->mana = (v < r->mana_max) ? v : r->mana_max; }
    cls_evade(r, s, j, now, evaded);
  }
  if ((r->imask & I_EV13) && evaded > 0.0) item_magic(r, s, N_EVADE, 100.0 * evaded, j, now, evaded);
  if ((r->imask & I_PATH) && evaded > 0.0) item_magic(r, s, N_EVADE, 50.0 * evaded, j, now, evaded);
  if ((r->imask & I_EV16A) && evaded > 0.0) heal_ht(r, s, evaded * 0.025 * s->hp_max, 1);
  if (land > 0.0) {
    if (melee) {
      double back = 0.0, nb = 0.0;
      if (r->imask & I_SPIKE) { back += 0.10; nb += 1.0; }
      if (r->imask & I_THORN) { back += 0.10; nb += 1.0; }
      if (back > 0.0) item_magic(r, s, N_REFL, back * hit * land, j, now, nb * land);  /* native Spiked Carapace / Thorns: not NORMAL */
    }
    if (r->imask & I_DSCALE) item_dmg(r, s, N_REFL, 0.10 * hit * land, j, now, 0, land);
    if (r->imask & I_SUN) {
      double each = 0.15 * hit * land / (double)r->targets;
      for (int i = 0; i < r->targets; i++) item_dmg(r, s, N_SUNS, each, i, now, 1, land / (double)r->targets);
    }
    if (s->hp_on) hp_add(s, -land * hit * CLS_TAKEN_SCALE(r, s));
    if (r->imask & I_JADE) heal_ht(r, s, land * chance01(0.20 * s->lm) * 0.40 * hit, 1);
  }
  int k0 = 0;
  double t0 = dummy_next(s, j, &k0);
  (void)t0;
  s->dm[j][k0] -= m;
  if (s->dm[j][k0] < 1e-12) s->dm[j][k0] = 0.0;
  double frozen = 0.0;
  if ((r->imask & I_ICE) && now >= s->ice_ready) {
    frozen = m;
    s->ice_ready = now + ((hero_ratio(s, now) <= 0.40) ? 12.0 : 20.0);
  }
  double stun = (r->imask & I_NERUB) ? (m - frozen) * chance01(0.05 * s->lm) : 0.0;
  inc_ice(r, s, j, now, frozen, 1);
  dummy_push(s, j, k0 + 5, frozen);
  dummy_push(s, j, k0 + 3, stun);
  dummy_push(s, j, k0 + 2, m - frozen - stun);
  int lead = 0;
  while (lead < INC_NG && s->dm[j][lead] <= 0.0) lead++;
  if (lead > 0 && lead < INC_NG) {
    for (int i = 0; i < INC_NG; i++) s->dm[j][i] = (i + lead < INC_NG) ? s->dm[j][i + lead] : 0.0;
    s->db[j] += 0.5 * (double)lead;
  }
}

/* Spellcasts: Crown of the Highlord 3% max HP, Holy Scepter 2% max HP, Amber's Gaze 50 (doubled < 40%),
 * Crusader's Chestplate the mana cost, Tribal Staff 25% primary, Seraphim Staff 25 + 75% primary. */
void cast_heal(const Row* r, St* s, double now, double cost) {
  if (!s->hp_on) return;
  if (r->imask & I_HIGHL) heal_ht(r, s, 0.03 * s->hp_max, 1);
  if (r->imask & I_HOLYS) heal_plain(s, 0.02 * s->hp_max);
  if (r->imask & I_AMBER) heal_ht(r, s, 50.0 * ((hero_ratio(s, now) < 0.40) ? 2.0 : 1.0), 1);
  if (r->imask & I_CRUS) heal_ht(r, s, cost, 1);
  if (r->imask & I_TRIBAL) heal_ht(r, s, 0.25 * cls_primary(r), 1);
  if (r->imask & I_SERAPH) heal_ht(r, s, 25.0 + 0.75 * cls_primary(r), 1);
}

/* After an auto attack that dealt `dealt` to its target: lifesteal (AfterDamage_Global) and on-attack heals. */
void cls_lifesteal(const Row* r, St* s, double amount);
void attack_heal(const Row* r, St* s, double now, double dealt) {
  if (!s->hp_on) return;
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
    s->tnow = now;
    if (r->imask & I_REDC) heal_ht(r, s, heal, 1);
    else {
      /* Crimson Fury: no lifesteal above 38% health (the trigger skips it) */
      if (!((r->imask & I_CRIM) && hero_ratio(s, now) > 0.38)) cls_lifesteal(r, s, heal);
      heal_plain(s, heal);
    }
  }
  if (r->ht_atk_pct != 0.0 || r->ht_atk_flat != 0.0) heal_ht(r, s, r->ht_atk_flat + r->ht_atk_pct * s->hp_max, 1);
  if (r->imask & I_EARTH) heal_ht(r, s, 10.0 + 0.20 * cls_primary(r) + 0.03 * r->mana_max, 1);
  if (r->imask & I_MOON) heal_ht(r, s, 0.035 * r->mana_max, 1);
}

/* the same for n expected code attacks that dealt `dealt` together */
void attack_heal_n(const Row* r, St* s, double now, double dealt, double n) {
  if (!s->hp_on || n <= 0.0) return;
  double ls = r->lifesteal;
  if (r->imask & I_BREAV) ls += 0.13;
  else if (r->imask & I_SERA) ls += 0.10;
  double heal = ls * dealt / n;
  if (r->imask & I_REDC) heal += 10.0 + LEVEL;
  if (r->imask & I_GORE) {
    double part = (0.01 / 2.0) * 5300.0, cap = 0.03 * s->hp_max;
    heal += (part > cap) ? cap : part;
  }
  if (heal >= 1.0 && hero_ratio(s, now) < 1.0) {
    s->tnow = now;
    if (r->imask & I_REDC) heal_mod(r, s, heal, n, 1, 1, 1);
    else {
      if (!((r->imask & I_CRIM) && hero_ratio(s, now) > 0.38)) cls_lifesteal(r, s, heal * n);
      heal_plain(s, heal * n);
    }
  }
  if (r->ht_atk_pct != 0.0 || r->ht_atk_flat != 0.0)
    heal_mod(r, s, r->ht_atk_flat + r->ht_atk_pct * s->hp_max, n, 1, 1, 1);
  if (r->imask & I_EARTH) heal_mod(r, s, 10.0 + 0.20 * cls_primary(r) + 0.03 * r->mana_max, n, 1, 1, 1);
  if (r->imask & I_MOON) heal_mod(r, s, 0.035 * r->mana_max, n, 1, 1, 1);
}

/* The next incoming event: dummy hit, model heal, Idrassil tick. */
double inc_next(St* s, int targets, int* hit_j, int* hit_k) {
  double next = 1.0e9;
  *hit_j = -1; *hit_k = -1;
  if (s->hits_on) {
    for (int j = 0; j < targets; j++) {
      int k;
      double t = dummy_next(s, j, &k);
      if (t < next) { next = t; *hit_j = j; *hit_k = k; }
    }
  }
  if (s->hp_on && s->hp_next_heal < next) next = s->hp_next_heal;
  if (s->hp_on && s->ida_next < s->ida_end && s->ida_next < next) next = s->ida_next;
  return next;
}

/* Run the incoming event at `moment` (inc_next's value). */
void inc_event(const Row* r, St* s, double moment, int hit_j, int hit_k, int targets) {
  s->tnow = moment;
  if (s->hp_on && s->ida_next < s->ida_end && moment == s->ida_next) {
    heal_ht(r, s, 0.02 * s->hp_max, 1);
    s->ida_next += 1.0;
  } else if (hit_j >= 0 && moment == s->db[hit_j] + 0.5 * (double)hit_k) {
    dummy_attack(r, s, hit_j, s->dm[hit_j][hit_k], moment);
  } else {
    heal_ht(r, s, 0.75 * s->hp_max, CLS_INT_HERO);
    s->hp_next_heal += 3.0;
    /* Bloodlord's Regalia: every 3 s, 20% of the stored healing x (1 + 0.06 x level) to every enemy in 500 */
    if (r->imask & I_BLOOD) {
      double dmg = 0.20 * s->bl_store * (1.0 + 0.06 * LEVEL);
      if (dmg >= 1.0) for (int i = 0; i < targets; i++) item_dmg(r, s, N_BLOOD, dmg, i, moment, 0, 1.0);
      s->bl_store = 0.0;
    }
  }
  dinc_update(r, s);
}
"""
