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

# Item effects of 2026-12-23 (docs/defense-model.md, "Item effects"): bits of Row.x3 (pinc column 18, first copy only).
# The numbers are the map's (triggers and object data), not always the tooltip's.
INC_BITS3 = {
    # damage multipliers, auras and buffs
    "I02N": 0,    # Void Hunter: the marked unit (last attacked / targeted: dummy 0) DamageIncrease + 0.25, the others x 0.95
    "I0VD": 1,    # Unstable Energy Rod: + 0.12 Magical and Physical Type
    "I06R": 2,    # Runic Gauntlets: the bound spell grants + 0.25 typed damage for 4 s (+ 0.15 when it is the Q)
    "I02O": 3,    # War Drums: Endurance Aura + 0.12 attack speed and Attack_Increase + 0.15, hero and summons
    "nflg": 4,    # General's Warhelm: Endurance Aura
    "I0TY": 5,    # Witchcraft Relic: Endurance Aura
    "I077": 6,    # Soothing Harp: + 12 crit chance (summons too), + 4 mana on a critical attack
    "I0IF": 7,    # Jade Forest Sabatons: + 0.10 Luck
    "I0IG": 8,    # Staff of Dark Rituals: + 5 Potency (+ 2 per allied hero with the buff: none in solo)
    "I0UE": 9,    # Belt of the Warchief: + 12 Mastery
    "I0IN": 10,   # Cenarion Helm: + 0.12 Haste, + 0.08 Luck with the Glyphs of Fortune, Thunder and Renewal (I08T has two)
    "I08T": 11,   # gives Glyph of Thunder: a spellcast 18% x Luck: 35 + 2 x primary to every enemy in 600
    "rej6": 12,   # Archdruid's Cowl: DamageIncrease + 0.15 at >= 75% mana (hero)
    "tmsc": 13,   # Progenitor Orb: DamageIncrease + 0.0025 x the lowest attribute (hero and summons)
    "sor3": 14,   # Hand of Hatred: DamageIncrease + 0.05 (the only player of the game)
    "I0T1": 15,   # Echo of the Night Forest: attack speed + 0.15 x mana%, Magical Type + 0.06 x mana%
    "I0D5": 16,   # Soulcrown: Haste + 0.10 at >= 75% mana
    "I0SP": 17,   # Butterfly: + 0.01 Luck per hero attack, at most 17
    "I0H8": 18,   # Hammer of Twillight: a sprite per cast (10 s), + 0.02 Haste each, at most 8
    "I0P0": 19,   # Stormpike: an attack 20% x Luck: Haste + 0.05 / 0.10 / 0.15 for 8 s, attack speed + 0.15 at the third
    "I0IQ": 20,   # Thorim's Hand: every 25 s 8 s of + 0.30 attack speed and Chain Lightnings on attacks
    "I0IJ": 21,   # Windseeker: a cast 20% x Luck: + 0.18 attack speed 6 s
    "I0H9": 22,   # Jade Wolf Statue: a Q cast 15% x Luck: + 8 Mastery 4 s
    # armour of the target
    "I0DE": 23,   # Claw of Soggoth: faerie fire A0PD - 5 (4 s) on every attack
    "I007": 24,   # Phantom's Blade: Corruption AIcb - 3 on every attack
    "I0IA": 25,   # The Shadow Seal: Dread Aura A071 - 2 in 400
    "I0NF": 26,   # Shroud of the Nathrezim: Dread Aura A071 - 2 in 400
    # attacks
    "I0D7": 27,   # Emerald Sword: Luck x 100%: 150 MAGIC
    "I00F": 28,   # Cinderblade: 10% x Luck: 174 - 192 MAGIC
    "I072": 29,   # Eredar's Grasp: 25% x Luck: 75 + 4% max mana Magical
    "I0J2": 30,   # Aruthar's Warblade: two hits of 5 + level
    "I026": 31,   # Viper: a target under its slow (3 s) takes 0.25 x DCS
    "I02A": 32,   # Band of Flame: 12 per negative buff of the target
    "I03A": 33,   # Claw of N'zoth: the first attack on a unit + 250
    "I073": 34,   # Armageddon's Blade: a critical attack: 175 Physical to the enemies within 200 of the target
    "I065": 35,   # Sunfire Sword: cleave 0.15 (ENHANCED); immolation
    "I0DJ": 36,   # Windcutter: cleave 0.10 (ENHANCED)
    "I0D2": 37,   # The White Ram: the next attack within 4 s of a cast + 1.25 x DCS Physical
    "I0CX": 38,   # Stormforged Axe: 20% native chain lightning 250 x 0.9^k on 4 units
    "I03O": 39,   # Tidebringer: 20% native wave of 100
    "sor7": 40,   # Arcane Reaper: native feedback, 8 mana x 5
    "I0GJ": 41,   # Darkflayer: any damage 3% x Luck (0.2 s): 2 x DCS DISEASE as an attack
    "I0D6": 42, "I0ON": 43, "I0IW": 44, "war2": 45,  # native bash 15%, 1 s
}
# bits of Row.x4 (pinc column 19)
INC_BITS4 = {
    # spellcasts
    "I0FE": 0,    # Faerie Charm: 0.60 x primary MAGIC to every enemy in 500, each again on 25% x Luck
    "I071": 1,    # Skull of Ravius: 0.35 x primary MAGIC to every enemy
    "I0HK": 2,    # Staff of the Magister: a cast on an enemy: 40 + 8% max mana Magical
    "I0ID": 3,    # Witchwood Sword: a cast on an enemy: (40 + 0.75 x all stats) x (1 + 0.01 x lowest attribute) Magical
    "I0ST": 4,    # Witchwood Sword (Physical)
    "I0SZ": 5,    # Raging Core Pendant (Physical): 25 + max(4.5% max HP, 6% max mana) to a random enemy; 25% x Luck both types
    "I0T0": 6,    # Raging Core Pendant (Magical)
    "shrs": 7,    # Darkflayer Skull: 10% max HP to a random enemy
    "olig": 8,    # Soulchain Talisman: 50 x (1 + 0.10 x Mastery) to the bound enemy
    "I0OO": 9,    # Eye of Discord: Insanity 8 s on the targeted enemy: its attacks deal 20 + 0.6 x primary around it
    "I01F": 10,   # Skyfeather Crown: the spirit of the bound spell, 25 + 3 x level every 0.45 s, empowered by casts
    "I00O": 11,   # Serpent Staff: (80 - 8 x wards)% x Luck: a ward (12 s) shooting 25 + 0.10 x DCS every 1.4 s
    "flag": 12,   # The Hive Ring: 20% x Luck: the summons' base damage + 30% for 10 s
    # on their own
    "I029": 13,   # Arcane Ring: 20 spell damage every 0.5 s to a random enemy
    "I02M": 14,   # Vane's Fate: 25 every 0.5 s
    "sor2": 15,   # Deranged Cannon: 200 every 3 s
    "I01Z": 16,   # Silver Bow: every 2.25 s an attack of 1.35 x DCS
    "sor8": 17, "I0IO": 18, "I0DR": 19,  # permanent immolation A0KH: 20 per second (one ability: I065 has the same one)
    "I039": 20,   # Radiation Gauntlets: 25 to every enemy every 1.25 s
    # stores and cooldowns
    "I00N": 21,   # Sanguine Gaze: every 6000 damage: 240 MAGIC to every enemy
    "I0SV": 22,   # Dinokeeper's Rod: 25% of the summons' damage comes back on typed damage
    "I0NH": 23,   # Mok'Nathal Vestment: an enemy attack 35% x Luck (0.2 s): 1.5 x DCS Physical
    "pgin": 24,   # Dragonscale Leggings: a Healing Type cast: 4 s, attackers take 60
    "I0E4": 25,   # Colossal Sledgehammer: a stun deals 100, stuns last 25% longer
    "I07L": 26,   # Convergence of Fates: - 1.5 s on base cooldowns of 10 s and more
    "I06Q": 27,   # Temporal Manipulator: - 0.5 s on them
    "uflg": 28,   # Vial of Arcpower: resets the Q every 25 s (used as soon as the Q cools down)
    "I09F": 29,   # Frostwolf Insignia: the summons' attacks Chill
    "I0VA": 30,   # Beads of Madness: enemies attack 15% faster and take 15 with each attack
    "I0GT": 31,   # Ocean Chestplate: + 0.5% max mana per second while mana% < health%
    "I0D9": 32,   # Robes of Azshara: mana 1% of the damage dealt
    # class items
    "I0SE": 33,   # Priest: a tick of Shadow Word: Pain 12% x Luck applies it again
    "I0SG": 34,   # Priest: the Naaru 4 s longer
    "I0SH": 35,   # Priest: Radiance - 2 s
    "I0SI": 36,   # Priest: Mind Spike x 1.25
    "I08V": 38,   # Living Wand: heals + 25% on a hero at or below 40% health
    "I0RX": 37,   # Feral Druid: entering a form + 20 Mastery 10 s, leaving it restores 20% max mana
}
# Item effects of 2026-12-24: bits of Row.x5 (pinc column 20): the Use buttons and what the second audit found.
# A Use button is pressed as soon as it is ready, from the first moment of the fight on, and costs no time (ASSUMPTION).
INC_BITS5 = {
    # Use: damage and summons
    "I01R": 0,    # Trident of Atal'ai: 300 native spell damage to every enemy in line, 50 s
    "I0F8": 1,    # Drough's Scimitar: the same ability
    "I02P": 2,    # Scepter of Azjol-Nerub: nnwl, 45 + 1d5 every 1.2 s for 35 s, 80 s
    "rots": 3,    # Shugi Staff: four nmtw, 32 every 1.4 s, cleave 30%, 45 s, 45 s
    "I09J": 4,    # Manual of Dark Arts: nfel, 55 every 1.35 s, Feedback 3, 60 s, 80 s (I0DR has the same button)
    "I0D3": 5,    # Nether Orb: n01E, 64 every 1.6 s for 30 s, 120 s
    "I094": 6,    # Stormwarden's Vigil: 30% of the current mana to the enemies in 300, stun 3 s, 40 s
    "I0DQ": 7,    # Frozen Crystal: 200 to the target, 100 to the others, 75 s
    "I0TN": 8,    # Sheep Stick: 3 + 3 x 40% x Luck sheep, 200 each to every enemy in 250, 25% x Luck stun 1 s, 60 s
    # Use: buffs and mana
    "I082": 9,    # Armlets of Harren: + 15 attack damage, 20% lifesteal 15 s, 60 s
    "I0EQ": 10,   # Northsea Anchor: attack damage x 1.5 for 8 s, 20 s
    "I0F9": 11,   # Pirate Hat: + 20% of the base and attribute damage 10 s, 35 s
    "I05B": 12,   # Sorceress Power Staff: + 200 mana, 40 s
    "I068": 13,   # Eredar Skull: 200 health into 200 mana, 20 s
    "I0CW": 14,   # Heart of Darkness: the same ability
    "I05N": 15,   # Bloodhowl: halves the health, 8 s: + 0.10 Haste, attacks and Physical Type + 1% per 40 health lost, 20 s
    # attacks, casts, time
    "I02T": 16,   # Maelstrom's Fury: Arc Striking (x 1.4 with the glyph); a cast 25% x Luck: + 0.25 attack speed 8 s
    "I0NI": 17,   # Infinity Breaker: an attack 20% x Luck: 40 + 1.5 x primary Magical; after the Q surely and x 1.2
    "I04J": 18,   # Orb of Unstable Magic: every 3rd Magical cast 0.20 x primary x the sum of the 3 base cooldowns
    "I0AL": 19,   # Earthshaper: every 4 s 30 + 1.5 x DCS Physical, a cast shortens it
    "I07K": 20,   # Staff of Kil'jaeden: every 1.25 s 10 + 0.15 x DCS Physical to every enemy, three times to a single one
    "I009": 21,   # Blackwater Cutlass: Physical Type + 0.15 x mana%
    "I05E": 22,   # Tome of Supreme Power: Magical Type + 0.15 x mana%
    "I0AJ": 23,   # Band of Malygos: Magical Type + 0.005 per point of mana regeneration
    "I0D8": 24,   # Belt of Ulduar: + 7 Potency x mana%
    "I044": 25,   # Gorehowl: Physical Type + 1% per 4% of the target's missing health
    "I027": 26,   # Dragonslayer: + 5 + 3 x level attack damage; x 1.15 against bosses
    "I060": 27,   # Tol'vir Belt of Life: + 10 max health per Mastery
    # a spell on a friendly hero (the hero itself in solo: SPELLS flag S)
    "I0QU": 28,   # Springheaven Wand: 12 s, every cast zaps an enemy for 1.4 x primary x (1 + 0.01 x Mastery)
    "I054": 29,   # Cleric Rod: Bless 12 s, attack damage x 1.2
    # healing, mana, defence
    "I0HT": 30,   # Runesword: every 7th attack a shield for 15 s: attacks restore 3 + 0.4% max mana
    "I0J5": 31,   # Blood Knight's Greatsword: heals 10% of the damage dealt (Shroud of the Nathrezim too)
    "I0SM": 32,   # Moonglade Crown: Healing Type casts refund 30% of their cost
    "I07X": 33,   # Staff of the Emerald Keeper: an overheal: + 0.20 attack speed 8 s
    "I0SQ": 34,   # Tol'vir Gloves of Life: aura + 5% Healing Power, + 1% per 3 Mastery
    "I085": 35,   # Greatstaff of Elune: + 20% Healing Power above 70% mana, heals restore 2% as mana
    "sor4": 36,   # Gurubashi Warcrown: heals restore 1% as mana
    "I00C": 37,   # Orb of Light: a Healing Type cast restores 7% of the missing health
    "I0VB": 38,   # Spark of the Titans: Glyph of Class Mastery with every bonus, renewed by every Q
    # class items
    "I0U3": 39,   # Berserker: Venomous Axes damage 5% x Luck stun 1 s
    "I0UZ": 40,   # Feral Druid: Swipe stuns 1.25 s
    # scenarios (SCN_MOVE / SCN_BOSS): nothing against the standing dummies
    "I0HZ": 41,   # Motion-powered Enhancer Cape: x 1.12 while moving
    "I0GL": 42,   # Stone of Jordan: DamageIncrease + 0.25 against bosses
    "wild": 43,   # Gladiator's Warmace: + 0.13 against bosses
    # the last audit (2026-12-24)
    "I0II": 44,   # Tol'vir Desert Ring: Sand Aura, the enemies attack 15% slower
    "I08L": 45,   # Frostguard: Frost Aura, 18% slower
    "I0JL": 46,   # Oblivion's Edge: a cast on an enemy Curses it: its attacks miss for 2.5 s
    "I01E": 47,   # Blood Mage Orb: a Q cast leaves a Blood Globe: 15% max health (Healing Type), taken at once
    "I0SS": 48,   # Witchwood Staff: a spell on a friendly unit: 50 + 15% of the missing health (Healing Type)
    "I0SO": 49,   # Robes of the Lifebinder: + 15% Healing Power for every hero at or below 40% health
}
# the glyphs I0EN, I0H4, I0HB and I0H3 as bits of x5 (set in inc_sheet_ex) and their bits in the GLYPH_BITS of the classes
# (Hellfire: Mage and Priest have it in their own kernels, bit 4)
GLYPH_BITS5 = {"ARC": 50, "REN": 51, "CMAST": 52, "HELLF": 53}
GLYPHS5 = {"I0EN": 17, "I0H4": 18, "I0HB": 19, "I0H3": 20}
EX_ITEMS = frozenset(INC_BITS3) | frozenset(INC_BITS4) | frozenset(INC_BITS5)
EX_SOURCES = ("Предметы: проки с атак", "Предметы: урон с каста", "Предметы: по времени и с кнопки", "Предметы: накопители",
              "Предметы: дополнительные атаки", "Предметы: призванные помощники", "Предметы: удары без проков")

# Buttons of every class (the kernel's cast ids, host ACTION_NAMES): what the map's spellcast triggers see.
# Q: the class's Q ability; T: cast on an enemy unit; M / P / H: Magical / Physical / Healing Type (CDR_Cast_And_Spell_
# Types); B: the spell bound to Runic Gauntlets and Skyfeather Crown (the better of the Q at 0.15 / cooldown and the
# shortest other cooldown at 0.25 / cooldown; several candidates: the first one the rotation casts); S: cast on a friendly hero, in solo the hero itself (Targeted_Buffs);
# then the base cooldown and the mana cost.
SPELLS = {
    "berserker": ("QPB 10 30", "TP 20 25"),
    "death_knight": ("M 12 0", "TMB 8 0", "QTMH 7 0", "TM 10 0", " 14 0"),
    "demon_hunter": (" 10 0", " 10 25", " 10 25", " 10 0", "QTM 10 15", "MB 10 20", " 12 20"),
    "dragon_sentinel": (" 0 0", "HBS 7 15", "MB 8 20", "B 8 20", "QTMH 7 15", "TMB 8 10"),
    "druid": ("QTM 8 20", "M 14 30", "MB 10 35", "MH 12 40"),
    "feral_druid": ("PB 6 15", "TP 10 10", " 12 20", "QH 9 15"),
    "hunter": (" 30 30", " 15 20", "QTP 8 15", "PB 7 10", "P 7 20"),
    "mage": ("QTM 8 30", " 13 40", "TMB 8 0", "M 13 40"),
    "monk": ("QM 6 12", "MB 6 12", " 6 12", "HS 6 12"),
    "necromancer": ("QM 6 20", "TM 12 25", " 13 25", "HBS 5 25", "TH 6 20"),
    "paladin": ("QMH 6 15", "MB 4.5 5", "TM 18 0"),
    "priest": ("TMB 6 15", "TM 8 25", "M 10 40", "MH 16 30", "H 8 35", "QHS 6 20"),
    "rogue": (" 5 0", "T 25 0", "QTP 9 15", " 10 10", "P 9 18", "PB 7 15"),
    "shaman": ("QM 7 20", "MBS 13 25", "B 15 35", "TMB 8 20", "B 16 40"),
    "siren": (" 25 0", " 10 25", "QMB 5 15", "H 10 10", "M 15 30"),
    "tidewarrior": (" 10 20", " 18 30", "MB 9 15", "Q 6 10", "S 12 15"),
    "tinker": (" 5 20", " 21 50", "B 5 15", "M 15 25", "QTP 4 10", "H 10 25"),
    "warlock": ("M 12 40", "HB 6 40", "QTM 7 35", " 12 40", "TMH 3 20", " 4 0"),
    "warrior": (" 10 10", "PB 8 15", "QTPH 6 10", " 10 10"),
    "windmaster": (" 35 35", "P 12 20", "Q 6 10", "TP 9 15", " 12 20", "B 3 0"),
    "witch_doctor": (" 12 30", " 12 30", "QMB 5.5 20", "T 25 40", "H 12 30"),
}
_FLAG = {"Q": 1, "T": 2, "M": 4, "P": 8, "H": 16, "B": 32, "S": 64}


def spell_code(hero: str) -> str:
    flags = [sum(_FLAG[c] for c in v.split(" ")[0]) for v in SPELLS[hero]]
    cds = [float(v.split(" ")[1]) for v in SPELLS[hero]]
    costs = [float(v.split(" ")[2]) for v in SPELLS[hero]]
    n = len(flags)
    return (f"__constant int INC_SPELL_F[{n}] = {{{', '.join(map(str, flags))}}};\n"
            f"__constant double INC_SPELL_CD[{n}] = {{{', '.join(map(str, cds))}}};\n"
            f"__constant double INC_SPELL_COST[{n}] = {{{', '.join(map(str, costs))}}};\n")


# per-piece doubles (pinc), first copy only
NINC = 21
# evasion hit-chance factors of PreDamage_Reduce (multiplicative)
HIT_FACTOR = {"I07A": 0.88, "I07C": 0.87, "I0IS": 0.84, "I0SU": 0.84, "I0DL": 0.82, "evtl": 0.95, "rwiz": 0.95,
              "rump": 0.95, "dust": 0.95, "I051": 0.92, "I0BM": 0.90, "I0U9": 0.90}
RECV_MOD = {"I0C4": 0.15, "I06I": 0.18, "I05V": 0.10, "fgrd": -0.30, "I025": -0.50, "oven": 0.12}
OWN_EXTRA = {"I06I": 0.12, "I080": 0.15}  # Husk of Nordrassil: 30% for the hero's own Healing Type effects; Queen's Scepter
HT_ATTACK = {"I0NE": (0.0, 0.03), "I06F": (10.0, 0.01)}  # attacks restore flat + % max HP (Healing Type)
REGEN_MAXHP = {"I06L": 0.01, "modt": 0.01}
HEAL_FLAT = {"I07D": 8.0, "I062": 5.0, "rde3": 3.0, "I03N": 5.0}
HEAL_FLAT_INT = {"I062": 0.05}
HEAL_POT = {"I0EZ": 0.5}
POOL_FLAT = {"I0AM": 0.03}            # Voodoo Doll
VOODOO = {"spsh": 1.0}                # Ancient Voodoo Doll

# Builds with any of these items depend on the incoming-hit model.
INCOMING_ITEMS = frozenset(INC_BITS) | set(INC_BITS2) | set(HIT_FACTOR) | set(RECV_MOD) | set(HT_ATTACK) | set(REGEN_MAXHP) \
    | set(HEAL_FLAT) | set(HEAL_POT) | set(POOL_FLAT) | set(VOODOO) | EX_ITEMS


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
            sum(int(v) for v in re.findall(r"\+(\d+)% Pet Damage\b", tip)) / 100.0,  # Pet Damage: every copy (INC_COPY)
            float(1 << INC_BITS3[code]) if code in INC_BITS3 else 0.0, float(1 << INC_BITS4[code]) if code in INC_BITS4 else 0.0,
            float(1 << INC_BITS5[code]) if code in INC_BITS5 else 0.0]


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
            + "#define INC2(r, x) ((((ulong)(r)->im2) & (x)) != 0)\n"
            + "\n".join(f"#define X3_{code} (1UL<<{bit})" for code, bit in INC_BITS3.items()) + "\n"
            + "\n".join(f"#define X4_{code} (1UL<<{bit})" for code, bit in INC_BITS4.items()) + "\n"
            + "\n".join(f"#define X5_{code} (1UL<<{bit})" for code, bit in (INC_BITS5 | GLYPH_BITS5).items()) + "\n"
            + "".join(f"#define G_{k} (1u<<{bit})\n" for k, bit in zip(GLYPH_BITS5, GLYPHS5.values()))
            + "\n".join(f"#define N_X{k} (NSRC - {len(EX_SOURCES) - i})" for i, k in enumerate("ACPSTUR")) + "\n")


INC_ROW_FIELDS = r"""
  ulong imask;
  double regen, regen_pct, heal_power, lifesteal, recv_mod, own_extra, ht_atk_pct, ht_atk_flat, heal_flat, heal_flat_int;
  double heal_pot, pool_flat, voodoo, armor_hero, regen_hp, hitmul, item_armor, im2;
  double im3, im4, im5; ulong x3, x4, x5;  /* item effects (INC_BITS3 .. INC_BITS5) */
  double b_haste, b_aspd, b_mast, b_mag, b_phys, b_luck;  /* the sheet before the timed buffs (inc_dyn) */
  double x_phys0;  /* CLS_PHY of the classes without Physical Type */
  double b_pot, b_dcs, b_ls;
  double x_low, x_pool, x_sum, x_arm0, x_arm; int x_any, x_dyn, x_base, x_hits, x_arm_on;
  double pet_sum, beast;  /* Pet Damage of items and ESC points; the Beastfury glyph (summon crit chance + 25) */
"""

INC_ST_FIELDS = r"""
  double hp_max, hp_health, hp_next_heal, hp_cap; int hp_on, hits_on;
  double db[MAXT], dm[MAXT][INC_NG];
  double nx_t[MAXT], nx_at; int nx_k[MAXT], nx_j, nx_ok;  /* the next attack of every dummy and of them all (dummy_note, inc_next) */
  double dinc;
  double bm_t[INC_NBM], bm_q[INC_NBM]; int bm_n;
  double seal[21];
  double ice_ready;
  double rg_t, bl_store, ida_end, ida_next;
  double tnow;  /* moment of the event being processed (class hooks without a time argument) */
  double cu_e[MAXT][5], cu_m[MAXT][5]; int cu_n[MAXT];  /* Dark Ranger's Longbow Curse A0IY (3 s) per dummy */
  double ap_e[MAXT][3][5], ap_m[MAXT][3][5]; int ap_n[MAXT][3], ap_on;  /* Apocalypse B08A / B08B / B08C (3 s) per dummy */
  double bv_p[MAXT], bv_w[MAXT]; int bv_on, bv_g, bv_any, ca_any, tick;  /* per-damage procs: pending damage instances per dummy, their time */
  double rv_ready, rv_w; int rv_t;  /* Black Raven: the player's 2 s timer, the hero's last damage (time, dummy) */
  double dn_p[MAXT], sw_p[MAXT], dn_ready;  /* Dinokeeper / Swimsuit: pending procs per dummy; the 0.2 s cooldown */
  double cold_p[MAXT], hg_n, swarm_next, last_w;  /* Coldspine pending Magical hits; Hourglass procs; Swarm timer */
  double ax_n;  /* attacks of the hero so far (Dinokeeper's Axe) */
  double xb_e[6][INC_XB], xb_q[6][INC_XB]; int xb_n[6];  /* timed buffs: sprites I0H8, I0IJ, I0H9, the Hive Ring, I02T, I0IW */
  double sk_e[INC_XB], sk_m[INC_XB][3]; int sk_n;  /* Stormpike stages: windows of 8 s */
  double iq_ready, iq_until, rg_until, ram_until, vip_e[MAXT], first_n[MAXT], uf_ready, gj_ready, nh_ready, nh_p, pg_until;
  double x_now, x_mana_t, x_seen, x_chance, x_mult, sg_base, rod_seen, rod_store, rod_c[MAXT][2], cl_acc, cl_seen;
  double xp_next[7]; int cq_i[INC_CQ], cq_n; double cq_t[INC_CQ];
  double ins_until, avi_until, avi_next, avi_emp[3], wd_e[INC_WD], wd_next[INC_WD], wd_m[INC_WD]; int wd_n, code_at, sch_on, bound_x, x_on;
  double sch_t[MAXT];
  double lk_t[3][INC_LK], lk_w[3][INC_LK]; int lk_n[3];  /* procs of the last 0.2 s: Darkflayer, Dinokeeper's Warmace, the class's */
  double cz_until, dcs_add, arc_n, bh_next, bh_until, bh_v, ig_until, sh_until, bl_until, et_until, cm_until, ht_n, ht_until, ni_c, om_acc, hl_seen;
  double ea_next, ea_per, hf_next, us_next[6], mn_a, mn_b, sl_p[MAXT], sl_w[MAXT]; int om_n, cq_z[INC_CQ];
  double per_at, us_at;  /* the first moment of inc_periodic / inc_use at which something is due */
#if SCN_BOSS || SCN_MOVE
  double scn0[64];
#endif
  const Row* xr;  /* the row of this fight */
  int noarm;  /* the next item_dmg is DAMAGE_TYPE_MAGIC (item_magic) */
  double ca_p[MAXT], ca_e[MAXT], ca_q[MAXT], ca_x[MAXT], ca_c[MAXT], ca_m[MAXT], ca_d[MAXT], ca_w[MAXT]; int ca_on;  /* pending code attacks (inc_code) */
"""

INC_HEAD = "#ifndef INC_OFF\n#define INC_OFF 0\n#endif\n#ifndef SCN_BOSS\n#define SCN_BOSS 0\n#endif\n#ifndef SCN_MOVE\n#define SCN_MOVE 0\n#endif\n#define INC_NG 8\n#define INC_NBM 160\n#define INC_XB 40\n#define INC_CQ 12\n#define INC_WD 24\n#define INC_LK 8\n" + _defines() + r"""
/* The engine takes armour off DAMAGE_TYPE_NORMAL only; DAMAGE_TYPE_DISEASE gets the plain armour from PreDamage_Increase
 * (Func041). ENHANCED (the Sulfuras echo, cleaves), MAGIC ("Spell Damage" of the map's legend) and UNIVERSAL ignore it.
 * INC_ENH(x): the armour factor x of ENHANCED / MAGIC damage (INC_OFF: the frozen Part A model kept it). */
#define INC_NO_ARMOUR (!INC_OFF)
#define INC_ENH(x) (INC_NO_ARMOUR ? 1.0 : (x))
/* ESC points (map R004 / HealingPower_Items): + 30 max health and + 1% Healing Power each */
/* + LVL_HP: CLS_LVL_HP per level-up (techs R00G / R00A / R00B / R00C, "Per Level Health") */
#ifndef LVL_OFF
#define LVL_OFF INC_OFF  /* tests turn the per-level stats off or on by themselves */
#endif
#define INC_ESC_HP(pts) ((INC_OFF ? 0.0 : 30.0 * (double)(pts)[0]) + (LVL_OFF ? 0.0 : CLS_LVL_HP * (LEVEL - 1.0)))
/* every level-up: + 2 attack damage (R00D "Per Level Damage", DCS too) and + 10 max mana (R009 "Per Level Mana") */
#define LVL_DAMAGE (LVL_OFF ? 0.0 : 2.0 * (LEVEL - 1.0))
#define LVL_MANA (LVL_OFF ? 0.0 : 10.0 * (LEVEL - 1.0))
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
    (r)->item_armor += (a)[15]; (r)->im2 += (a)[16]; (r)->im3 += (a)[18]; (r)->im4 += (a)[19]; (r)->im5 += (a)[20]; } while (0)
"""

INC_C1 = r"""
/* exp / log / pow by plain sums: the same bits on every OpenCL device (the frozen fights are compared by bits) */
double inc_exp(double x) {
  int k = 0;
  while (fabs(x) > 0.5) { x *= 0.5; k++; }
  double v = 1.0;
  for (int i = 16; i > 0; i--) v = 1.0 + v * x / (double)i;
  while (k-- > 0) v *= v;
  return v;
}
double inc_ln(double y) {  /* y > 0 */
  int k = 0;
  while (y < 0.75) { y *= 2.0; k--; }
  while (y > 1.5) { y *= 0.5; k++; }
  double z = (y - 1.0) / (y + 1.0), q = z * z, v = 0.0;
  for (int i = 25; i > 0; i -= 2) v = v * q + 1.0 / (double)i;
  return 2.0 * z * v + (double)k * 0.6931471805599453;
}
double inc_pow(double x, double y) {
  if (y == 0.0 || x == 1.0) return 1.0;
  return (x > 0.0) ? inc_exp(y * inc_ln(x)) : 0.0;
}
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
  r->im3 = 0.0; r->im4 = 0.0; r->im5 = 0.0; r->x3 = 0UL; r->x4 = 0UL; r->x5 = 0UL; r->x_any = 0; r->x_dyn = 0; r->x_base = 0; r->x_hits = 0; r->x_arm_on = 0;
  r->x_pool = 0.0; r->x_sum = 0.0; r->x_arm = 0.0; r->x_arm0 = 0.0; r->x_low = 0.0; r->x_phys0 = 0.0;
}
#ifndef CLS_MAG  /* the Row fields of the Magical / Physical Type bonus */
#define CLS_MAG magic_add
#define CLS_PHY phys_add
#endif
#define X3(r, b) (((r)->x3 & (b)) != 0)
#define X4(r, b) (((r)->x4 & (b)) != 0)
#define X5(r, b) (((r)->x5 & (b)) != 0)
#ifndef CLS_DCS_ROW  /* the Row field that holds the item (or the whole) attack damage; CLS_DCS_ST: the state's copies of it */
#define CLS_DCS_ROW damage
#endif
#ifndef CLS_DCS_ST
#define CLS_DCS_ST(r, s, d)
#endif
#ifndef CLS_ITEM_DMG  /* the part of the attack damage that is neither the base damage nor the attribute bonus */
#define CLS_ITEM_DMG(r) ((r)->b_dcs)
#endif
#ifndef CLS_HIDDEN  /* the hero is invisible (Stealth) */
#define CLS_HIDDEN(s) 0
#endif
#ifndef CLS_KEEP  /* the share of a spell's cost the refunds of the items leave */
#define CLS_KEEP(r) (1.0 - (r)->cast_refund)
#endif
#define X5_DCS (X5_I082 | X5_I0EQ | X5_I0F9 | X5_I054)
#define X5_DYN (X5_DCS | X5_I05N | X5_I02T | X5_I009 | X5_I05E | X5_I0D8 | X5_I044 | X5_I07X)
#define X3_ENDUR (X3_I02O | X3_nflg | X3_I0TY)
#define X3_DYN (X3_I06R | X3_I0T1 | X3_I0D5 | X3_I0SP | X3_I0H8 | X3_I0P0 | X3_I0IQ | X3_I0IJ | X3_I0H9)

/* the sheet without the timed buffs */
void inc_base(Row* r) {
  r->b_haste = r->haste; r->b_aspd = r->aspd; r->b_mast = r->mastery; r->b_mag = r->CLS_MAG; r->b_phys = r->CLS_PHY;
  r->b_luck = r->luck; r->b_pot = r->potency; r->b_dcs = r->CLS_DCS_ROW; r->b_ls = r->lifesteal;
}
/* the constant part of the item effects; every class sheet has its r->... fields filled by now */
void inc_sheet_ex(Row* r) {
  if (INC_OFF) return;  /* the frozen model: x3 = x4 = 0 */
  r->x3 = (ulong)r->im3; r->x4 = (ulong)r->im4;
  const int thunder = !INC_OFF && GM(r, G_THUN);  /* the glyph itself (I0H5): one roll with I08T */
  r->x5 = (ulong)r->im5;
  if (GM(r, G_ARC)) r->x5 |= X5_ARC;
  if (GM(r, G_REN) || X3(r, X3_I08T)) r->x5 |= X5_REN;
  if (GM(r, G_CMAST)) r->x5 |= X5_CMAST;
  if (GM(r, G_HELLF)) r->x5 |= X5_HELLF;
  if (INC_OFF || !((r->x3 | r->x4 | r->x5) != 0 || thunder)) return;
  r->x_any = 1;
  r->x_low = (r->str < r->agi) ? r->str : r->agi;
  if (r->intel < r->x_low) r->x_low = r->intel;
  if (X3(r, X3_I0VD)) { r->CLS_MAG += 0.12; r->CLS_PHY += 0.12; }
  if (X3(r, X3_ENDUR)) r->aspd += 0.12;
  if (X3(r, X3_I077)) {
    double c = r->crit + 12.0;
    r->crit = (r->crit <= 100.0 && c > 100.0) ? 100.0 : c;
#ifdef CLS_CRIT_RAW
    r->crit_raw += 12.0;
#endif
  }
  if (X3(r, X3_I0IF)) r->luck += 0.10;
  if (X3(r, X3_I0IG)) r->potency += 5.0;
  if (X3(r, X3_I0UE)) r->mastery += 12.0;
  if (X3(r, X3_I0ON)) r->aspd += 0.25;  /* its Use on the hero itself is permanent (B01V) */
  if (X5(r, X5_I0AJ)) r->CLS_MAG += 0.005 * (r->mana_regen / 0.80);
  if (X5(r, X5_I027)) r->CLS_DCS_ROW += 5.0 + 3.0 * LEVEL;
  if (X5(r, X5_I0SQ)) r->heal_power += 0.05 + 0.01 * floor(r->mastery / 3.0);
  if (X3(r, X3_I0IN) && GM(r, G_FORTUNE) && (thunder || X3(r, X3_I08T)) && X5(r, X5_REN)) { r->haste += 0.12; r->luck += 0.08; }
  if (thunder) r->x3 |= X3_I08T;
  /* DamageIncrease entries: x_sum = those of the summons too */
  if (X3(r, X3_tmsc)) r->x_sum += 0.0025 * r->x_low;
  r->x_pool = r->x_sum + (X3(r, X3_sor3) ? 0.05 : 0.0);
  if (X3(r, X3_I02N)) r->x_sum += 0.25;  /* the summons attack the marked unit */
#if SCN_BOSS
  r->x_pool += (X5(r, X5_I0GL) ? 0.25 : 0.0) + (X5(r, X5_wild) ? 0.13 : 0.0);
#endif
  if (X3(r, X3_I02N | X3_rej6) || X5(r, X5_CMAST) || r->x_pool != 0.0) r->pool_flat += 1.0e-300;  /* the classes' pool_on */
  r->x_arm0 = X3(r, X3_I0IA | X3_I0NF) ? 2.0 : 0.0;
  r->x_arm = (X3(r, X3_I0DE) ? 5.0 : 0.0) + (X3(r, X3_I007) ? 3.0 : 0.0);
  r->x_arm_on = (r->x_arm0 + r->x_arm) > 0.0;
  r->x_hits = X4(r, X4_I0NH | X4_pgin | X4_I0VA | X4_I0OO) ? 1 : 0;
  r->x_dyn = (X3(r, X3_DYN | X3_I0IG) || X4(r, X4_I0RX) || X5(r, X5_DYN)) ? 1 : 0;
  inc_base(r);
  r->x_base = 0;  /* taken again at the start of the fight: the class sheets go on after this function */
}

/* the armour debuffs of the items on dummy t: Dread Aura everywhere; Claw of Soggoth (4 s) and Phantom's Blade on the
 * attacked dummy 0, refreshed by every attack (ASSUMPTION: always on). inc_arm: the armour factor f of an armour value a
 * (f = 1 / (1 + 0.04 a), 2 - 0.96^-a below 0) at a - the debuffs. Exact for one armour value; for a mixture
 * (Apocalypse's faerie fires) at its mean factor. */
double inc_arm_of(const Row* r, int t) { return r->x_arm0 + ((t == 0) ? r->x_arm : 0.0); }
double inc_arm(const Row* r, int t, double f) {
  if (!r->x_arm_on || f <= 0.0) return f;
  double x = inc_arm_of(r, t);
  if (x == 0.0) return f;
  double a = (f <= 1.0) ? (1.0 / f - 1.0) / 0.04 : inc_ln(2.0 - f) / 0.040821994520255166;
  a -= x;
  return (a >= 0.0) ? 1.0 / (1.0 + 0.04 * a) : 2.0 - inc_exp(0.040821994520255166 * a);
}

/* "Reduces the cooldown of abilities with base cooldown of 10 seconds or higher" */
double inc_flat(const Row* r, double base) {
  if (INC_OFF || base < 10.0) return 0.0;
  return (X4(r, X4_I07L) ? 1.5 : 0.0) + (X4(r, X4_I06Q) ? 0.5 : 0.0);
}
/* cooldowns computed once at the start: the factor of the timed Haste */
double inc_hratio(const Row* r) { return r->x_dyn ? (1.0 + r->b_haste) / (1.0 + r->haste) : 1.0; }

/* after the class folded hp: auras, % max HP regeneration; returns the HP regeneration stat */
double inc_sheet_finish(Row* r, double hp) {
  inc_sheet_ex(r);
  if (X5(r, X5_I060)) { hp += 10.0 * r->mastery; r->hp += 10.0 * r->mastery; }  /* Tol'vir Belt of Life */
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

/* After any change of dummy j's grid (dm, db). */
void dummy_note(St* s, int j) {
  int k;
  s->nx_t[j] = dummy_next(s, j, &k);
  s->nx_k[j] = k;
  s->nx_ok = 0;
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

/* ---- timed buffs of the items ---- b: 0 sprites (count), 1 Windseeker, 2 Jade Wolf, 3 the Hive Ring */
void xb_add(St* s, int b, double now, double until, double q) {
  if (q <= 0.0) return;
  int c = 0;
  for (int k = 0; k < s->xb_n[b]; k++)
    if (now < s->xb_e[b][k]) { s->xb_e[b][c] = s->xb_e[b][k]; s->xb_q[b][c] = s->xb_q[b][k]; c++; }
  if (c >= INC_XB) { s->xb_e[b][c - 1] = until; s->xb_q[b][c - 1] = 1.0 - (1.0 - s->xb_q[b][c - 1]) * (1.0 - q); }
  else { s->xb_e[b][c] = until; s->xb_q[b][c] = q; c++; }
  s->xb_n[b] = c;
}
double xb_on(const St* s, int b, double now) {  /* P(the buff is up): any proc within its window */
  double off = 1.0;
  for (int k = 0; k < s->xb_n[b]; k++) if (now < s->xb_e[b][k]) off *= 1.0 - s->xb_q[b][k];
  return 1.0 - off;
}
double xb_count(const St* s, int b, double now) {
  double n = 0.0;
  for (int k = 0; k < s->xb_n[b]; k++) if (now < s->xb_e[b][k]) n += s->xb_q[b][k];
  return n;
}
/* Stormpike: P(stage 1, 2, 3); a proc (probability q) lifts every stage and starts 8 s again */
void sk_mass(const St* s, double now, double* m) {
  m[0] = 0.0; m[1] = 0.0; m[2] = 0.0;
  for (int k = 0; k < s->sk_n; k++) if (now < s->sk_e[k]) for (int i = 0; i < 3; i++) m[i] += s->sk_m[k][i];
}
void sk_attack(St* s, double now, double q) {
  double m[3];
  sk_mass(s, now, m);
  double none = 1.0 - m[0] - m[1] - m[2];
  if (none < 0.0) none = 0.0;
  int c = 0;
  for (int k = 0; k < s->sk_n; k++)
    if (now < s->sk_e[k]) {
      s->sk_e[c] = s->sk_e[k];
      for (int i = 0; i < 3; i++) s->sk_m[c][i] = s->sk_m[k][i] * (1.0 - q);
      c++;
    }
  if (c >= INC_XB) { c = INC_XB - 1; for (int i = 0; i < 3; i++) s->sk_m[c - 1][i] += s->sk_m[c][i]; }
  s->sk_e[c] = now + 8.0;
  s->sk_m[c][0] = q * none; s->sk_m[c][1] = q * m[0]; s->sk_m[c][2] = q * (m[1] + m[2]);
  s->sk_n = c + 1;
}
double inc_frac(const Row* r, const St* s) { return (s->mana < r->mana_max) ? s->mana / r->mana_max : 1.0; }
/* a Use button pressed whenever it is ready, from 0 s on: is its buff (dur) up? */
int inc_win(double now, double cd, double dur) { return now - cd * floor(now / cd) < dur; }
double cls_dcs(const Row* r, const St* s, double when);
/* the attack damage (DCS_Other_Damage_Sources) of the timed buffs: + 0.2 x (base + attribute) B057, x 1.5 B06T,
 * x 1.2 B01G, + 15 BIpv, on the DCS without the class's own timed multipliers (they stand between them on the map and apply
 * on top here) */
double inc_dcs_want(const Row* r, const St* s, double now) {
  double base = cls_dcs(r, s, 1.0e9) - s->dcs_add, x = base;
  if (X5(r, X5_I0F9) && inc_win(now, 35.0, 10.0)) x += 0.20 * (base - CLS_ITEM_DMG(r));
  if (X5(r, X5_I0EQ) && inc_win(now, 20.0, 8.0)) x *= 1.5;
  if (X5(r, X5_I054) && now < s->bl_until) x *= 1.2;
  if (X5(r, X5_I082) && inc_win(now, 60.0, 15.0)) x += 15.0;
  return x - base;
}
void inc_dcs_set(Row* r, St* s, double want) {
  double d = want - s->dcs_add;
  if (d == 0.0) return;
  s->dcs_add = want;
  r->CLS_DCS_ROW = r->b_dcs + want;
  CLS_DCS_ST(r, s, d);
}
/* the row's Haste, attack speed, Mastery, typed damage and Luck with the timed buffs of `now` (the Row is the work
 * item's own copy; inc_init puts the sheet back before every fight) */
void inc_dyn(const Row* rc, St* s, double now) {
  if (INC_OFF || !rc->x_dyn) return;
  Row* r = (Row*)rc;
  double h = r->b_haste, a = r->b_aspd, m = r->b_mast, mg = r->b_mag, ph = r->b_phys, lk = r->b_luck;
  double part = (X3(r, X3_I0T1 | X3_I0D5) || X5(r, X5_I009 | X5_I05E | X5_I0D8)) ? inc_frac(r, s) : 0.0;
  if (X3(r, X3_I0T1)) { a += 0.15 * part; mg += 0.06 * part; }
  if (X3(r, X3_I0D5) && part >= 0.75) h += 0.10;
  if (X3(r, X3_I0SP)) lk += 0.01 * ((s->ax_n < 17.0) ? s->ax_n : 17.0);
  if (X3(r, X3_I0H8)) { double n = xb_count(s, 0, now); h += 0.02 * ((n < 8.0) ? n : 8.0); }
  if (X3(r, X3_I0P0)) {
    double w[3];
    sk_mass(s, now, w);
    h += 0.05 * w[0] + 0.10 * w[1] + 0.15 * w[2];
    a += 0.15 * w[2];
  }
  if (X3(r, X3_I0IQ) && now < s->iq_until) a += 0.30;
  if (X3(r, X3_I0IJ)) a += 0.18 * xb_on(s, 1, now);
  if (X4(r, X4_I0RX) && now < 10.0) m += 20.0;  /* ASSUMPTION: the druid enters its form as the fight begins */
  if (X3(r, X3_I0H9)) m += 8.0 * xb_on(s, 2, now);
  if (X3(r, X3_I06R) && s->rg_until != 0.0) {
    double v = (now < fabs(s->rg_until)) ? ((s->rg_until < 0.0) ? 0.15 : 0.25) : 0.0;  /* < 0: the Q's weaker charge */
    mg += v; ph += v;
  }
  if (r->x5 != 0 || X3(r, X3_I0IG)) {
    if (X5(r, X5_I009)) ph += 0.15 * part;
    if (X5(r, X5_I05E)) mg += 0.15 * part;
    if (X5(r, X5_I044)) ph += 0.25 * (1.0 - target_hp(now));
    if (X5(r, X5_I02T)) a += 0.25 * xb_on(s, 4, now);
    if (X5(r, X5_I07X) && now < s->et_until) a += 0.20;
    if (X5(r, X5_I05N)) {
      while (s->bh_next <= now) {  /* Bloodhowl: the health is known from here on, the button waits for the event */
        s->bh_until = s->bh_next + 8.0; s->bh_next += 20.0;
        s->bh_v = 0.01 * (0.5 * s->hp_health) / 40.0;
        if (s->hp_on) s->hp_health *= 0.5;
      }
      if (now < s->bh_until) { h += 0.10; ph += s->bh_v; }
    }
    r->potency = r->b_pot + (X5(r, X5_I0D8) ? 7.0 * part : 0.0) + ((X3(r, X3_I0IG) && now < s->ig_until) ? 2.0 : 0.0);
    if (X5(r, X5_I082)) r->lifesteal = r->b_ls + (inc_win(now, 60.0, 15.0) ? 0.20 : 0.0);
    if (X5(r, X5_DCS)) inc_dcs_set(r, s, inc_dcs_want(r, s, now));
  }
  r->haste = h; r->aspd = a; r->mastery = m; r->CLS_MAG = mg; r->CLS_PHY = ph; r->luck = lk;
  s->lm = 1.0 + lk;
}
void inc_dyn_init(const Row* rc, St* s) {
  if (!INC_OFF && rc->x_dyn && !rc->x_base) { inc_base((Row*)rc); ((Row*)rc)->x_base = 1; }
  else if (!INC_OFF && rc->x_dyn) {
    Row* r = (Row*)rc;
    r->haste = r->b_haste; r->aspd = r->b_aspd; r->mastery = r->b_mast; r->CLS_MAG = r->b_mag; r->CLS_PHY = r->b_phys;
    r->luck = r->b_luck; r->potency = r->b_pot; r->lifesteal = r->b_ls; r->CLS_DCS_ROW = r->b_dcs;
  }
  for (int b = 0; b < 6; b++) s->xb_n[b] = 0;
  s->lk_n[0] = 0; s->lk_n[1] = 0; s->lk_n[2] = 0;
  s->cz_until = -1.0; s->dcs_add = 0.0; s->arc_n = 0.0; s->bh_next = 0.0; s->bh_until = -1.0; s->bh_v = 0.0; s->ig_until = -1.0; s->sh_until = -1.0;
  s->bl_until = -1.0; s->et_until = -1.0; s->cm_until = -1.0; s->ht_n = 0.0; s->ht_until = -1.0; s->ni_c = 0.0; s->om_acc = 0.0;
  s->om_n = 0; s->hl_seen = 0.0; s->ea_per = 4.0; s->mn_a = 0.0; s->mn_b = 0.0;
  s->ea_next = X5(rc, X5_I0AL) ? 4.0 : 1.0e9;
  for (int k = 0; k < 6; k++) s->us_next[k] = 1.0e9;
  s->hf_next = X5(rc, X5_HELLF) ? 0.0 : 1.0e9;
  if (X5(rc, X5_I07K)) s->us_next[0] = 1.25;
  if (X5(rc, X5_I02P)) s->us_next[1] = 1.2;
  if (X5(rc, X5_rots)) s->us_next[2] = 1.4;
  if (X5(rc, X5_I09J) || X4(rc, X4_I0DR)) s->us_next[3] = 1.35;
  if (X5(rc, X5_I0D3)) s->us_next[4] = 1.6;
  if (X5(rc, X5_I01R | X5_I0F8 | X5_I0DQ | X5_I094 | X5_I0TN)) s->us_next[5] = 0.0;
  for (int t = 0; t < MAXT; t++) { s->sl_p[t] = 0.0; s->sl_w[t] = 0.0; }
  s->sk_n = 0; s->iq_ready = 0.0; s->iq_until = -1.0; s->rg_until = 0.0; s->ram_until = -1.0; s->uf_ready = 0.0;
  s->gj_ready = 0.0; s->nh_ready = 0.0; s->nh_p = 0.0; s->pg_until = -1.0; s->x_now = 0.0; s->x_mana_t = 0.0; s->x_seen = 0.0;
  s->x_chance = rc->crit; s->x_mult = 2.0 + rc->rating; s->sg_base = 0.0; s->rod_seen = 0.0; s->rod_store = 0.0;
  s->cl_acc = 0.0; s->cl_seen = 0.0; s->cq_n = 0; s->ins_until = -1.0; s->avi_until = -1.0; s->avi_next = 0.0;
  s->avi_emp[0] = 0.0; s->avi_emp[1] = 0.0; s->avi_emp[2] = 0.0; s->wd_n = 0; s->code_at = 0; s->bound_x = -1; s->x_on = 0; s->sch_on = 0;
  for (int k = 0; k < 7; k++) s->xp_next[k] = 1.0e9;
  s->per_at = rc->x_any ? 0.0 : 1.0e9; s->us_at = (rc->x5 != 0 || X4(rc, X4_I0DR)) ? 0.0 : 1.0e9;
  if (rc->x_any) {
    const double first[7] = {0.5, 0.5, 3.0, 2.25, 1.0, 1.25, 0.0};
    const ulong bit[6] = {X4_I029, X4_I02M, X4_sor2, X4_I01Z, X4_sor8 | X4_I0IO | X4_I0DR, X4_I039};
    for (int k = 0; k < 6; k++) if (X4(rc, bit[k]) || (k == 4 && X3(rc, X3_I065))) s->xp_next[k] = first[k];
  }
  for (int t = 0; t < MAXT; t++) { s->vip_e[t] = -1.0; s->first_n[t] = 0.0; s->rod_c[t][0] = 0.0; s->rod_c[t][1] = 0.0; s->sch_t[t] = -1.0; }
}
double cls_primary(const Row* r);
void inc_stun_for(St* s, int j, double now, double p, double dur);
/* Glyph of Class Mastery: DamageIncrease + 0.20 for 4 s after the Q (Agility heroes; everyone with Spark of the Titans) */
double inc_cmast(const Row* r, const St* s) {
  if (!X5(r, X5_CMAST) || s->x_now >= s->cm_until) return 0.0;
  return (X5(r, X5_I0VB) || cls_primary(r) == r->agi) ? 0.20 : 0.0;
}
/* an effect behind a 0.2 s timer: p = its chance in this event, returns the chance that it fires: the timer must have run
 * out, i.e. no proc in the last 0.2 s (each earlier one with its own probability; they exclude one another) */
double inc_lock(St* s, int b, double now, double p) {
  double busy = 0.0;
  int c = 0;
  for (int k = 0; k < s->lk_n[b]; k++)
    if (now < s->lk_t[b][k] + 0.2 - 1e-9) { s->lk_t[b][c] = s->lk_t[b][k]; s->lk_w[b][c] = s->lk_w[b][k]; busy += s->lk_w[b][c]; c++; }
  double w = p * ((busy < 1.0) ? 1.0 - busy : 0.0);
  if (c == INC_LK) { s->lk_w[b][c - 1] += w; s->lk_t[b][c - 1] = now; }  /* full: the last two share the later time */
  else { s->lk_t[b][c] = now; s->lk_w[b][c] = w; c++; }
  s->lk_n[b] = c;
  return w;
}
/* a stun of the class on dummy t: Colossal Sledgehammer deals 100 per stun with the next flush (inc_x_flush); the class
 * itself decides whether it holds the dummy's attacks. dur > 0: the stun of an item, the dummy waits */
void inc_stunned(const Row* r, St* s, int t, double now, double w, double dur) {
  if (INC_OFF || w <= 0.0 || now >= FIGHT) return;
  if (dur > 0.0) inc_stun_for(s, t, now, w, X4(r, X4_I0E4) ? 1.25 * dur : dur);
  if (X4(r, X4_I0E4)) { s->sl_p[t] += w; s->sl_w[t] = now; if (now > s->x_now) s->x_now = now; }
}
/* Healing Power that changes in the fight: Lightbringer's sprites, Greatstaff of Elune */
double inc_x_heal(const Row* r, const St* s) {
  double v = 0.0;
  if (X3(r, X3_I0IW)) v += 0.04 * xb_count(s, 5, s->tnow);
  if (X5(r, X5_I085) && inc_frac(r, s) > 0.70) v += 0.20;
  if ((X5(r, X5_I0SO) || X4(r, X4_I08V)) && hero_ratio((St*)s, 0.0) <= 0.40) v += (X5(r, X5_I0SO) ? 0.15 : 0.0) + (X4(r, X4_I08V) ? 0.25 : 0.0);
  return v;
}
/* the DamageIncrease entries of the items for the hero's damage on dummy i (Void Hunter's x 0.95 on the unmarked
 * dummies: ArmorDamage_Reduce_Enemies, a factor; the classes that add to a sum of their own get - 0.05) */
double inc_xp(const Row* r, const St* s, int i) {
  if (!r->x_any) return 0.0;
  double d = r->x_pool;
  if (X3(r, X3_rej6) && inc_frac(r, s) >= 0.75) d += 0.15;
  if (X3(r, X3_I02N)) d += (i == 0) ? 0.25 : -0.05;
  if (X5(r, X5_CMAST)) d += inc_cmast(r, s);
  return d;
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
  if (r->x_any && power) m += inc_x_heal(r, s);
  if (m < -1.0) return;
  amount *= 1.0 + m;
  double total = amount * count;
  if (X5(r, X5_sor4 | X5_I085) && flat && own) {  /* the healed hero's mana */
    double v = s->mana + ((X5(r, X5_sor4) ? 0.01 : 0.0) + (X5(r, X5_I085) ? 0.02 : 0.0)) * total;
    s->mana = (v < r->mana_max) ? v : r->mana_max;
  }
  if (X5(r, X5_I07X) && flat && own && s->hp_health < s->hp_max && amount > s->hp_max - s->hp_health) s->et_until = s->tnow + 8.0;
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

void inc_apoc_(const Row* r, St* s, int t, double now, int k, double p) {
  if (X4(r, X4_I0SV) && k <= 1 && now < FIGHT) s->rod_c[t][k] += p;  /* Dinokeeper's Rod: the hero's typed damage instances */
  /* Coldspine Rod: every Magical Type damage instance of the hero (the kernels call inc_apoc for them) */
  if (INC2(r, I2_COLD) && k == 1 && s->bv_on && p > 0.0 && now < FIGHT) { s->cold_p[t] += p; s->bv_w[t] = now; }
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
/* most rows wear nothing that reads this damage */
#define INC_APOC_ON(r) (((r)->imask & I_APOC) || INC2(r, I2_COLD) || X4(r, X4_I0SV))
#define inc_apoc(r, s, t, now, k, p) do { if (INC_APOC_ON(r)) inc_apoc_(r, s, t, now, k, p); } while (0)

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
  if (X3(r, X3_I02O)) d += 0.15;  /* War Drums */
  if (X5(r, X5_I05N) && now < s->bh_until) d += s->bh_v;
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
  if (r->x_any) s->cl_acc += dealt;  /* the cleaves of Sunfire Sword and Windcutter */
  s->ca_any = 1;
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

/* summons: The Hive Ring (base damage x 1.3), War Drums (Attack_Increase of the attackers with Endurance Aura), the crit of
 * Soothing Harp's aura */
double inc_hive(const Row* r, const St* s, double now) {
  return X4(r, X4_flag) ? 1.0 + 0.30 * xb_on(s, 3, now) : 1.0;
}
double inc_x_smul(const Row* r, int attack) { return (attack && X3(r, X3_I02O)) ? 1.15 : 1.0; }
double inc_x_scrit(const Row* r) { return X3(r, X3_I077) ? 12.0 : 0.0; }
double inc_x_sspeed(const Row* r) { return X3(r, X3_ENDUR) ? 0.12 : 0.0; }
#ifdef CLS_SUMMONS
/* DamageIncrease entries of a summon's damage (non-hero unit of the player, PreDamage_Increase): Mark of the Wild
 * + 0.18, on attacks Rexxar's Fury + 0.50, and the entries read from the owner's items: Giantsbane, Crimson Fury and
 * Immortal Gladiator's Mask at <= 40% hero health. The class adds its own entries. */
double inc_summon_pool(const Row* r, St* s, double armor, int attack) {
  if (INC_OFF) return 0.0;
  double d = 0.0;
  if (INC2(r, I2_MOTW)) d += 0.18;
  if (attack && INC2(r, I2_REXX)) d += 0.50;
  d += r->x_sum;  /* Progenitor Orb, Void Hunter */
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
  raw *= inc_hive(r, s, s->x_now);
  double a = (raw + potency * inc_thorn(r, attack)) * (1.0 + r->pet_sum + inc_pet_bonus(r, s));
  a *= 1.0 + inc_summon_pool(r, s, armor, attack) + extra;
  if (glass) a *= 1.15;
  a *= inc_x_smul(r, attack);
  if (attack) {
    double c = (r->beast + inc_x_scrit(r) + (INC2(r, I2_MOTW) ? 7.0 : 0.0) + crit) / 100.0;
    if (c > 1.0) c = 1.0;
    a *= 1.0 + c * (1.0 + (INC2(r, I2_THORN) ? 0.20 : 0.0));
  }
  return a;
}
/* Attack_Speed_Tooltip of a summon (Summons_AS A0QG): Packleader's Talisman + 25%, Huntmaster's Sigil + 15% */
double inc_summon_speed(const Row* r) {
  if (INC_OFF) return 0.0;
  return (INC2(r, I2_PACK) ? 0.25 : 0.0) + (INC2(r, I2_HUNTM) ? 0.15 : 0.0) + inc_x_sspeed(r);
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
#define INC_PROC_DMG(name) ((name) != N_XR && (name) != N_BV && (name) != N_SIGIL && (name) != N_SABER && (name) != N_SWARMD \
                            && (name) != N_SCOURGE && (name) != N_DBLADE)
#define INC_HERO_PLAIN(name) ((name) != N_XR && (name) != N_XT && (name) != N_XU && (name) != N_SABER && (name) != N_DBLADE)
#if INC_OFF
#define INC_BV_ON(r, g) 0
#else
#define INC_BV2 (I2_SWARM | I2_COLD | I2_HOURG | I2_SCOURGE | I2_HANGED)
#ifdef CLS_SUMMONS
#define INC_BV_ON_(r, g) ((g) || (r)->x_any || ((r)->imask & (I_SIGIL | I_RAVEN | I_DINO | I_SWIM)) || INC2(r, INC_BV2))
#define INC_BV_USE(r, g) ((g) || X3(r, X3_I0GJ) || ((r)->imask & (I_SIGIL | I_DINO | I_SWIM)) || INC2(r, INC_BV2))
#else
#define INC_BV_ON_(r, g) ((g) || (r)->x_any || ((r)->imask & (I_SIGIL | I_RAVEN)) || INC2(r, INC_BV2))
#define INC_BV_USE(r, g) ((g) || X3(r, X3_I0GJ) || ((r)->imask & I_SIGIL) || INC2(r, INC_BV2))
#endif
/* 1: on, 2: an item reads the counts per dummy, 4: Black Raven reads the last damage */
#define INC_BV_ON(r, g) (INC_BV_ON_(r, g) ? 1 | (INC_BV_USE(r, g) ? 2 : 0) | (((r)->imask & I_RAVEN) ? 4 : 0) : 0)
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
  if (when > s->x_now && when < FIGHT) s->x_now = when;
  if (s->sch_on && n > 0.0) s->sch_t[t] = when;  /* Frostwolf Insignia */
  if (!s->bv_on || n <= 0.0 || when >= FIGHT) return;
  if (s->bv_on & 2) { s->bv_p[t] += n; s->bv_w[t] = when; s->bv_any = 1; }
  if (when > s->last_w) s->last_w = when;
}
void inc_bv(St* s, int t, double when, double n) {
  if (when > s->x_now && when < FIGHT) s->x_now = when;
  if (!s->bv_on || n <= 0.0 || when >= FIGHT) return;
  if (s->bv_on & 2) { s->bv_p[t] += n; s->bv_w[t] = when; s->bv_any = 1; }
  if (when > s->last_w) s->last_w = when;
  if ((s->bv_on & 4) && when >= s->rv_w) { s->rv_w = when; s->rv_t = t; }
}

/* Legacy of the Hanged (stun 1.5 s) with probability p on dummy j at now: that share of its attacks before
 * now + 1.5 s waits until then (the half-second grid of the incoming hits) */
void inc_stun_for(St* s, int j, double now, double p, double dur) {
  if (!s->hits_on || p <= 0.0) return;
  if (p > 1.0) p = 1.0;
  double until = now + dur;
  int kn = (int)ceil((until - s->db[j]) / 0.5 - 1e-9);
  if (kn >= INC_NG) kn = INC_NG - 1;
  if (kn <= 0) return;
  for (int i = 0; i < kn; i++) {
    double moved = s->dm[j][i] * p;
    if (moved <= 0.0) continue;
    s->dm[j][i] -= moved;
    s->dm[j][kn] += moved;
  }
  dummy_note(s, j);
}

void inc_stun(St* s, int j, double now, double p) { inc_stun_for(s, j, now, p, 1.5); }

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
  if (r->x_any) {
    d += r->x_pool;
    if (X3(r, X3_rej6) && inc_frac(r, s) >= 0.75) d += 0.15;
    if (X3(r, X3_I02N) && i == 0) d += 0.25;
    if (X5(r, X5_CMAST)) d += inc_cmast(r, s);
    if (r->x_arm_on) armor -= inc_arm_of(r, i);
  }
  if (r->imask & I_GIANT) d += (0.03 / 4.0) * armor;
  if (r->voodoo != 0.0) {
    double buffs = cls_buffs(r, s, i, now);
    if (r->imask & I_LBOW) buffs += inc_curse_mass(s, i, now);
    if (r->imask & I_APOC) buffs += inc_apoc_mass(s, i, 0, now) + inc_apoc_mass(s, i, 1, now) + inc_apoc_mass(s, i, 2, now);
    if (r->x_any) buffs += (X3(r, X3_I0IA | X3_I0NF) ? 1.0 : 0.0) + ((i == 0 && X3(r, X3_I0DE)) ? 1.0 : 0.0)
                           + ((i == 0 && X3(r, X3_I007)) ? 1.0 : 0.0);
    d += 0.04 + 0.02 * buffs;
  }
  return (r->x_any && i != 0 && X3(r, X3_I02N)) ? 0.95 * d : d;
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
  s->hp_on = (r->hp > 1.0) && ((r->imask & I_HP_DEP) || cls_hp || X5(r, X5_I07X | X5_sor4 | X5_I085));
  s->hits_on = s->hp_on || (r->imask & I_HIT_DEP) || cls_hits || r->x_hits;
  s->xr = r;
  inc_dyn_init(r, s);
#ifdef CLS_SUMMONS
  s->sch_on = X4(r, X4_I09F) ? 1 : 0;
#endif
  s->hp_next_heal = 3.0;
  s->bm_n = 0; s->ice_ready = 0.0;
  for (int j = 0; j < MAXT; j++) { s->cu_n[j] = 0; s->ap_n[j][0] = 0; s->ap_n[j][1] = 0; s->ap_n[j][2] = 0; }
  s->ap_on = (r->imask & I_APOC) ? 1 : 0;
  s->bv_any = 0; s->ca_any = 0; s->bv_on = 0; s->bv_g = 0;  /* the class sets them: bv_g = its Blood Violence glyph bit, bv_on = INC_BV_ON */
  for (int j = 0; j < MAXT; j++) { s->bv_p[j] = 0.0; s->bv_w[j] = 0.0; }
  s->rv_ready = 0.0; s->rv_w = -1.0; s->rv_t = 0;
  for (int j = 0; j < MAXT; j++) { s->dn_p[j] = 0.0; s->sw_p[j] = 0.0; }
  s->dn_ready = 0.0;
  for (int j = 0; j < MAXT; j++) s->cold_p[j] = 0.0;
  s->noarm = 0; s->hg_n = 0.0; s->swarm_next = 1.25; s->last_w = 0.0;
  for (int j = 0; j < MAXT; j++) { s->ca_p[j] = 0.0; s->ca_e[j] = 0.0; s->ca_q[j] = 0.0; s->ca_x[j] = 0.0; s->ca_d[j] = 0.0; }
  s->ca_on = !INC_OFF; s->ax_n = 0.0;
  /* the items whose effects inc_bv_flush works out at every step, not only after damage, a cast or at a set time */
  s->tick = (r->x_dyn || X3(r, X3_I065 | X3_I0DJ | X3_I0NF) || X4(r, X4_I0E4 | X4_I0SV | X4_I00N | X4_I0D9 | X4_I0GT | X4_I01F | X4_I00O | X4_I09F)
             || X5(r, X5_I0J5 | X5_I05B | X5_I068 | X5_I0CW) || INC2(r, I2_SWARM | I2_COLD) || (r->imask & (I_RAVEN | I_DINO | I_SWIM))) ? 1 : 0;
  for (int k = 0; k <= 20; k++) s->seal[k] = 0.0;
  s->seal[0] = 1.0;
  for (int j = 0; j < MAXT; j++) {
    s->db[j] = 0.2 * (double)(j % 5 + 1);
    for (int k = 0; k < INC_NG; k++) s->dm[j][k] = 0.0;
    if (j < targets) s->dm[j][0] = 1.0;
    dummy_note(s, j);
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
double inc_hourglass_(const Row* r, St* s, double now, double ready, double cd) {
  double n = s->hg_n, arc = s->arc_n;
  s->hg_n = 0.0; s->arc_n = 0.0;
  if (now < s->x_now) now = s->x_now;
  /* Arc Striking (glyph I0EN, Maelstrom's Fury): every attack of the hero - 0.25 s - 8% of the remaining cooldown, x 1.4 with
   * both, x 1.4 while the Runic Gauntlets charge of the Q is up; a share of an attack takes its share */
  if (arc > 0.0 && ready > now) {
    double k = ((X5(r, X5_ARC) && X5(r, X5_I02T)) ? 1.4 : 1.0) * ((s->rg_until < 0.0 && now < -s->rg_until) ? 1.4 : 1.0);
    double left = ready - now;
    while (arc > 0.0 && left > 0.0) {
      left -= ((arc < 1.0) ? arc : 1.0) * k * (0.25 + 0.08 * left);
      arc -= 1.0;
    }
    ready = (left > 0.0) ? now + left : now;
  }
  if (X4(r, X4_uflg) && ready > now + 0.5 * cd && now >= s->uf_ready) {  /* Vial of Arcpower */
    s->uf_ready = now + 25.0;
    return now;
  }
  if (!INC2(r, I2_HOURG) || n <= 0.0 || ready <= now) return ready;
  double v = ready - 0.20 * cd * n;
  return (v > now) ? v : now;
}
/* most rows have none of its items: the cooldown argument is not even computed for them */
#define INC_HG_ON(r) (X4(r, X4_uflg) || INC2(r, I2_HOURG) || X5(r, X5_ARC | X5_I02T))
#define inc_hourglass(r, s, now, ready, cd) (INC_HG_ON(r) ? inc_hourglass_(r, s, now, ready, cd) : (ready))
void inc_start(const Row* r, St* s);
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

/* ---- item effects (2026-12-23, docs/defense-model.md) ---- */
double cls_dcs(const Row* r, const St* s, double when);
double cls_enh(const Row* r, St* s, int t, double when);  /* the factor of ENHANCED damage: INC_ENH(armour) */
void attack_heal_n(const Row* r, St* s, double now, double dealt, double n);
void taken_event(const Row* r, St* s, double now, double m, double axe);
#ifndef CLS_ADD_SRC
#define CLS_ADD_SRC(s, id, v) add_src(s, id, v)
#endif
#ifndef CLS_SRC
#define CLS_SRC(s, id) (((s)->seen & (1UL << (id))) ? (s)->src[id] : 0.0)
#define CLS_SEEN(s) ((s)->seen)  /* the bits of the ledger's lines in use */
#endif
#ifndef CLS_AXE
#define CLS_AXE(s) 0.0
#endif
/* a stun of the hero on dummy t (w expected ones): Colossal Sledgehammer deals 100 (untyped) */
void inc_sledge(const Row* r, St* s, int t, double now, double w) {
  if (X4(r, X4_I0E4) && w > 0.0) item_dmg(r, s, N_XA, 100.0 * w, t, now, 0, w);
}
/* damage of a helper (not the hero): Pet Damage on (raw + Potency), the target's armour, the hero's pool */
void inc_helper(const Row* r, St* s, double raw, int t, double now, double w) {
  double pet = r->pet_sum + inc_pet_bonus(r, s);
  item_dmg(r, s, N_XU, (raw + pet * (raw + r->potency)) * w, t, now, 0, w);
}
/* a spellcast of the hero: `spell` = the class's button (INC_SPELL_F / INC_SPELL_CD). The buffs start at once, the damage
 * waits for the next flush. */
void inc_cast(const Row* r, St* s, double now, int spell) {
  if (INC_OFF || !r->x_any || now >= FIGHT) return;
  int f = INC_SPELL_F[spell];
  if (now > s->x_now) s->x_now = now;
  if (s->bound_x < 0 && (f & 32)) s->bound_x = spell;
  if (s->cq_n < INC_CQ) { s->cq_t[s->cq_n] = now; s->cq_i[s->cq_n] = spell; s->cq_z[s->cq_n] = now < s->sh_until; s->cq_n++; }
  if (r->x5 != 0) {
    double back = 0.0, cost = INC_SPELL_COST[spell];
    if ((f & 1) && X5(r, X5_ARC | X5_I02T)) back += (X5(r, X5_I02T) ? 0.56 : 0.40) * CLS_KEEP(r) * cost;
    if ((f & 16) && X5(r, X5_I0SM)) back += 0.30 * cost;
    if ((f & 1) && X5(r, X5_CMAST) && (now >= s->cm_until || X5(r, X5_I0VB))) {
      s->cm_until = now + 4.0;
      /* Intelligence heroes: 8% of the max mana and 0.5% of it per second for the 4 s (given at once) */
      if (X5(r, X5_I0VB) || cls_primary(r) == r->intel) back += 0.10 * r->mana_max;
    }
    if (back > 0.0) { double v = s->mana + back; s->mana = (v < r->mana_max) ? v : r->mana_max; }
    if ((f & 1) && X5(r, X5_I0NI)) s->ni_c = 1.0;
    if (X5(r, X5_I02T)) xb_add(s, 4, now, now + 8.0, chance01(0.25 * s->lm));
    if (f & 64) {
      if (X5(r, X5_I0QU)) s->sh_until = now + 12.0;
      if (X5(r, X5_I054)) s->bl_until = now + 12.0;
    }
    if ((f & 2) && X5(r, X5_I0JL)) s->cz_until = now + 2.5;
#ifndef CLS_OWN_GLOBE  /* the Necromancer's Blood Globes do more: its kernel */
    if ((f & 1) && X5(r, X5_I01E) && s->hp_on) heal_mod(r, s, 0.15 * s->hp_max, 1.0, 1, 1, 1);
#endif
    if ((f & 64) && X5(r, X5_I0SS) && s->hp_on) heal_mod(r, s, 50.0 + 0.15 * (s->hp_max - s->hp_health), 1.0, 1, 1, 1);
    if (X5(r, X5_I00C) && (f & 16) && s->hp_on) heal_plain(s, 0.07 * (s->hp_max - s->hp_health));
    if (X5(r, X5_I0AL)) {
      /* Earthshaper (Spell_Types_Effects): - 1 s, - 2 s of a Physical cast; one that ends the wait fires at once and
       * leaves 4 s - the excess over the 0.01 s timer it has just started */
      double cut = (f & 8) ? 2.0 : 1.0;
      s->us_at = 0.0;
      if (s->ea_next - now <= cut) { s->ea_next = now + 0.01; s->ea_per = 4.0 - (cut - 0.01); }
      else s->ea_next -= cut;
    }
  }
  if (X3(r, X3_I0IG) && (f & 64)) s->ig_until = now + 8.0;
  if (X3(r, X3_I0D2)) s->ram_until = now + 4.0;
  if (X3(r, X3_I0H8)) xb_add(s, 0, now, now + 10.0, 1.0);
  if (X3(r, X3_I0IJ)) xb_add(s, 1, now, now + 6.0, chance01(0.20 * s->lm));
  if (X3(r, X3_I0H9) && (f & 1)) xb_add(s, 2, now, now + 4.0, chance01(0.15 * s->lm));
  if (X4(r, X4_flag)) xb_add(s, 3, now, now + 10.0, chance01(0.20 * s->lm));
  if (X3(r, X3_I06R) && spell == s->bound_x) s->rg_until = (f & 1) ? -(now + 4.0) : now + 4.0;
  if (X4(r, X4_pgin) && (f & 16)) s->pg_until = now + 4.0;
  if (X4(r, X4_I0OO) && (f & 2)) s->ins_until = now + 8.0;
  inc_dyn(r, s, now);
}
void inc_all(const Row* r, St* s, int name, double raw, double now, int kind, double w) {
  for (int u = 0; u < r->targets; u++) {
    item_dmg(r, s, name, raw * w, u, now, kind, w);
    if (kind) inc_apoc(r, s, u, now, (kind == 1) ? 1 : 0, w);
  }
}
void inc_one(const Row* r, St* s, int name, double raw, int t, double now, int kind, double w) {
  if (w <= 0.0) return;
  item_dmg(r, s, name, raw * w, t, now, kind, w);
  if (kind) inc_apoc(r, s, t, now, (kind == 1) ? 1 : 0, w);
}
/* the damage of the queued casts */
void inc_cast_flush(const Row* r, St* s, double primary) {
  int n = s->cq_n;
  s->cq_n = 0;
  const int targets = r->targets;
  const double each = 1.0 / (double)targets;
  for (int q = 0; q < n; q++) {
    int f = INC_SPELL_F[s->cq_i[q]];
    double cd = INC_SPELL_CD[s->cq_i[q]], now = s->cq_t[q];
    if (X3(r, X3_I08T)) {
      int kind = (r->imask & I_BRM) ? 1 : (r->imask & I_BRP) ? 2 : 0;
      inc_all(r, s, N_XC, (35.0 + 2.0 * primary) * ((kind == 1) ? 1.5 : 1.0), now, kind, chance01(0.18 * s->lm));
    }
    if (X5(r, X5_REN) && s->hp_on) heal_mod(r, s, 40.0 + 1.3 * primary, chance01(0.40 * s->lm), 1, 1, 1);  /* Glyph of Renewal */
    if (X5(r, X5_I04J) && (f & 4)) {
      s->om_acc += (((f & 1) && X5(r, X5_ARC)) ? 0.02 : 0.20) * cd;
      if (++s->om_n >= 3) { inc_one(r, s, N_XC, s->om_acc * primary, 0, now, 1, 1.0); s->om_n = 0; s->om_acc = 0.0; }
    }
    if (X5(r, X5_I0QU) && s->cq_z[q]) {  /* Springheaven: a zap of every type of the spell */
      double v = 1.40 * primary * (1.0 + 0.01 * MAST(r, s));
      if (f & 4) inc_one(r, s, N_XC, v, 0, now, 1, 1.0);
      if (f & 8) inc_one(r, s, N_XC, v, 0, now, 2, 1.0);
      if (!(f & 12)) inc_one(r, s, N_XC, v, 0, now, 0, 1.0);
    }
    if (X4(r, X4_I0FE)) {
      double w = 1.0 + chance01(0.25 * s->lm);
      for (int u = 0; u < targets; u++) item_magic(r, s, N_XC, 0.60 * primary * w, u, now, w);
    }
    if (X4(r, X4_I071)) for (int u = 0; u < targets; u++) item_magic(r, s, N_XC, 0.35 * primary, u, now, 1.0);
    if (f & 2) {
      if (X4(r, X4_I0HK)) inc_one(r, s, N_XC, 40.0 + 0.08 * r->mana_max, 0, now, 1, 1.0);
      double v = (40.0 + 0.75 * (r->str + r->agi + r->intel)) * (1.0 + 0.01 * r->x_low);
      if (X4(r, X4_I0ID)) inc_one(r, s, N_XC, v, 0, now, 1, 1.0);
      if (X4(r, X4_I0ST)) inc_one(r, s, N_XC, v, 0, now, 2, 1.0);
    }
    if (X4(r, X4_I0SZ | X4_I0T0)) {
      double a = 0.045 * r->hp, b = 0.06 * r->mana_max, v = 25.0 + ((a > b) ? a : b), p = chance01(0.25 * s->lm);
      double mg = (X4(r, X4_I0T0) ? 1.0 : 0.0) + (X4(r, X4_I0SZ) ? p : 0.0);
      double ph = (X4(r, X4_I0SZ) ? 1.0 : 0.0) + (X4(r, X4_I0T0) ? p : 0.0);
      for (int u = 0; u < targets; u++) {
        inc_one(r, s, N_XC, v, u, now, 1, mg * each);
        inc_one(r, s, N_XC, v, u, now, 2, ph * each);
      }
    }
    if (X4(r, X4_shrs)) for (int u = 0; u < targets; u++) inc_one(r, s, N_XC, 0.10 * r->hp, u, now, 0, each);
    if (X4(r, X4_olig)) inc_one(r, s, N_XC, 50.0 * (1.0 + 0.10 * MAST(r, s)), 0, now, 0, 1.0);
    if (X4(r, X4_I01F)) {
      if (s->cq_i[q] == s->bound_x && now >= s->avi_until) { s->avi_until = now + cd; s->avi_next = now + 0.45; }
      if (now < s->avi_until) s->avi_emp[(f & 4) ? 1 : (f & 8) ? 2 : 0] += chance01(0.50 * s->lm);
    }
    if (X4(r, X4_I00O)) {
      double up = 0.0;
      int c = 0;
      for (int k = 0; k < s->wd_n; k++)
        if (s->wd_next[k] < s->wd_e[k]) {
          s->wd_e[c] = s->wd_e[k]; s->wd_next[c] = s->wd_next[k]; s->wd_m[c] = s->wd_m[k]; up += s->wd_m[k]; c++;
        }
      s->wd_n = c;
      double w = chance01((0.80 - 0.08 * up) * s->lm);
      if (c < INC_WD && w > 0.0) { s->wd_e[c] = now + 12.0; s->wd_next[c] = now + 1.4; s->wd_m[c] = w; s->wd_n++; }
    }
  }
}
/* an attack of an item's summon: a unit of the player (PreDamage_Increase): (base + Potency) x (1 + Pet Damage), the summon
 * entries of the DamageIncrease sum, War Drums, its crit; the target's armour; n of them at once */
void inc_pet_hit(const Row* r, St* s, double raw, double n, int t, double now) {
  double pet = r->pet_sum + inc_pet_bonus(r, s), pot = r->potency;
  double extra = (INC2(r, I2_MOTW) ? 0.18 : 0.0) + (INC2(r, I2_REXX) ? 0.50 : 0.0);
  double c = (r->beast + inc_x_scrit(r) + (INC2(r, I2_MOTW) ? 7.0 : 0.0)) / 100.0;
  double k = (1.0 + extra) * inc_x_smul(r, 1) * (1.0 + ((c < 1.0) ? c : 1.0) * (INC2(r, I2_THORN) ? 1.20 : 1.0));
  raw *= inc_hive(r, s, now);
  item_dmg(r, s, N_XU, ((raw + pot * inc_thorn(r, 1)) * (1.0 + pet) * k - pot) * n, t, now, 0, n);
}
/* the Use buttons that hit, the summons and the mana, up to `upto` */
int inc_use(const Row* r, St* s, double upto) {
  if (upto < s->us_at && !X5(r, X5_I05B | X5_I068 | X5_I0CW)) return 0;  /* nothing is due */
  const int targets = r->targets;
  double speed = 1.0 + inc_x_sspeed(r) + (INC2(r, I2_PACK) ? 0.25 : 0.0) + (INC2(r, I2_HUNTM) ? 0.15 : 0.0);
  while (s->hf_next <= upto && s->hf_next < FIGHT) {
    /* Glyph of Hellfire: every 1.25 s 3 + 3 x level to every enemy in 400, x 2 to a single one, x 0.5 from four on;
     * Amplifying Bracers x 1.5 and their type; not while the hero is invisible */
    double tk = s->hf_next, v = (3.0 + 3.0 * LEVEL) * ((targets == 1) ? 2.0 : (targets >= 4) ? 0.5 : 1.0);
    int kind = (r->imask & I_BRM) ? 1 : (r->imask & I_BRP) ? 2 : 0;
    s->hf_next += 1.25;
    if (!CLS_HIDDEN(s)) inc_all(r, s, N_XP, v * ((kind != 0) ? 1.5 : 1.0), tk, kind, 1.0);
  }
  while (s->us_next[0] <= upto && s->us_next[0] < FIGHT) {  /* Pain Aura: three times to a single enemy */
    double tk = s->us_next[0];
    s->us_next[0] += 1.25;
    inc_dyn(r, s, tk);
    for (int u = 0; u < targets; u++) inc_one(r, s, N_XP, 10.0 + 0.15 * cls_dcs(r, s, tk), u, tk, 2, (targets == 1) ? 3.0 : 1.0);
  }
  while (s->ea_next <= upto && s->ea_next < FIGHT) {
    double tk = s->ea_next;
    s->ea_next += s->ea_per; s->ea_per = 4.0;
    inc_dyn(r, s, tk);
    inc_one(r, s, N_XP, 30.0 + 1.5 * cls_dcs(r, s, tk), 0, tk, 2, 1.0);
  }
  while (s->us_next[1] <= upto && s->us_next[1] < FIGHT) { inc_pet_hit(r, s, 48.0, 1.0, 0, s->us_next[1]); s->us_next[1] += 1.2 / speed; }
  while (s->us_next[2] <= upto && s->us_next[2] < FIGHT) {
    double tk = s->us_next[2], had = CLS_SRC(s, N_XU);
    inc_pet_hit(r, s, 32.0, 4.0, 0, tk);
    if (targets > 1) CLS_ADD_SRC(s, N_XU, 0.30 * (CLS_SRC(s, N_XU) - had) * (double)(targets - 1));  /* cleave, ENHANCED */
    s->us_next[2] += 1.4 / speed;
  }
  while (s->us_next[3] <= upto && s->us_next[3] < FIGHT) {
    double tk = s->us_next[3], n = (X5(r, X5_I09J) ? 1.0 : 0.0) + (X4(r, X4_I0DR) ? 1.0 : 0.0);
    inc_pet_hit(r, s, 55.0, n, 0, tk);
    item_magic(r, s, N_XU, (3.0 - r->potency) * n, 0, tk, n);  /* Feedback (ASSUMPTION: the dummies have mana) */
    s->us_next[3] += 1.35 / speed;
  }
  while (s->us_next[4] <= upto && s->us_next[4] < FIGHT) { inc_pet_hit(r, s, 64.0, 1.0, 0, s->us_next[4]); s->us_next[4] += 1.6 / speed; }
  if (s->us_next[5] <= upto && s->us_next[5] < FIGHT) {
    /* every button of its own cooldown: us_next[5] = the next press of any of them; all are multiples of 20 s but the once
     * per fight ones (50, 60, 75 s), pressed at 0 */
    double tk = s->us_next[5];
    for (int u = 0; u < targets; u++) {
      if (tk == 0.0) {
        if (X5(r, X5_I01R | X5_I0F8)) item_magic(r, s, N_XP, 300.0, u, tk, 1.0);
        if (X5(r, X5_I0DQ)) item_magic(r, s, N_XP, (u == 0) ? 200.0 : 100.0, u, tk, 1.0);
        if (X5(r, X5_I094)) {
          item_dmg(r, s, N_XP, 0.30 * s->mana, u, tk, 0, 1.0);
          inc_stunned(r, s, u, tk, 1.0, 3.0);
        }
      } else {  /* the sheep blow up 1.5 - 3 s later */
        double n = 3.0 + 3.0 * chance01(0.40 * s->lm);
        item_dmg(r, s, N_XP, 200.0 * n, u, tk, 0, n);
        inc_stunned(r, s, u, tk, n * chance01(0.25 * s->lm), 1.0);
      }
    }
    s->us_next[5] = (tk == 0.0 && X5(r, X5_I0TN)) ? 2.25 : 1.0e9;
  }
  s->us_at = (s->hf_next < s->ea_next) ? s->hf_next : s->ea_next;
  for (int u = 0; u < 6; u++) if (s->us_next[u] < s->us_at) s->us_at = s->us_next[u];
  /* mana: pressed when there is room for it (or less than half is left) */
  double room = r->mana_max - 200.0, half_ = 0.5 * r->mana_max;
  if (X5(r, X5_I05B) && upto >= s->mn_a && s->mana <= ((room > half_) ? room : half_)) {
    s->mn_a = upto + 40.0;
    s->mana = (s->mana + 200.0 < r->mana_max) ? s->mana + 200.0 : r->mana_max;
  }
  if (X5(r, X5_I068 | X5_I0CW) && upto >= s->mn_b && s->mana <= ((room > half_) ? room : half_)) {
    s->mn_b = upto + 20.0;
    s->mana = (s->mana + 200.0 < r->mana_max) ? s->mana + 200.0 : r->mana_max;
    if (s->hp_on) hp_add(s, -200.0);
  }
  return 1;
}
/* what the items deal on their own up to the time `upto` */
int inc_periodic(const Row* r, St* s, double primary, double upto) {
  if (upto < s->per_at && !X4(r, X4_I01F) && s->wd_n == 0) return 0;  /* nothing is due */
  const int targets = r->targets;
  const double each = 1.0 / (double)targets;
  const double gap[6] = {0.5, 0.5, 3.0, 2.25, 1.0, 1.25};
  for (int k = 0; k < 6; k++) {
    while (s->xp_next[k] <= upto && s->xp_next[k] < FIGHT) {
      double tk = s->xp_next[k];
      s->xp_next[k] += gap[k];
      for (int u = 0; u < targets; u++) {
        if (k == 0) item_magic(r, s, N_XP, 20.0 * each, u, tk, each);
        else if (k == 1) item_magic(r, s, N_XP, 25.0 * each, u, tk, each);
        else if (k == 2) item_magic(r, s, N_XP, 200.0 * each, u, tk, each);
        else if (k == 4) item_magic(r, s, N_XP, 20.0, u, tk, 1.0);
        else if (k == 5) item_dmg(r, s, N_XP, 25.0, u, tk, 0, 1.0);
        else {
          /* Silver Bow: 1.35 x DCS as an attack: its crit, Attack_Increase, penetration and every effect of an attack */
          double cd = (100.0 <= s->x_chance) ? 100.0 : s->x_chance;
          cd = ((0.0 >= cd) ? 0.0 : cd) / 100.0;
          double pen = (15.0 - r->armor_pen > 0.0) ? (1.0 + 0.04 * 15.0) / (1.0 + 0.04 * (15.0 - r->armor_pen)) : 1.6;
          double hit = (1.35 * cls_dcs(r, s, tk) + r->potency * inc_thorn(r, 1)) * (1.0 + cd * (s->x_mult - 1.0))
                       * (1.0 + atk_inc(r, s, tk)) * pen - r->potency;
          double had = CLS_SRC(s, N_XT);
          item_dmg(r, s, N_XT, hit * each, u, tk, 0, each);
          inc_code(r, s, u, tk, each, s->x_chance, s->x_mult, CLS_SRC(s, N_XT) - had, 2);
        }
      }
    }
  }
  s->per_at = 1.0e9;
  for (int k = 0; k < 6; k++) if (s->xp_next[k] < s->per_at) s->per_at = s->xp_next[k];
  /* the Spirit of Aviana: 25 + 3 x level every 0.45 s; an empowered attack: 35 x level more by the hero */
  while (X4(r, X4_I01F) && s->avi_next < s->avi_until && s->avi_next <= upto && s->avi_next < FIGHT) {
    double tk = s->avi_next;
    s->avi_next += 0.45;
    inc_helper(r, s, 25.0 + 3.0 * LEVEL, 0, tk, 1.0);
    for (int k = 0; k < 3; k++) {
      double w = (s->avi_emp[k] < 1.0) ? s->avi_emp[k] : 1.0;
      s->avi_emp[k] -= w;
      inc_one(r, s, N_XC, 35.0 * LEVEL, 0, tk, k, w);
    }
  }
  for (int k = 0; k < s->wd_n; k++)  /* Serpent Staff wards */
    while (s->wd_next[k] < s->wd_e[k] && s->wd_next[k] <= upto && s->wd_next[k] < FIGHT) {
      double tk = s->wd_next[k];
      s->wd_next[k] += 1.4;
      inc_helper(r, s, 25.0 + floor(0.10 * cls_dcs(r, s, tk)), 0, tk, s->wd_m[k]);
    }
  return 1;
}
double inc_total(const St* s, ulong mask) {
  double v = 0.0;
  for (ulong m = mask & CLS_SEEN(s); m != 0UL; m &= m - 1UL) { int id = 63 - (int)clz(m & (~m + 1UL)); v += CLS_SRC(s, id); }
  return v;
}
#ifndef CLS_SUMMON_SRC
#define CLS_SUMMON_SRC 0UL
#endif
#define INC_SRC_ALL ((NSRC >= 64) ? ~0UL : ((1UL << NSRC) - 1UL))
/* once per event, after the code attacks and before the per-damage procs */
void inc_x_flush(const Row* r, St* s, double primary, int final) {
  double now = final ? FIGHT - 1e-6 : s->x_now;
  inc_dyn(r, s, now);
  if (!s->x_on) {  /* the first event: a ledger may go on over several runs (Windmaster) */
    s->x_on = 1;
    s->cl_seen = CLS_SRC(s, N_AUTO);
    s->hl_seen = inc_total(s, INC_SRC_ALL);
    s->sg_base = s->x_seen = inc_total(s, INC_SRC_ALL & ~(1UL << N_XS));
    s->rod_seen = inc_total(s, CLS_SUMMON_SRC | (1UL << N_XU));
  }
  int did = s->cq_n != 0;
  if (s->cq_n) inc_cast_flush(r, s, primary);
  did |= inc_periodic(r, s, primary, now);
  if (r->x5 != 0 || X4(r, X4_I0DR)) {
    did |= inc_use(r, s, now);
    if (did) inc_dyn(r, s, now);  /* otherwise nothing has changed since the one above */
  }
  if (X4(r, X4_I0E4))
    for (int t = 0; t < r->targets; t++)
      if (s->sl_p[t] > 0.0) { double w = s->sl_p[t]; s->sl_p[t] = 0.0; inc_sledge(r, s, t, s->sl_w[t], w); }
  /* the cleaves: a share of the damage an attack dealt (auto attacks by their ledger, code attacks by inc_code), ENHANCED,
   * to the other dummies */
  if (X3(r, X3_I065 | X3_I0DJ)) {
    double a = CLS_SRC(s, N_AUTO), d = a - s->cl_seen + s->cl_acc;
    s->cl_seen = a; s->cl_acc = 0.0;
    double k = (X3(r, X3_I065) ? 0.15 : 0.0) + (X3(r, X3_I0DJ) ? 0.10 : 0.0);
    if (r->targets > 1 && d > 0.0) CLS_ADD_SRC(s, N_XR, k * d * (double)(r->targets - 1));
  }
  /* Darkflayer: any non-DISEASE damage of the player 3% x Luck (0.2 s): 2 x DCS DISEASE, an attack */
  if (X3(r, X3_I0GJ)) {
    double n = 0.0;
    for (int t = 0; t < r->targets; t++) n += s->bv_p[t];
    if (n > 0.0) {
      double p = inc_lock(s, 0, now, 1.0 - inc_pow(1.0 - chance01(0.03 * s->lm), n));
      double cd = (100.0 <= s->x_chance) ? 100.0 : s->x_chance;
      cd = ((0.0 >= cd) ? 0.0 : cd) / 100.0;
      for (int t = 0; t < r->targets; t++) {
        double w = p * s->bv_p[t] / n;
        if (w <= 0.0) continue;
        double hit = (2.0 * cls_dcs(r, s, now) + r->potency * inc_thorn(r, 1)) * (1.0 + cd * (s->x_mult - 1.0))
                     * (1.0 + atk_inc(r, s, now)) - r->potency;
        double had = CLS_SRC(s, N_XR);
        item_dmg(r, s, N_XR, hit * w, t, now, 0, w);
        inc_code(r, s, t, now, w, s->x_chance, s->x_mult, CLS_SRC(s, N_XR) - had, 2);
      }
    }
  }
  /* Dinokeeper's Rod: 25% of the summons' damage is stored (at most 100 x level) and added to the hero's typed damage, at
   * most the amount of each instance (ASSUMPTION: an instance is worth at least the hero's DCS) */
  if (X4(r, X4_I0SV)) {
    double a = inc_total(s, CLS_SUMMON_SRC | (1UL << N_XU)), n = 0.0;
    s->rod_store += 0.25 * (a - s->rod_seen);
    s->rod_seen = a;
    if (s->rod_store > 100.0 * LEVEL) s->rod_store = 100.0 * LEVEL;
    for (int t = 0; t < r->targets; t++) n += s->rod_c[t][0] + s->rod_c[t][1];
    if (n > 0.0) {
      double cap = n * cls_dcs(r, s, now), use = (s->rod_store < cap) ? s->rod_store : cap;
      s->rod_store -= use;
      for (int t = 0; t < r->targets; t++)
        for (int k = 0; k < 2; k++) {
          double c = s->rod_c[t][k];
          s->rod_c[t][k] = 0.0;
          if (c > 0.0 && use > 0.0) item_dmg(r, s, N_XR, use * c / n - r->potency * c, t, now, k ? 1 : 2, c);
        }
    }
  }
  /* Sanguine Gaze: all damage of the player but its own; at 6000 the next hit releases 4% of it */
  if (X4(r, X4_I00N | X4_I0D9)) {
    double a = inc_total(s, INC_SRC_ALL & ~(1UL << N_XS));
    while (X4(r, X4_I00N) && a - s->sg_base >= 6000.0) {
      s->sg_base += 6000.0;
      for (int u = 0; u < r->targets; u++) item_magic(r, s, N_XS, 0.04 * 6000.0, u, now, 1.0);
    }
    if (X4(r, X4_I0D9) && a > s->x_seen) {  /* Robes of Azshara */
      double v = s->mana + 0.01 * (a - s->x_seen);
      s->mana = (v < r->mana_max) ? v : r->mana_max;
    }
    s->x_seen = a;
  }
  if (s->hp_on && (X3(r, X3_I0NF) || X5(r, X5_I0J5))) {  /* 10% of the damage dealt comes back as health, each */
    double a = inc_total(s, INC_SRC_ALL);
    heal_plain(s, ((X3(r, X3_I0NF) ? 0.10 : 0.0) + (X5(r, X5_I0J5) ? 0.10 : 0.0)) * (a - s->hl_seen));
    s->hl_seen = a;
  }
  if (X4(r, X4_I0GT) && now > s->x_mana_t) {  /* Ocean Chestplate */
    if (inc_frac(r, s) < hero_ratio(s, now) && !final) {
      double v = s->mana + 0.005 * r->mana_max * (now - s->x_mana_t);
      s->mana = (v < r->mana_max) ? v : r->mana_max;
    }
    s->x_mana_t = now;
  }
  if (s->sch_on)
    for (int t = 0; t < r->targets; t++) if (s->sch_t[t] >= 0.0) { cls_chill(r, s, t, s->sch_t[t], 1.0); s->sch_t[t] = -1.0; }
  if (final && r->x_dyn) {  /* the report shows the sheet without the timed buffs */
    Row* w = (Row*)r;
    w->haste = r->b_haste; w->aspd = r->b_aspd; w->mastery = r->b_mast; w->CLS_MAG = r->b_mag; w->CLS_PHY = r->b_phys;
    w->luck = r->b_luck; w->potency = r->b_pot; w->lifesteal = r->b_ls;
    inc_dcs_set(w, s, 0.0);
  }
}
/* the buffs of the first moment; every kernel calls it before its event loop */
void inc_start(const Row* r, St* s) {
  if (INC_OFF || !r->x_any) return;
#if SCN_BOSS || SCN_MOVE
  for (int id = 0; id < NSRC; id++) s->scn0[id] = CLS_SRC(s, id);
#endif
  inc_dyn(r, s, 0.0);
}
/* the item effects of a hero attack instance (IsDamageAttack) on dummy t; code = a code attack: the native orbs and
 * bashes need a real one */
void inc_x_attack(const Row* r, St* s, int t, double now, double n, double chance, double mult, double primary, double dcs) {
  const int targets = r->targets;
  double c = (100.0 <= chance) ? 100.0 : chance;
  c = ((0.0 >= c) ? 0.0 : c) / 100.0;
  s->x_chance = chance; s->x_mult = mult;
  if (now > s->x_now) s->x_now = now;
  if (r->x5 != 0) {
    if (X5(r, X5_ARC | X5_I02T)) s->arc_n += n;
    if (X5(r, X5_I0NI)) {  /* Infinity Breaker: the charge of the Q goes to the next attack */
      double u = (n < s->ni_c) ? n : s->ni_c, v = 40.0 + 1.5 * primary;
      s->ni_c -= u;
      inc_one(r, s, N_XA, 1.2 * v, t, now, 1, u);
      inc_one(r, s, N_XA, v, t, now, 1, (n - u) * chance01(0.20 * s->lm));
    }
    if (X5(r, X5_I0HT)) {
      s->ht_n += n;
      if (s->ht_n >= 7.0 - 1.0e-9) { s->ht_n -= 7.0; s->ht_until = now + 15.0; }
      if (now < s->ht_until) { double v = s->mana + n * (3.0 + 0.004 * r->mana_max); s->mana = (v < r->mana_max) ? v : r->mana_max; }
    }
  }
  if (X3(r, X3_I0IW)) xb_add(s, 5, now, now + 5.0, n);
  if (X3(r, X3_I0P0)) sk_attack(s, now, chance01(0.20 * s->lm) * ((n < 1.0) ? n : 1.0));
  if (X3(r, X3_I077) && c > 0.0) { double v = s->mana + 4.0 * n * c; s->mana = (v < r->mana_max) ? v : r->mana_max; }
  if (X3(r, X3_I0IQ)) {
    if (now < s->iq_until) {
      double w = n * chance01((50.0 + 0.5 * r->crit) / 100.0), base = 10.0 + 0.20 * (r->agi + r->str + r->intel);
      /* PreDamage_Dummies n06E: + 0.40 x DCS for the Agility and Strength heroes, x (0.40 x DCS) for the Intelligence hero */
      double raw = (cls_primary(r) == r->intel) ? base * (0.40 * dcs) : base + 0.40 * dcs;
      for (int k = 0; k < 4 && k < targets; k++) inc_one(r, s, N_XA, raw, (t + k) % targets, now, 1, w);
    } else if (now >= s->iq_ready) { s->iq_ready = now + 25.0; s->iq_until = now + 8.0; }
  }
  if (X3(r, X3_I0D7)) item_magic(r, s, N_XA, 150.0 * n * chance01(s->lm - 1.0), t, now, n * chance01(s->lm - 1.0));
  if (X3(r, X3_I00F)) item_magic(r, s, N_XA, 183.0 * n * chance01(0.10 * s->lm), t, now, n * chance01(0.10 * s->lm));
  if (X3(r, X3_I072)) inc_one(r, s, N_XA, 75.0 + 0.04 * r->mana_max, t, now, 1, n * chance01(0.25 * s->lm));
  if (X3(r, X3_I0J2)) inc_one(r, s, N_XA, 5.0 + LEVEL, t, now, 0, 2.0 * n);
  if (X3(r, X3_I026)) {
    if (now <= s->vip_e[t]) inc_one(r, s, N_XA, 0.25 * dcs, t, now, 0, n);
    s->vip_e[t] = now + 3.0;
  }
  if (X3(r, X3_I02A)) {
    double b = cls_buffs(r, s, t, now) + inc_apoc_mass(s, t, 0, now) + inc_apoc_mass(s, t, 1, now) + inc_apoc_mass(s, t, 2, now)
               + (X3(r, X3_I0IA | X3_I0NF) ? 1.0 : 0.0) + (X3(r, X3_I0DE) ? 1.0 : 0.0) + (X3(r, X3_I007) ? 1.0 : 0.0);
    if (r->imask & I_LBOW) b += inc_curse_mass(s, t, now);
    if (b > 0.0) inc_one(r, s, N_XA, 12.0 * b, t, now, 0, n);
  }
  if (X3(r, X3_I03A) && s->first_n[t] < 1.0) {
    double w = (n < 1.0 - s->first_n[t]) ? n : 1.0 - s->first_n[t];
    s->first_n[t] += w;
    item_dmg(r, s, N_XR, (250.0 * (1.0 + c * (mult - 1.0)) * (1.0 + atk_inc(r, s, now)) - r->potency) * w, t, now, 0, w);
  }
  if (X3(r, X3_I073) && c > 0.0) for (int u = 0; u < targets; u++) if (u != t) inc_one(r, s, N_XA, 175.0, u, now, 2, n * c);
  if (X3(r, X3_I0D2) && now <= s->ram_until) {
    s->ram_until = -1.0;
    inc_one(r, s, N_XA, 1.25 * dcs, t, now, 2, (n < 1.0) ? n : 1.0);
  }
  if (!s->code_at) {
    if (X3(r, X3_I0CX)) {
      double v = 250.0;
      for (int k = 0; k < 4 && k < targets; k++, v *= 0.9) item_magic(r, s, N_XA, v * 0.20 * n, (t + k) % targets, now, 0.20 * n);
    }
    if (X3(r, X3_I03O)) for (int u = 0; u < targets; u++) item_magic(r, s, N_XA, 100.0 * 0.20 * n, u, now, 0.20 * n);
    if (X3(r, X3_sor7)) item_magic(r, s, N_XA, 40.0 * n, t, now, n);  /* ASSUMPTION: the dummies have mana */
    if (X3(r, X3_I0D6 | X3_I0ON | X3_I0IW | X3_war2)) {
      double w = 0.15 * n;
      inc_stun_for(s, t, now, w, X4(r, X4_I0E4) ? 1.25 : 1.0);
      inc_sledge(r, s, t, now, w);
    }
  }
  inc_dyn(r, s, now);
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
  if (INC_OFF || !s->ca_on || !s->ca_any) return;
  s->ca_any = 0;
  for (int t = 0; t < r->targets; t++) {
    double p = s->ca_p[t], e = s->ca_e[t], n = p + e;
    if (n <= 0.0) continue;
    s->code_at = 1;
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
    s->code_at = 0;
  }
}

#ifdef N_BV
/* deal the pending per-damage procs (primary: the hero's primary attribute now) */
void inc_bv_flush_(const Row* r, St* s, double primary, int final) {
  inc_code_flush(r, s, primary);
  if (r->x_any) inc_x_flush(r, s, primary, final);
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
  double scourge = 0.0, scourge_when = 0.0;
  if (s->bv_any) {
  s->bv_any = 0;
  double c = chance01(0.03 * s->lm);
  int kind = (r->imask & I_BRM) ? 1 : (r->imask & I_BRP) ? 2 : 0;
  double base = (20.0 + 1.6 * primary) * ((kind != 0) ? 1.5 : 1.0);
  for (int t = 0; t < r->targets; t++) {
    if (s->bv_p[t] <= 0.0) continue;
    double n = s->bv_p[t], w = n * c, when = s->bv_w[t];
    s->bv_p[t] = 0.0;
    if (w <= 0.0) continue;
    /* Signet of the Swarm: 3% x Luck, the hero deals 25 + 5 x level DISEASE */
    if (INC2(r, I2_SWARM)) item_dmg(r, s, N_SWARMD, (25.0 + 5.0 * LEVEL) * w, t, when, 0, w);
    /* Crown of the Scourgelord: 2.5% x Luck, Carrion Swarm over the dummies */
    if (INC2(r, I2_SCOURGE)) { scourge += n * chance01(0.025 * s->lm); scourge_when = when; }
    /* Legacy of the Hanged: 2% x Luck, stun 1.5 s */
    if (INC2(r, I2_HANGED)) {
      double st = 1.0 - inc_pow(1.0 - chance01(0.02 * s->lm), n);
      inc_stun_for(s, t, when, st, X4(r, X4_I0E4) ? 1.875 : 1.5);
      inc_sledge(r, s, t, when, st);
    }
    /* Chromatic Hourglass: 6% x Luck per damage instance, the class cuts its Q cooldown (inc_hourglass) */
    if (INC2(r, I2_HOURG)) s->hg_n += n * chance01(0.06 * s->lm);
    if (s->bv_g) {
      item_dmg(r, s, N_BV, base * w, t, when, kind, w);
      if (kind != 0) inc_apoc(r, s, t, when, (kind == 1) ? 1 : 0, w);
    }
    if (r->imask & I_SIGIL) item_dmg(r, s, N_SIGIL, (50.0 + 2.0 * primary) * w, t, when, 0, w);
  }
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
  if (!(r->imask & (I_DINO | I_SWIM))) return;
  double dn = 0.0, dn_when = 0.0;
  for (int t = 0; t < MAXT; t++) if (s->dn_p[t] > 0.0) { dn += s->dn_p[t]; dn_when = s->bv_w[t]; }
  if (dn > 0.0) {
    double c = chance01(0.25 * s->lm);
    double p = inc_lock(s, 1, dn_when, 1.0 - inc_pow(1.0 - c, dn));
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
void inc_bv_flush(const Row* r, St* s, double primary, int final) {
  /* nothing was left to deal, nothing is due and no item works at every step */
  if (!final && !s->tick && !s->ca_any && !s->bv_any && s->cq_n == 0 && s->x_now < s->per_at && s->x_now < s->us_at) return;
  inc_bv_flush_(r, s, primary, final);
#if SCN_BOSS || SCN_MOVE
  /* the scenarios' multipliers of all damage of the player (PreDamage_Increase, the last lines): Dragonslayer x 1.15 against
   * a boss, Motion-powered Enhancer Cape x 1.12 while the hero moves */
  if (final && r->x_any) {
    double k = ((SCN_BOSS && X5(r, X5_I027)) ? 1.15 : 1.0) * ((SCN_MOVE && X5(r, X5_I0HZ)) ? 1.12 : 1.0) - 1.0;
    if (k > 0.0) for (int id = 0; id < NSRC; id++) { double v = CLS_SRC(s, id) - s->scn0[id]; if (v > 0.0) CLS_ADD_SRC(s, id, k * v); }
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
  if (r->x_any) inc_x_attack(r, s, t, now, n, chance, mult, primary, dcs);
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
  const double m0 = m;  /* the attack of the stream; m counts what it does */
  if (X4(r, X4_I0VA)) m *= 1.15;  /* Beads of Madness: the enemies attack 15% faster */
  if (X5(r, X5_I0II)) m *= 0.85;
  if (X5(r, X5_I08L)) m *= 0.82;
  const int cursed = j == 0 && now < s->cz_until;  /* Oblivion's Edge: the attack misses */
  if (X4(r, X4_I0OO) && j == 0 && now < s->ins_until) { m *= 1.25; hit *= 0.60; }  /* Insanity: 25% faster, - 40% damage */
  recover(r, s, now);
  double gain = 0.0;
  if (r->imask & I_PCB) gain += 3.0;
  if (r->imask & I_ICE) gain += 2.0 + (0.01 / 5.0) * r->mana_max;
  if (gain > 0.0) { double v = s->mana + m * gain; s->mana = (v < r->mana_max) ? v : r->mana_max; }
  if (r->imask & I_EVD) heal_plain(s, m * chance01(0.05 * s->lm) * 0.08 * r->mana_max);
  if (r->imask & I_MASO) heal_plain(s, m * 0.003 * s->hp_max);
  if (r->imask & I_SOD) item_magic(r, s, N_SOD, 125.0 * m * chance01(0.08 * s->lm), j, now, m * chance01(0.08 * s->lm));
  if (r->imask & I_CHAOS) item_magic(r, s, N_REFL, 12.0 * m, j, now, m);
  if (r->x_hits) {
    double prim = cls_primary(r);
    if (now > s->x_now) s->x_now = now;
    if (X4(r, X4_I0VA)) inc_one(r, s, N_XP, 15.0, j, now, 0, m);  /* 15 per attack */
    if (X4(r, X4_pgin) && now < s->pg_until) inc_one(r, s, N_XP, 60.0, j, now, 0, m);
    if (X4(r, X4_I0NH)) {
      double w = m * chance01(0.35 * s->lm);
      if (now < s->nh_ready - 1e-9) w *= 1.0 - s->nh_p;  /* the 0.2 s timer: two dummies at one moment */
      else s->nh_p = w;
      s->nh_ready = now + 0.2;
      inc_one(r, s, N_XS, 1.5 * cls_dcs(r, s, now), j, now, 2, w);
    }
    /* Insanity: the marked dummy's attacks deal 20 + 0.6 x primary around it, twice on 40% x Luck */
    if (X4(r, X4_I0OO) && j == 0 && now < s->ins_until)
      for (int u = 0; u < r->targets; u++) inc_helper(r, s, 20.0 + 0.60 * prim, u, now, m * (1.0 + chance01(0.40 * s->lm)));
  }
  if (!cursed) taken_event(r, s, now, m, chance01(0.05 * s->lm));
  cls_attacked(r, s, j, now, m);
  double land = m * hit_chance(r, s, now);
  double evaded = m - land;
  if (cursed) { land = 0.0; evaded = 0.0; }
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
  m = m0;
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
  if (k0 > 0 && k0 + ((frozen > 0.0) ? 5 : (stun > 0.0) ? 3 : 2) >= INC_NG) {
    /* a long stun put this attack at the end of the grid: the grid starts here, or the next attack would fall off it */
    for (int i = 0; i < INC_NG; i++) s->dm[j][i] = (i + k0 < INC_NG) ? s->dm[j][i + k0] : 0.0;
    s->db[j] += 0.5 * (double)k0;
    k0 = 0;
  }
  dummy_push(s, j, k0 + 5, frozen);
  dummy_push(s, j, k0 + 3, stun);
  dummy_push(s, j, k0 + 2, m - frozen - stun);
  int lead = 0;
  while (lead < INC_NG && s->dm[j][lead] <= 0.0) lead++;
  if (lead > 0 && lead < INC_NG) {
    for (int i = 0; i < INC_NG; i++) s->dm[j][i] = (i + lead < INC_NG) ? s->dm[j][i + lead] : 0.0;
    s->db[j] += 0.5 * (double)lead;
  }
  dummy_note(s, j);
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
    if (!s->nx_ok) {
      s->nx_ok = 1; s->nx_at = 1.0e9; s->nx_j = -1;
      for (int j = 0; j < targets; j++) if (s->nx_t[j] < s->nx_at) { s->nx_at = s->nx_t[j]; s->nx_j = j; }
    }
    next = s->nx_at;
    if (s->nx_j >= 0) { *hit_j = s->nx_j; *hit_k = s->nx_k[s->nx_j]; }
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
