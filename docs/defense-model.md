# Incoming damage on the hero (2.5.2c map) — notes for the defense model

Decided by the user:
- 2026-11-17: each dummy hits for 5% of max HP once per second, dummies 0.2 s apart; heal 75% of max HP every 3 s; HP floor 1.
- 2026-11-20: round(N*122/176) dummies are melee (Normal attack), the rest ranged (Magic attack).
- 2026-11-21: damage reduction is NOT modelled (a hit is exactly 5% of max HP); own temporary reductions are not
  modelled either. All dummies stand right next to the hero. Lifesteal, HP regeneration and healing items are
  ignored unless they change damage dealt (e.g. through an HP-dependent damage effect); then they are counted.
  The pipeline below is kept for reference only.

Monsters on the map (war3map.w3u + placed units, service units with 1 HP excluded; melee = weapon type
"normal", the engine flag UNIT_TYPE_MELEE_ATTACKER):
- melee 60 types / 122 placed (attack types: normal 56, chaos 22, siege 20, pierce 14, hero 8, magic 1);
- ranged 36 types / 54 placed (magic 40, chaos 8, pierce 6, normal 1).

Order of the map's damage pipeline for a hit on a hero (tools/jass_inline.py, tools/jass_rules.py):
1. PreDamage_Reduce (PreDamageEvent 6), attacks only: evasion = 1 - product of hit-chance factors
   (items evtl/rwiz/rump/dust 0.95, I051 0.92, I0BM/I0U9 0.90, I07A 0.88, I07C 0.87, tcas 0.85 at <=30% mana,
   I0IS/I0SU 0.84, I0DL 0.82, I06J 0.82 at low HP, PoG evasion; class: Feral Druid A0C4, Rogue A007,
   DH A0E4 and I04X, Monk Fortifying Brew A0IL, Windmaster B010). On evade: I0BM 50 spell damage back,
   mana/heal items, Monk counter (Fist of the White Tiger), DH Demon Spikes damage, etc.
2. Engine: attack-type table vs Hero armor (war3mapMisc DamageBonus*: Normal 0.85, Magic 0.85, Pierce 0.85,
   Chaos 1.25, Hero 1.25, Siege 1.00), armor reduction 0.04*A/(1+0.04*A) (DefenseArmor=0.04, AGI 0.1 armor).
   Native item abilities: flat "reduces damage taken from attacks by N", Spiked Carapace (AUts) and Thorns
   Aura (AEah) reflect % of melee damage.
3. ArmorDamage_Reduce (ArmorDamageEvent 2): ~60 multiplicative % rules (items, glyphs I0HD/I0HA/I01H/I0EH,
   talents, own buffs), Spell Damage Reduction for spells only, flat DamageFlat_Reduce, absorbs (Ignore Pain,
   Power Word: Shield, Runesword), Stagger, and a floor of 10% of the pre-armor amount.
4. AfterDamage_Global / PreDamage_Enemies: on-damage-taken effects (Berserk I0A2, Axe Mastery I0LO,
   Warlord's Battlemask I0GE, Seal of the Black Empire I09X, Sunstrider Crown I04M, Dragonscale I02Q,
   Shield of Death I0B5, Chaos Shard wneu, Lightning Shield I0GC), lifesteal.
Script reflect of Dragon Sentinel Blazing Shield (A0O1): 5*level + 0.5*armor magical per attack received.

> 2026-12-23: the section "Map audit of every GPU class" near the end corrects the older class sections.

## Berserker: effects of incoming hits (inventory 2026-11-21, map 2.5.2c)

Item pool: 335 items (shop + drop + legendaries, `farm.hybrid.class_cl.full_space`). Source: war3map_norm.j
(`Trig_Hero_Attacked` = EVENT_PLAYER_UNIT_ATTACKED, fires when an attack starts, before evasion;
`Trig_PreDamage_Enemies` = PreDamageEvent 4, before evasion (PreDamageEvent 6); `Trig_OnDamage_Enemies` =
OnDamageEvent 4, after evasion; native item abilities from war3map.w3a + default WC3 ability data).

Order for one dummy attack on the hero:
1. attack starts -> `Hero_Attacked` effects (melee and ranged, evaded or not);
2. PreDamage 4 (`PreDamage_Enemies`, any damage of an enemy with amount >= 0.01, attacks and non-attacks):
   Axe Mastery, Berserk, Warlord's Battlemask, Seal of the Black Empire — also before evasion;
3. PreDamage 6 (`PreDamage_Reduce`): evasion (attacks only); an evaded hit has amount 0;
4. damage lands (5% max HP in our model) -> native reflects (melee only) and `OnDamage_Enemies`
   (amount after evasion): Sunstrider Crown, Dragonscale Aura.

| Effect | Trigger / rule | Damage / value | Type |
|---|---|---|---|
| Spiked Carapace A083 (The Blockade I0BC, Volcanic Shield stre) | native AUts, melee hits | 10% of the melee damage (A083 Uts1 = 0.10; the Volcanic Shield tooltip says 15%); one ability, does not stack | defensive (native) |
| Thorns Aura A0NH (Topaz Amulet I0BD, Ursal's Mighty Plate I0GX, Lament of the Kaldorei I0JK) | native AEah lvl 1, melee hits | 10% (default AEah DataA1 = .1; Topaz tooltip says 5%); same aura, does not stack | defensive (native) |
| Dragonscale Chestplate I02Q (aura B08E) | OnDamage, attacks | 10% of damage taken, to the attacker | spell, untyped |
| Sunstrider Crown I04M | OnDamage, attacks (melee + ranged) | 15% of damage taken, random enemy in 600 | magical |
| Shield of Death I0B5 | attacked, 8% x Luck | 125 to the attacker | spell (DAMAGE_TYPE_MAGIC) |
| Chaos Shard wneu | attacked, every attack | 12 to the attacker | spell (DAMAGE_TYPE_MAGIC) |
| Axe Mastery talent I0LO | PreDamage 4, any enemy damage; 5% x Luck (10% for self-damage), 0.2 s cooldown | axe 20 + 1.25 x DCS | attack-type (existing kernel formula) |
| Berserk talent I0A2 | PreDamage 4: no buff B03J -> stacks 0 + bloodlust A0K9 (6 s); with buff -> stacks + 1 | +12% AS + 3% (2% Fury) per stack | buff |
| Warlord's Battlemask I0GE | PreDamage 4, 8% x Luck | bloodlust A0OE: +28% AS, 6 s | buff |
| Seal of the Black Empire I09X | PreDamage 4, 25% x Luck, below 20 stacks | +1 Mastery per stack (max 20, until combat ends) | buff |
| Plasma-Core Belt I0F2 | attacked | +3 mana | mana |
| Icecrown Ring I015 | attacked | +2 + 0.2% max mana; freezes the attacker 2.5 s (cooldown 20 s, 12 s at low HP) | mana, fewer hits |
| Nerubian Scales I06N | attacked, 5% x Luck | stuns the attacker 1.5 s | fewer hits |
| Evasion items | PreDamage 6, attacks | Jungle Legguards I07A 12%, Shado-Pan Faceguard I07C 13% (+100 spell damage on evade), Gladiator's Insignia I0IS 16%, Dark Veil Mantle I0SU 16%, Cloak of Revan I0DL 18%, Dark Iron Ale I06J 18% at <= 40% HP; multiplicative | — |

HP-dependent damage in the pool (need the hero's HP): Boneslicer (crit + 0.5 x missing HP%), Mask of the Blood
Fanatic I0U5, Shoulderpads of Crimson Fury I024, Immortal Gladiator's Mask arsc, The Furnace I079, Belt of
Living Strength fgun, Bloodhowl I05N, Blade of the Fallen Seraph I00J (also self-damage). Healing that then
counts: lifesteal, HP regeneration and healing-type effects of the build.

### Berserker: healing and the DamageIncrease pool (2026-11-27)

Decisions: the model heal (75% max HP every 3 s) is a Healing Type heal from the hero itself if the primary
attribute is Intelligence, otherwise from an ally (Berserker: ally). Healing only runs when the hero's health or
Bloodlord's Regalia changes the damage.
- Healing trigger: amount x (1 + received modifiers [Sacred Claymore .15, Husk of Nordrassil .18 (.30 own),
  Bloodlord's Regalia .10, Dragon Figurine .01 per armor (hero armor taken as 0.1 x Agility), The Darkglaive -.30,
  Titan's Breastplate -.50] + own Healing Power for own heals); own heals add Dreamweaver's 8, Fist of the
  Vindicator 5 + 5% Int, Plaguedoctor's 0.5 x Potency. Crimson Fury: Healing Type, regeneration and lifesteal stop at 38%.
- Bloodlord's Regalia: stores 100% of own / 20% of allies' Healing Type healing; every 3 s (after the model heal)
  deals 20% x stored x (1 + 0.06 x level) to every dummy (all are within 500).
- Lifesteal on auto attacks (AfterDamage_Global): item % + Vampiric Aura (Bloodreaver Scythe 13%, Seraph 10%) x
  damage dealt; Edge of the Red Court makes it Healing Type and adds 10 + level; Goredrinker adds
  min(0.5% of 5300, 3% own max HP).
- Regeneration (continuous): "+N Health per second" + Healing Aura 10 + Unholy Aura 5, x (1 + "Increases your
  Health Regeneration by N%" + Dark Iron Ale 1% per 3% missing), + 1% max HP (Shield of Revendreth, Sigil of the
  Ancients); Titan's disables it, Cursed Skull makes it damage. Primalist Ring: +0.5% Physical Type damage per point.
- Healing Type on attacks (Ursoc's Claw 3% max HP, Nathrezim Shiv 10 + 1%, Earthliving, Moon Scythe), on spellcasts
  (Crown of the Highlord, Amber's Gaze, Crusader's Chestplate, Tribal Staff, Seraphim Staff; Holy Scepter plain),
  on hits (Jade Forest Mantle, Gladiator's Insignia on evade, Staff of Idrassil blessing 2% max HP per second for
  5 s after any damage taken); plain: Masochist Mask, Eversong Defender, Seal of Vampirism, Bloodstone's aura.
- DamageIncrease pool: 1 + hero-health entries + Voodoo Doll .03 + Ancient Voodoo Doll (.04 + .02 per other buff on
  the target) + Giantsbane .0075 x target armor. Buffs counted: Venomous Axes, Wounded, Surge of Toxins (the kernel
  tracks no other Berserker debuff windows).
- Approximations: Cursed Skull regeneration damage is not a damage instance; Axe Mastery's 0.2 s cooldown is not
  modelled; Icecrown's freeze timer restarts on the first attack after it is ready, whatever that attack's share.

## Death Knight: incoming hits and healing (inventory 2026-11-27, map 2.5.2c)

Item pool: 336 items (`full_space`), all screened by `tools/one_slot_gpu.py death_knight`. The shared layer
(farm/hybrid/incoming_cl.py) brings every generic item above; class integration in farm/hybrid/death_knight_cl.py.
Strength hero: the model heal comes from an ally (`CLS_INT_HERO 0`); Primalist Ring 0.4% Physical Type per point
of HP regeneration; hero armour for Dragon Figurine / Bloodforged = 3 + 0.1 AGI + item armour (+4 bone shield with
Marrowrend, as in the damage formula).

| Effect | Trigger / rule (war3map_norm.j) | Value | Modelled |
|---|---|---|---|
| Spell health cost | Death Grip, Blood Strike, Frost Strike 10%, Unholy Fury 15% of current HP; `UnitDamageTargetBJ(negm_0344, ...)` | a damage instance taken (PreDamage_Enemies: Battlemask, Seal, Idrassil); lowers HP | yes |
| Blood specialisation heal | `Blood_Specialization` on every DK spell (A0I0 level 2) | 20 + 3% max HP x Blood Tap, own Healing Type | yes |
| Blood Strike heal | `Blood_Strike` | (60 x rank - 40) + 10% max HP x Blood Tap, x2 Siphoning Sword I0NM, own Healing Type | yes |
| Blood Presence | `Presence` every 0.25 s while mana >= drain, HP < 100%, Blood or Death Presence I05O | (8 + 0.25% max HP x max mana / 100) / 4, own | yes |
| Blood Feast I0CU (or Mask of the Blood Hungerer I0NJ) | PreDamage_Heroes, any damage of the DK player | 2 + 0.2% max HP x Blood Tap per instance, own | yes (talent now active) |
| Bloodworms I03W | OnDamage_Heroes, source o01U | heal 50% of the worm hit; healer = the worm (DK player's Healing Power, Bloodlord 20%) | yes |
| Healing received | trigger Healing | Blood glyph level 2: +8% + 0.7% per Mastery; Bloodforged Armor I03X: +5% + 1% per armor | yes |
| Max HP growth | Blood Strike +1 max HP (not after ERW rest) | hits are 5% of the current max HP | yes |
| Presence mana | Plasma-Core Belt / Icecrown Ring mana on hits | Frost / Unholy presence turn mana into damage | yes (shared layer) |
| DamageIncrease pool | PreDamage_Increase, all damage of the DK player except ENHANCED / UNIVERSAL | chill / freeze / Grim Reaper + hero-health entries + Voodoo Dolls + Giantsbane, one additive pool | yes |
| Will of the Necropolis I0G9, Anti-Magic Zone I03G, Maw's 5% spell reduction, bone shield armour | ArmorDamage_Reduce | damage reduction | no (no reduction modelled) |

Notes: Sulfuras echo is DAMAGE_TYPE_ENHANCED and gets no pool (Berserker fixed the same way); Ancient Voodoo
Doll counts the debuffs the kernel tracks (Outbreak, Blood Plague, Chill, Freeze, Marrowrend). Seal of the Black
Empire Mastery feeds Tlum, Frost Strike (Frost), the Outbreak tick rate (Unholy) and the Blood healing bonus.
Approximations: health is the expected health; max HP growth does not raise current HP.
Fire Orb splash fixed 2026-11-27 (user decision): it is DAMAGE_TYPE_NORMAL damage dealt inside
PreDamage_Items_Glyphs, so PreDamage_Increase runs on it — Potency and the Blood Plague flat are added and the whole
DamageIncrease pool (chill / freeze / Grim Reaper + the entries above) applies per target; no type bonus, no crit.
22 frozen fixtures with the Fire Orb are marked "model_fix". One-slot: Elemental Orb (Fire) +1.3 / +1.3 / +6.3.

Blood Feast in the search (user decision 2026-11-27): `farm.top.TALENT_INCLUDE` puts I0CU in every DK talent pool,
`farm.top.ITEM_INCLUDE` adds Bloodlord's Regalia, Mask of the Blood Hungerer and the health items (Crimson Fury,
Immortal Gladiator's Mask, The Furnace, Belt of Living Strength, Bloodhowl, Dark Iron Ale, Icecrown Ring) to the
top-N item pool when they are not in it. The one-slot file has a "combos" table: Blood Feast with each of them and
the talent's gain over the item alone (Bloodlord +33 / +35 / +37; health items -4 .. +6: healing keeps the health
up, which lowers the missing-health bonuses and raises Belt of Living Strength).

One-slot changes (5 targets, top-150 by spec): entered Frost and Blood — Blade of the Fallen Seraph, The Furnace,
Shield of Death, Giantsbane, Ursal's Mighty Plate, Immortal Gladiator's Mask, Ancient Voodoo Doll, Volcanic Shield;
Unholy — the same without Immortal Gladiator's Mask, plus Icecrown Ring, Warlord's Battlemask, Belt of Living
Strength. Talent pools by the screen unchanged (14 / 14 / 15); Blood Feast is added by TALENT_INCLUDE (below).

## Armour penetration and Ice Cleaver (2026-11-27, war3map_norm.j)

ArmorDamage_Increase runs on every damage >= 1 to an enemy. Sources of one branch add up (sequential ifs).
- Item / ability penetration (Gutripper I031 2, Shadow Blade I0QV 2, Elemental Orb (Shadow) I0NT 6, Silent
  Messenger I0QN 3, ability A042 8, class talents) only for DAMAGE_TYPE_NORMAL with attack type Chaos / Hero / Magic /
  Normal / Pierce / Siege: unit attacks and damage dealt with ATTACK_TYPE_MELEE (Axe Mastery). Triggered spells use
  ATTACK_TYPE_NORMAL = Spells (engine id 0) and get none; items are checked on the damage source, so summons get none.
- Voidseeker Hood I07Y (2): Magical Type DAMAGE_TYPE_NORMAL; Iron Cleaver I055 (3): Physical Type DAMAGE_TYPE_NORMAL.
  A second CalculateArmorPenetration on top: amount x m(A-p1) x m(A-p2) / m(A), A = the target's real armour.
- DAMAGE_TYPE_ENHANCED (Sulfuras echo) and DISEASE (Plaguebearer): none. Giantsbane reads the real armour (no penetration).
Models before: the summed item penetration on all damage. Death Knight top builds (all with the Shadow Orb) lose
14-21% after refinement; one-slot Shadow Orb -38 / -36 / -33, Silent Messenger -16 / -15 / -13.

Ice Cleaver lgdh (Item_Glyphs, OnChill / OnFreeze, CC_Hero = the hero): attacks 18% x Luck Ice Nova (250: every
dummy) chill 4 s; every chill 3% and every freeze 6% of max mana as Magical damage to that unit. Counted: Frost Orb,
Ice Nova, Death Knight ghouls / Sindragosa / Frost Strike, Icecrown Ring freezes of attackers (shared layer).
Item-effect damage (reflects, Sunstrider, Shield of Death, Bloodlord, Ice Cleaver) also gets Potency (and the DK Blood
Plague flat) per instance, like any damage of the hero (PreDamage_Increase).

## Demon Hunter: incoming hits and healing (inventory 2026-11-27, map 2.5.2c)

Item pool: 337 items, all screened (`tools/one_slot_gpu.py demon_hunter`). Agility hero (model heal from an ally),
armour 1 + 0.1 AGI + items (E00A / E00B udef 1), Primalist Ring 0.5% Physical Type per point of HP regeneration.

| Effect | Trigger / rule (war3map_norm.j) | Value | Modelled |
|---|---|---|---|
| Evasion | PreDamage_Reduce: Inner Demon A0E4 learned; Fallout I04X outside Vengeance / Meta | hit chance x 0.88; x 0.92 | yes |
| Demon Spikes (Vengeance, A0RH) | PreDamage_Enemies on every attack against the hero (before evasion); PreDamage_Reduce on every evaded attack | 4 + 10% STR + 10% AGI to the attacker, untyped (Spells); x2 while B05N (A0RJ, 6 s after the cast) | yes (source "Demon Spikes") |
| Vengeance healing | PreDamage_Heroes: every damage instance of the DH player; on evade 20 + Mastery | 2 + 0.3% max HP, own Healing Type | yes |
| Vengeance in Meta | trigger Healing: every heal on the hero +4 + 0.5 x armour (before multipliers) | flat | yes |
| Demonsurge (Vengeance) | own Healing Type and lifesteal while Fury < max: 10 + 8 x level -> GenerateFury(1) | Fury in Meta drains 5 + stacks per second and ends the form at 0 (trigger Fury) | yes: Vengeance Meta now ends and is recast |
| Bloodlet I05S | +10% lifesteal (attacks); own Healing Type (after multipliers) + lifesteal >= 40% max HP -> Feast on Blood (A0RG, 7 s): +17 + 3 x level attack damage; the excess is lost | | yes (talent active) |
| Demonhide Shoulderpads I0V9 | Inner Demon restores 25% max HP (own) | evasion x2 while moving: not modelled (the hero stands) | yes |
| Fallout I04X | on evade: faerie fire A0FQ on the attacker (-3 armour, 4 s) | | yes |
| Demonic Wards I05M, Darkness I0PA, Inner Demon reduction | armour / damage reduction | | no |
| Metamorphosis HP % kept on form change; E00B base regeneration 0.25 / s | | | no (same max HP; 0.25 / s left out) |

Shared fixes with this class: Dark Veil Mantle I0SU restores 4% max mana per evaded attack (all classes: Death Knight
one-slot +7.7 / 0 / +9.0); item armour is a shared column; class hooks for evasion, attacked / evaded, own healing,
lifesteal and flat healing. DH damage kinds for penetration: auto attacks, Throw Glaive and the chaos part of Eye
Beam (ATTACK_TYPE_CHAOS) get the item penetration and Iron Cleaver; Magical Type spells Voidseeker; the rest none.
Fire Orb splash goes through the class damage (Potency with the Havoc 1.35 modifier, DamageIncrease, Havoc Fury
procs). One-slot: Vengeance bare 115.6 -> 151.2 (Demon Spikes 43.5 DPS, Meta ends ~every 10 s by Demonsurge);
Bloodlet Vengeance +30; top-150 refinements with the Shadow Orb 11-15% lower (penetration only on attacks).
Speed (CPU pocl, 2^14 builds without such items): Havoc 121k -> 117k rows/s; Vengeance (hits always on) 403k -> 83k.


## Dragon Sentinel: incoming hits and healing (inventory 2026-11-27, map 2.5.2c)

Item pool: 336 items, all screened (`tools/one_slot_gpu.py dragon_sentinel`). Strength hero (model heal from an ally),
hero armour = the sheet armour (4 + 0.1 AGI + items + Draconic Scales), Primalist Ring 0.4% Physical Type per point of
HP regeneration. Shared items come from farm/hybrid/incoming_cl.py; class integration in farm/hybrid/dragon_sentinel_cl.py.

| Effect | Trigger / rule (war3map_norm.j) | Value | Modelled |
|---|---|---|---|
| Blazing Shield reflect (A0O1, every spec) | `Dragon_Sentinel_Attacked` (EVENT_PLAYER_UNIT_ATTACKED, before evasion), every attack against the DS | 5 x rank + 0.5 x current armour, Magical (Spells), to the attacker; a second hit with chance (10 + 0.1 STR under Molten Armor B03K, + 15 in Dragon Form) x Luck | yes (source "Blazing Shield (отражение)"): hits are always on |
| Dragonfire / Dragon Claw on the attacker (B02B / B06C, each one runs gg_trg_Dragonfire) | same trigger | Backfire I0HQ: 6 + 0.3 STR Magical to the attacker; a heal of 4 x rank + 2% max mana on the DS (healer DS) | yes: Backfire now counts (talent active) |
| Emerald heal procs | trigger Healing, healer DS, target a hero, not PreventOnHeal: 8% x Luck (x1.15 Legacy) | Cleansing Fire 4 x damage on a random enemy (+ Legacy CDR) | every DS heal: Dragonfire heal, Lifebinder ticks, Dragon Form, Cleansing Fire cast, Ysera's Gift |
| Ysera's Gift I0JE | every 0.5 s: the most wounded allied hero in 700, the DS itself when there is none, if below 100% health | 3% max mana, healer DS | yes (expected health < max; feeds the Emerald procs) |
| DS heals on itself | Dragon Form 25% max HP; Lifebinder Loop 2% of current health; Cleansing Fire 80 + 10% max HP + 3 Mastery (Emerald); the Emerald damage proc heal 10% of that (PreventOnHeal) | own Healing Type | yes (health only) |
| Molten Armor / Earthen Crust armour | B03K +2 (+3 Earthen Crust) | raises the reflect (0.5 x armour) and Draconic Scales potency | yes (existing armour timeline) |
| Blazewing Guard I0TJ, Backfire / Molten Armor reductions | ArmorDamage_Reduce | damage reduction | no |

Map fixes with this class (GPU only): every DS spell uses ATTACK_TYPE_NORMAL (Spells), so item penetration only reaches the
auto attack (with Iron Cleaver); Voidseeker Hood reaches the Magical Type spells; Branded lowers the real armour of the
target (Giantsbane reads it). Fire Orb splash goes through the class damage (Potency, Sulfuron / glass, Alexstrasza,
Melting Flames, Branded, procs, the DamageIncrease pool), no type bonus, no crit. Sulfuras echo: no penetration, no pool.
Frost Orb and Ice Cleaver chills (Ancient Voodoo Doll counts Dragonfire, Dragon Claw, Branded, Cleansing Fire and Chill).
Seal of the Black Empire Mastery feeds Tlum, Ruby Burnout, Engulfing Flames, Dragonfury generation and cast refunds.

Fixtures: all 2760 frozen fights changed (Blazing Shield answers every attack): 2378 marked "incoming", 382 "model_fix";
the 18 refinements re-frozen from the GPU (top builds with the Shadow Orb / Silent Messenger 10-28% lower: penetration
only on attacks). `-DINC_OFF=1` (tests only) switches the hits and the health off: it replays the frozen Part-A fights
without changed items bit for bit (test_incoming). One-slot bare 268.3 / 219.5 / 138.5 -> 328.2 / 278.2 / 184.6; talents
entered: Earthen Crust, Backfire (all specs), Ysera's Gift (Emerald). Speed (CPU pocl, 2^14 top-150 rows): Ruby
35k -> 13k, Obsidian 26k -> 11k, Emerald 25k -> 12k rows/s.
Approximations: health is the expected health; the Emerald Dragon Form group heal is taken as 25% max HP; Ysera's Gift
ticks at 0.5 s multiples; Lifebinder's own cast heal and the Cleansing Fire centre bonus (x1.5) are not counted.

## Druid: incoming hits and healing (inventory 2026-11-27, map 2.5.2c)

The caster Druid E009 only (the Feral Druid O00R is another class). Item pool: 336 items, all screened
(`tools/one_slot_gpu.py druid`). Intelligence hero: the 75% model heal is the druid's own Healing Type heal (healer
E009). Hero health 230 + 15 STR + item Health, armour 5 + 0.1 AGI + items (unit data E009: uhpm 230, udef 5). The druid
has no Physical Type damage, so the Primalist Ring gives nothing. Class integration in farm/hybrid/druid_cl.py.

| Effect | Trigger / rule (war3map_norm.j) | Value | Modelled |
|---|---|---|---|
| Druid heals (Trig_Healing, healer E009, not regeneration) | every heal of the druid | + 5 + 0.03 INT | yes |
| I0K5 Mana from Healing | Trig_Healing Func014, healer the druid | mana 2.5% of the heal amount on the target (the druid) | yes: the model heal and I08Q heals give mana (needs the health: on with the talent) |
| I0P4 Regenesis | Trig_Healing Func014, 12% x Luck | Regenesis 6 s on the target: +25% healing taken | yes (expected buffer) |
| I08S | Trig_Healing Func018, 12% x Luck, the target below 100% | the heal applies once more | yes (health only) |
| I08Q | PreDamage_Heroes: any damage of the druid's player | heals the most wounded hero (the druid) 3 + 0.2% max mana x Starsurge | yes |
| I02F Aggressive Growth, I0K2 / I0K3 (Wild Growth / Nourish), I0ML (allies) | need Wild Growth / Nourish targets or allies | | no: never cast in the fight |
| Wisp Guardian | -3 armour on the target | real armour: Giantsbane reads 12 | yes |

Map fixes with this class (GPU only): every druid spell is ATTACK_TYPE_NORMAL (Spells), so item penetration only reaches
the auto attack (with Iron Cleaver); Voidseeker Hood reaches the Magical Type spells; treants (summons) get no item
penetration. Fire Orb splash: 20 + 0.35 INT + Potency per dummy, Glass Cannon, the DamageIncrease pool, Wisp armour,
damage procs (mana, I08Q), no type bonus, no crit. Sulfuras echo: no penetration, no pool. Frost Orb / Ice Cleaver chills
(Ancient Voodoo Doll counts Wisp Guardian, Entangling Roots and Chill). Seal Mastery feeds the Magical multiplier
(Tlum slope), the Balance scale and cast refunds.

Fixtures: 1352 of 1840 frozen fights unchanged (still checked), 274 marked "incoming", 214 "model_fix"; 5 of 12
refinements re-frozen from the GPU (Shadow Orb top builds about 15% lower: penetration only on attacks). `-DINC_OFF=1`
replays the Part-A fights bit for bit (test_incoming). One-slot bare unchanged (83.6 / 116.0); entered the top 150:
Shield of Death, Sunstrider Crown, Crimson Fury, Ice Cleaver, Ursal's Plate, The Furnace, Volcanic Shield / Giantsbane,
Voidseeker, Bloodhowl. Speed (CPU pocl, 2^14 top-150 rows): Restoration 32k -> 19k, Balance 30k -> 19k rows/s.
Approximations: health is the expected health; Regenesis / I08S chances use one trial per heal call.

## Feral Druid: incoming hits and healing (inventory 2026-11-27, map 2.5.2c)

The Feral Druid O00R only (the caster Druid E009 is another class). Item pool: 336 items, all screened
(`tools/one_slot_gpu.py feral_druid`). Agility hero (model heal from an ally), health = the sheet health
(250 + 15 STR + items, Bear Form +480), armour 1 + 0.1 AGI + items (O00R / O00J / O01B udef 1). Primalist Ring 0.5%
Physical Type per point of HP regeneration. Class integration in farm/hybrid/feral_druid_cl.py.

| Effect | Trigger / rule (war3map_norm.j) | Value | Modelled |
|---|---|---|---|
| Survival Instincts evasion (A0C4 learned, rank 1) | PreDamage_Reduce | hit chance x (1 - (0.02 x level + 0.01 x 10% STR)) | yes |
| Bear Form regeneration (Guardian, O01B) | Health_Regen | + 0.2 AGI (+ 0.25 STR with Son of Ursoc I0KM / Shoulderpads I0RW) HP per second | yes (health, Primalist Ring) |
| Guardian healing received (A0MP level 2) | trigger Healing | + 5% + 0.8% per Mastery | yes (health only) |
| Rake in Bear Form | Rake tick, per target | heal 3 x level(A0MN) + 0.3% max HP, own Healing Type | yes (health only) |
| Fresh Wound I0AE | PreDamage_Heroes, every attack damage instance (IsDamageAttack) | heal 2% max HP, own Healing Type | yes (health only; the +2% max HP attack damage was already in) |
| Lifesteal on the Razor Claws shares | AfterDamage_Global on IsDamageAttack (Swipe / Rake parts dealt as ATTACK_TYPE_HERO attacks) | | yes (expected share) |
| Guardian of Elune I0KK | PreDamage_Enemies, only IsDamageSpell | heal 1.5% max HP + mana | no: the dummies attack |
| Survival of the Fittest I0A1 | ArmorDamage_Reduce | damage reduction | no |
| Survival Instincts cast A0C4 (instant, 15 mana, 9 s; heal 100 + 0.8 AGI + 8% max HP, Dreamwalker I0KN x1.3 and, in B05L, the Roar bloodlust A036 again: +7 s) | Survival_Instincts, OnSpellcast_Heroes (next-hit bonus = Strength of the Wild only), Dynamic_CDR (-1 s per avoided attack) | | yes (2026-11-30): the kernel picks the best of never / on cooldown / just before the Roar buff ends (Dreamwalker with Savage Roar or I0RY); Sulfuras arming, cast heals |

Map fixes with this class (GPU only): Swipe, Savage Bite and Rake are ATTACK_TYPE_NORMAL (Spells), so the item penetration
only reaches the auto attack and the Razor Claws shares (ATTACK_TYPE_HERO, with Iron Cleaver); Physical Type spells get
Iron Cleaver, Lunar Inspiration (Magical Type) Voidseeker. Maim lowers the real armour of the main target (Giantsbane reads
11). Fire Orb splash: 20 + 0.35 AGI (the Python model used INT) + Potency per dummy, Glass Cannon, the DamageIncrease pool,
damage mana, no type bonus, no crit. Sulfuras splash (Magical Type DAMAGE_TYPE_NORMAL) gets Potency per dummy and the pool
(PreDamage_Increase skips only ENHANCED / UNIVERSAL); the echo: no penetration, no Potency, no pool. Frost Orb / Ice Cleaver
chills (Ancient Voodoo Doll counts Rake, Maim and Chill). Seal Mastery feeds the Magical slope, Cat Form attack damage,
Ferocity cap and rate, cast refunds and the Guardian healing.

Fixtures: 1953 of 2760 frozen fights unchanged (still checked), 435 marked "incoming", 372 "model_fix"; all 18 refinements
re-frozen from the GPU (Shadow Orb / Silent Messenger top builds 6-21% lower: penetration only on attacks; Iron Cleaver
builds up to 8% higher: it now reaches the Physical Type spells). `-DINC_OFF=1` replays the Part-A fights without changed
items bit for bit (test_incoming). One-slot bare unchanged (220.5 / 166.4 / 193.9); entered the top 150: Shado-Pan
Faceguard, Shield of Death, Sunstrider Crown, Ursal's Mighty Plate, Dragonscale Chestplate, Topaz Amulet, The Furnace,
Shoulderpads of Crimson Fury, Belt of Living Strength. Speed (CPU pocl, 2^14 top-150 rows): Primal 30k -> 18k, Guardian
40k -> 19k, Savage 30k -> 21k rows/s.

## Hunter: incoming hits and healing (inventory 2026-11-27, map 2.5.2c)

Item pool: 335 items, all screened (`tools/one_slot_gpu.py hunter`). Agility hero (model heal from an ally), ranged
(H001, base Hvwd), health 230 + 15 STR + items, armour 0.1 AGI + items (the Hvwd base armour is not in the map files:
taken as 0; only Dragon Figurine reads it). Primalist Ring 0.5% Physical Type per point of HP regeneration. The Hunter has
no class effect of incoming hits, evasion or healing that changes damage (the Health_Regen pet heal of Dire Beasts heals
Grylls only); every effect comes from the shared item layer. Pets and the Serpent Sting dummy are not attacked and have
no items: no penetration, no DamageIncrease items, no lifesteal.

Map fixes with this class (GPU only): the auto attack, Split Shot and the Steel Arrowheads Multi-Shot are ATTACK_TYPE_PIERCE
attacks (item penetration + Iron Cleaver); Serpent Sting, its ticks, Multi-Shot, Steel Trap, Howl of the Packleader and
Maul are ATTACK_TYPE_NORMAL Physical Type (Iron Cleaver only), Marksmanship untyped (none); Sulfuras Voidseeker. Fire Orb
splash: 20 + 0.35 AGI + Potency per dummy (each with its own Sting / wound armour), Aspect of the Eagle, Glass Cannon, the
pool; Sulfuras splash with Potency per dummy and the pool; the echo without penetration / Potency / pool. Seal Mastery feeds
Marksmanship, Howl, the Beast Mastery pet speed, the Survival tick cooldown cut and cast refunds.

Fixtures: 1884 of 2760 unchanged, 401 "incoming", 475 "model_fix"; all 18 refinements re-frozen (Shadow Orb / Silent
Messenger top builds 3-16% lower; one Iron Cleaver Survival build +2%). `-DINC_OFF=1` replays the Part-A fights without
changed items bit for bit. One-slot bare unchanged (243.3 / 221.2 / 265.4); entered the top 150: Shado-Pan Faceguard,
Dragonscale Chestplate, Shoulderpads of Crimson Fury, Shield of Death, Topaz Amulet, Sunstrider Crown, Ice Cleaver
(Marksmanship), Primalist Ring (Beast Mastery, Survival). Speed (CPU pocl, 2^14 top-150 rows): Marksmanship 28k -> 17k,
Beast Mastery 29k -> 17k, Survival 29k -> 18k rows/s.
Aspect of the Eagle reads the distance to the target (+1% per 50, at most 13%): the Hunter stands at its attack range
(user decision 2026-11-30), 500, Dark Ranger's Longbow I08J +150 (the only range source in the map) -> 13% on all damage
of the Hunter's units and Marksmanship attack cooldown x 0.87. Every other distance (the dummies' hits) is melee.

## Monk: incoming hits and healing (inventory 2026-12-04, map 2.5.2c)

Item pool: 336 items, all screened (`tools/one_slot_gpu.py monk`). Strength hero (model heal from an ally), melee (N04R),
health 300 + 15 STR + items, armour 0.1 AGI + items (base armour not in the map files: 0). Primalist Ring 0.4% Physical
Type per point of HP regeneration. Class effects of incoming hits (all ranks 1, A040 = 1 / 2 / 3 for Windwalker /
Brewmaster / Mistweaver):

| Effect | Script | Model |
|---|---|---|
| Fortifying Brew passive evasion (A0IL) | PreDamage_Reduce: hit chance x (1 - P), P = 4% + 2% + 0.1% x AGI; Brewmaster + 4% + 0.2% x Mastery; B05X (the A0IL roar, 4 s after the cast) x 1.5; every Celestial attack since the last evade x (1 - 0.5 P) (Brewmaster: every Monk attack, code attacks included, + Flurry Strikes 40% x Luck), every empowered Niuzao-stance attack x (1 - P); an evade resets the counts | the counts are a distribution (components (c, e, mass), at most 12, the lightest joins its nearest neighbour); Seal Mastery moves P |
| Tigereye Brew I0KY | on an evaded attack 40% x Luck (100% vs A0J1 sources: none here) Fist of the White Tiger: code attack (NextDamageIsAttack, ATTACK_TYPE_SIEGE) 1 x AGI on the attacker | Potency, Fists of Fury (expected share consumed), attack crit, Physical bonus, item penetration, pool, Warstaff cut, Dark Ranger's Longbow, lifesteal; PreDamage_Heroes: Windwalker Celestial attack (+ Flurry), Shado-Pan drain, Brewmaster counts, Mistweaver 40% mist. It does not take the Power Strike buff or Wrath of Xuen (not modelled) |
| Stagger (StaggerCalculation, OnDamageEvent 4.01) | every damage the Monk takes (not from the Stagger dummy) adds D x (1 / (1 - r) - 1), r = 0.25 + 0.00003 x max HP (Brewmaster 0.00005), taken back 5 s later (at least 0); Stagger_Periodic every 1 s: the h02G dummy (Player 11, an enemy) deals 20% of it to the Monk | as on the map (user decision 2026-12-04): of the landed 5% max HP hit the Monk loses 1 - r at once and r goes into Stagger (ArmorDamage_Reduce x (1 - r), then D x (1 / (1 - r) - 1)); Seraph self-damage too. Each tick: health loss and a damage-taken event (Battlemask, Seal, Idrassil) |
| Shado-Pan Teachings I09U | GetPowerStrikeDamage (not the Windwalker echo): + 18% of Stagger, Stagger x 0.82; it is called by Power Strike, by every Celestial attack check (Xuen stance or Windwalker, code attacks too) and by Fortifying Brew under Avatar of Xuen | the same calls |
| Celestial Wrath of Niuzao (A0R7, Brewmaster) | Stagger x 0.60 | yes |
| Scepter of Niuzao I0U9 | Fortifying Brew heals 40% of Stagger, Stagger x 0.60; hit chance x 0.90 | yes (the 0.90 in the shared layer) |
| Renewing Mist (A0F7) on the Monk | B014 6 s (Mistweaver's Bloom I0UB 8 s, heal x 1.15); Renewing_Mist_Periodic every 1 s: (20 + 0.25 STR + 0.5% max HP [x 2 Expel Harm]) x (1 + 0.5% INT), Rising Mist I04Y x 1.5 on 40% x Luck; Mistweaver heals twice on (5 + 0.8 Mastery)%; Expel Harm I0L2 Stagger x 0.96 per heal. A Yu'lon-stance attack runs it (full), a Mistweaver attack (code attacks too) at 40%; Power Strike under Avatar of Yu'lon twice | yes (heals only with the health model; Expel Harm's Stagger part with hits) |
| Shoulderpads I0UD | Renewing Mist cast heals 3 x the tick | yes |
| Coming of Yu'lon I0PN / Celestial Wrath of Yu'lon (A0R6) | Wrath of Yu'lon on the Monk: 30 + 1.5 STR + 2 INT (x 0.5 from Coming of Yu'lon) | yes (the A0R6 point is taken at the Monk) |
| Avatar of Yu'lon I0U7 | Renewing Mist: PowerStrike_Avatar = 0, Avatar = Yu'lon; Fortifying Brew under it: the Yu'lon dummy heals 50 + 12% max HP + 12% max mana | yes (the cleared Power Strike avatar is a map fix: model_fix) |
| Fists of Fury I0KX | 10% of the Monk's magical damage (OnDamage_Heroes) and of the Monk's healing on heroes in combat (Trig_Healing, after the multipliers), at most 50 x level | the healing part needs the health model: on with the talent; the Sulfuras splash and magical item damage now feed it too |
| Drunken Haze I0L1 | dummies miss (an engine miss, no avoided-damage event) | not modelled (own damage reduction) |
| Power Strike stun / taunt | 1 s stun on the target (Avatar of Niuzao 2.5 s, all within 250) | not modelled (the dummies' attack stream ignores the Monk's stuns) |

Map fixes with this class (GPU only): the auto attack, the Fortifying Brew attack and the counter attack are attacks (item
penetration + Iron Cleaver); Power Strike, its echo, Celestial attacks, White Tiger and Wrath of Xuen are Spells Magical Type
(Voidseeker); Fire Orb splash 20 + 0.35 STR + Potency per dummy with Glass Cannon and the pool (Inner Harmony is a
DamageIncrease entry); Sulfuras splash STR + Potency per dummy (+ Fists of Fury); the echo without penetration; Frost Orb /
Ice Cleaver chills; Dark Ranger's Longbow on the code attacks (Fortifying Brew attack, counter; the Monk's autos are
melee). Brew_first policies are skipped without Avatar of Xuen (they fight exactly like the others: bit-identical).

Fixtures: 1391 of 2760 unchanged, 749 "incoming", 620 "model_fix"; all 18 refinements re-frozen (Brewmaster and
Mistweaver no longer equal). `-DINC_OFF=1` replays the Part-A fights without changed items / talents bit for bit (1095).
One-slot bare unchanged (166.8 / 96.2 / 96.2); entered the top 150: Shado-Pan Faceguard, Shield of Death, Sunstrider
Crown, Shoulderpads of Crimson Fury, Ursal's Mighty Plate, The Furnace, Dragonscale Chestplate / Topaz Amulet
(Windwalker), Ice Cleaver (Brewmaster, Mistweaver), Volcanic Shield (Mistweaver); talents Shado-Pan Teachings and Tigereye
Brew in every spec. Speed (CPU pocl, 4096 random top-150 rows, 24 rotation policies per row): Windwalker 8.1k -> 3.4k,
Brewmaster 8.7k -> 2.9k, Mistweaver 7.4k -> 3.3k rows/s (about half the rows wear an incoming item).

## Shared layer fix (2026-11-27, with Feral Druid / Hunter)

On-evade damage (Shado-Pan Faceguard I07C 100 untyped, I0BM 50 untyped) did not switch the hit stream on: classes without
other hit effects (Death Knight, Druid, Berserker without its talents, Demon Hunter Havoc / Devourer) never counted it.
`I_HIT_DEP` now includes them: Death Knight 19, Demon Hunter 13, Druid 8 frozen fights marked "incoming"; Shado-Pan
Faceguard entered the one-slot top 150 of every spec except Vengeance (it already had hits).

## Sulfuras splash Potency (2026-11-30, all GPU classes with the incoming model)

The Sulfuras splash is Magical Type DAMAGE_TYPE_NORMAL: PreDamage_Increase adds Potency (x the Potency modifier) and the
DamageIncrease pool per dummy (it skips only ENHANCED / UNIVERSAL). Berserker, Death Knight, Demon Hunter, Dragon Sentinel
and Druid now deal it per dummy through their class damage (Potency, the type bonus, the class DamageIncrease entries,
penetration by kind, damage procs); before it was primary x dummies. Fixtures marked "model_fix" (I0BR in
MODEL_FIX_ITEMS): Berserker 5, Death Knight 147, Demon Hunter 14, Dragon Sentinel / Druid already marked; refinements with
Sulfuras re-frozen (+0.1% to +5%, one Ruby build +4%). One-slot bare and top 150 unchanged.

## Dark Ranger's Longbow I08J (2026-12-04, all GPU classes with the incoming model)

OnDamage_Items_Glyphs, IsDamageAttack and (IsDamageRanged or IsDamageCode): the attack Curses the target (A0IY, 3 s; only
the Ancient Voodoo Doll reads it: the dummies' damage reduction is not modelled); a critical one makes the n06L dummy fan
(A0GQ: up to 2 targets within 800) and PreDamage_Dummies has the hero deal 0.40 x DCS to each (ATTACK_TYPE_NORMAL untyped
code damage: Potency, Glass Cannon, the pool, no penetration, no crit) and Curse it. All dummies stand by the hero: each
gets 2 / targets of the arrows. Which attacks count: ranged auto attacks (Hunter, Druid, Berserker Headhunter / Poison,
Demon Hunter in Metamorphosis) and the code attacks (Hunter Split Shot and the Steel Arrowheads Multi-Shot, Berserker
throwing axes, Demon Hunter Throw Glaive and the F-ability chaos attacks, the Feral Razor Claws shares, the Sulfuras echo:
Curse only, it cannot crit). Melee auto attacks never. The +150 range feeds Aspect of the Eagle (Hunter).
Layer: incoming_cl `inc_longbow`, `inc_echo_curse`, the Curse mass in `pool_of`. One-slot (Longbow row): Hunter
289 / 252 / 301 -> 305 / 258 / 306, Berserker Headhunter / Poison +14, Demon Hunter +1..2, Druid +2, Feral unchanged
alone (needs the Razor Claws talent).

## Feral Druid: Primal Instinct I0RS (2026-12-04)

PrimalInstinctsCheck: the Feral Druid in Cat Form (O00J) or Bear Form (O01B) with I0RS counts as a summon (Savage and
Guardian; nothing in Primal, O00R). Modelled:
- PreDamage_Increase: every damage x (1 + Pet Damage) x 0.90 (Pet Damage = item "+N% Pet Damage" + 1.5% per point);
  no Physical / Magical Type bonus (both blocks need PrimalInstincts == false; Glass Cannon stays); the summon crit block
  instead of the hero's (chance 0 + Beastfury I0OH 25, crit damage x 2.0 + Predaplant Thorn 0.20; attacks and Magical
  Type with I0TM / I04F); DamageIncrease + 0.18 Mark of the Wild I06B, + 0.50 on attacks Rexxar's Fury (I04A -> A0PP ->
  B049); Tiger's Visage's hero entry skipped.
- ArmorDamage_Increase: item penetration stays (it reads the source's items), Voidseeker / Iron Cleaver not.
- Attack speed: Packleader's Talisman I0GQ + 25%, Huntmaster's Sigil I0NL + 15%; Mark of the Wild + 40 max mana.
- Skyfeather Gloves I0T2: the hero restores 1% of summon damage x (1 + 1% per 25 max mana).
Also fixed for the hero without the talent: Tiger's Visage schl gives + 50% of the item Pet Damage as DamageIncrease.
Not modelled (no class models them yet, hero branch included): Dinokeeper's Warmace I0P2 (a summon deals 160% AD on 25%
x Luck of attacks), Shugi's Swimsuit I0FF (done 2026-12-07), Frostwolf Insignia I09F, I0H7 / I0TY heals (Saberclaws I06K and Apocalypse
I07U: done 2026-12-06, see below),
Skyfeather's mana-scaled Pet Damage; see the open item gaps below.
One-slot: Primal Instinct alone Guardian 166.4 -> 149.8, Savage 193.9 -> 169.5 (x 0.90, no crit); with pet items and
points it gains (bare Savage + Rexxar's / Mark of the Wild / Packleader's / Huntmaster's / Predaplant / Tiger's,
20 pet points, Beastfury: 600 -> 1286). The one-slot screen does not put it into the top talents (it needs pet items):
Since 2026-12-06 (user decision) the Savage / Guardian search pools always add Primal Instinct
(TALENT_INCLUDE), the summon and 15%+ Pet Damage items (ITEM_INCLUDE: I05W, I04A, I06B, schl, I0GQ, I0NL, I0T2,
I0SV, I0P2, I0TY) and the Beastfury glyph I0OH (GLYPH_INCLUDE, farm/top.py; Primal is unchanged).

## Saberclaws I06K (2026-12-06, every incoming-layer class)

PreDamage_Items_Glyphs (PreDamageEvent 3, before PreDamage_Increase) Func002Func005Func012Func041: an IsDamageAttack
instance (the auto attack and the code attacks: Axe Mastery axes, the DH chaos attacks / Throw Glaive, the Razor Claws
shares, the Monk's Fortifying Brew strike and Tigereye counter, the Hunter's attack shots), amount >= 1, the source
holds I06K: 50% x Luck the player's Saberclaws dummy deals 1.5 x the hero's primary attribute (GetHeroStatBJ with
bonuses), x (1 + CriticalStrike_Rating) on CriticalStrike_Chance, ATTACK_TYPE_NORMAL / DAMAGE_TYPE_NORMAL without
NextDamageIsAttack: untyped code damage of an ally dummy (Potency, Glass Cannon, the pool, no penetration, no crit of
its own). The crit globals are the ones the player's previous PreDamage_Increase left (stage 3 runs before stage 5);
the kernels use the attack's own crit chance and Rating (attack multiplier - 2). Shared helper `inc_saber`
(farm/hybrid/incoming_cl.py), source "Saberclaws"; fixtures re-frozen as model_fix. Not modelled: summons in
Summons_Group (chance 1% of the summon's max HP x Luck: pets, ghouls, treants; their max HP is not in the models).
One-slot: Saberclaws enters the top 150 of DK (all), DH Devourer, DS Emerald, Druid (both), Feral Druid (all).

## Apocalypse I07U (2026-12-06, every incoming-layer class)

PreDamage_Items_Glyphs (stage 3: the damage type is still the one the code set, the crit has not retyped it):
- the source holds I07U and its damage is Physical Type: the caster dummy casts A0C3 faerie fire (B08A, Fae1 2 armour,
  3 s); Magical Type: A0Q8 (B08B, 2 armour, 3 s). Not with Primal Instinct (Func009Func074).
- IsDamageAttack of the holder: A0Q9 cripple (B08C, 3 s: Cri2 0.12 attack speed of the dummy).
- summon damage of the owner (or Primal Instinct): A0QA (B08D, 3 s).
- PreDamage_Increase Func035Func028: x 1.12 on any ally damage (not ENHANCED / UNIVERSAL) while the target has all four;
  ArmorDamage_Reduce: a dummy's attacks x 0.88 under B08D, its damage x 0.85 with all four.
Modelled (shared `inc_apoc`, `inc_apoc_w` in farm/hybrid/incoming_cl.py): B08A / B08B per dummy as 3 s windows of the
expected application (the hero's Physical / Magical Type damage: class spells typed by the kernel, typed attacks,
the Sulfuras splash); every armour factor of that dummy mixes the -2 / -4 armour states in (B08A and B08B independent);
B08C on every IsDamageAttack instance (with Saberclaws in `inc_on_attack`); the Ancient Voodoo Doll counts B08A /
B08B / B08C. The Druid's damage is spread by shares: a deal that hits every dummy averages their states, else the main
one. Not modelled: B08D and the x 1.12 (no class tracks summon damage per dummy; none of the four-buff states without
it), the dummies' -12% attack speed and x 0.88 / x 0.85 (incoming), item damage (item_dmg) as a typed source.
Fixtures re-frozen as model_fix; one-slot: Apocalypse also enters the DS Emerald top 150 (it was in all others).

## Per-damage procs: Glyph of Blood Violence, Sigil of Al'ar, Black Raven (2026-12-07, every incoming-layer class)

PreDamage_Items_Glyphs (stage 3) Func002: amount >= 1, the source has max life >= 5 and no A0BZ (the hero or a summon,
never a dummy). Then, per damage instance:
- Glyph of Blood Violence I0H6 (Func009Func004): not DAMAGE_TYPE_DISEASE, 3% x Luck: the hero deals 20 + 1.6 x primary
  (GetHeroStatBJ with bonuses), DAMAGE_TYPE_DISEASE, not an attack; Amplifying Bracers I0IK x 1.5 Magical Type,
  I0P1 x 1.5 Physical Type (item_dmg kind 2 = Physical Type in every kernel).
- Sigil of Al'ar I09E (Func009Func008Func035): not DISEASE, 3% x Luck: the hero deals 50 + 2 x primary, DISEASE.
- Black Raven I0HR (Func009Func008Func013): the source holds it (the hero), the player's 2 s timer has run out: the
  hero deals 7 x 30 DAMAGE_TYPE_MAGIC without NextDamageType (untyped, Potency per hit) to that target.
Shared `inc_bv` / `inc_bv_summon` / `inc_bv_flush` (farm/hybrid/incoming_cl.py): the kernels count the non-DISEASE
damage instances of the hero (every class damage function, item damage, Fire Orb / Sulfuras splash, the echo) and
of the summons (DK Army / Bloodworms, Druid treants, Hunter pets: Blood Violence and Sigil, not the Raven) per dummy;
the procs are dealt from the event loop (item_dmg from a damage function would be call-graph recursion), at the time
of the triggering damage. Excluded as DISEASE: DK Plaguebearer, the DS passive Burnout, the procs themselves; the
Saberclaws dummy damage. The DS item damage of the Saberclaws dummy and the DISEASE procs gives no DS procs any more.
Approximations: the Raven fires on the first expected hero damage after the timer (a damage event with probability
< 1 still starts it); Blood Violence / Sigil DISEASE damage does not start the Raven; the Druid has no Physical Type
bonus (I0P1 Blood Violence gets the Physical armour only). The glyph moved out of NO_EFFECT (bit G_BV); one-slot:
Blood Violence ranks 3rd-7th of 13 glyphs; Black Raven enters the Berserker Headhunter / Fury top 150.
Fix found on the way: the report buffers were sized by stale host NSRC constants (an overflow since Saberclaws,
crashed the Feral Druid report); class_cl sizes them by the kernel's #define NSRC, a test checks the names.

## More per-damage items (2026-12-07, every incoming-layer class)

Row.imask is full; these six ride on Row.im2 (a pinc column holding bits, `INC_BITS2`, `INC2(r, I2_*)`):
- Signet of the Swarm I07W: the item's aura puts B00S (Locust Swarm) on enemies within 500 (all dummies stand by the
  hero). Signet_of_the_Swarm_Periodic every 1.25 s: the hero deals 10 + 0.2 x primary to each, again on
  ((100 - life%) / 4)% x Luck (untyped, not an attack: Potency, Mallet x 1.5, per-damage procs). PreDamage_Items_Glyphs
  Func009Func008Func011: non-DISEASE damage 3% x Luck: the hero deals 25 + 5 x level DISEASE. Sources "Signet of the
  Swarm" / "(DISEASE)". Ticks are dealt at the flush up to the latest damage time and up to 30 s at the end.
- Coldspine Rod I08P (Func008Func005): every Magical Type damage instance of the hero, (5 + 1% max mana)% x Luck:
  gg_trg_Chill 4 s on the target (CC_Hero = the hero) -> `cls_chill`: Ice Cleaver and the class's chill tracker
  (Voodoo Doll count, the DK's chill bonus). Magical instances are the ones the kernels already pass to inc_apoc(k=1).
- Chromatic Hourglass I06O (Func008Func015): any damage 6% x Luck: the hero's Q ability (udg_Ability_Q) cooldown
  minus 20% of its full cooldown while it cools down. Q per class: Berserker Toxic Sack A0A6, DK Blood Strike A0G1,
  DH The Hunt A076, DS Dragon Strike A0OB, Druid Starfire A08N, Feral Druid Survival Instincts A0C4, Hunter Serpent
  Sting A0E3, Monk Power Strike A0JS. `inc_hourglass` after each flush. With the kernels' cast-when-ready rotations a
  shorter cooldown can lower the DPS a little (more casts of a weak Q, fixtures down to x0.94).
- Crown of the Scourgelord I041 (Func008Func019): non-DISEASE damage 2.5% x Luck: the n065 dummy's Carrion Swarm
  from the hero to the target; PreDamage_Dummies has the hero deal 0.75 x (AGI + STR + INT) DISEASE to each unit
  hit (every dummy: they stand by the hero).
- Legacy of the Hanged I0DC (Func008Func021): any damage 2% x Luck: stun 1.5 s: `inc_stun` moves that share of the
  dummy's attacks due within 1.5 s to then (only matters with the incoming hits).
- Sinister Deathblade ram1 (Func002Func005Func016Func002): a non-DISEASE attack of the holder 6% x Luck: the hero
  deals 1.5 x DCS, ATTACK_TYPE_CHAOS / DAMAGE_TYPE_DISEASE with NextDamageIsAttack: it crits like an attack (the
  attack's chance and multiplier), DISEASE armour without penetration, no type bonus, no Blood Violence, Mallet x 0.5.
  Not modelled: its own Saberclaws / Apocalypse cripple procs (second order), Potency x Potency_Modifier, the
  "+20% Spell damage taken" (the dummies deal physical attacks).
Also fixed: the source ledger's `seen` mask is a ulong (the Hunter passed 32 sources: the auto attack vanished from
the report and the fight); a test keeps NSRC <= 64.

## Progenitor Mallet I0HH (2026-12-07, every incoming-layer class)

PreDamage_Increase Func035Func002 (not ENHANCED / UNIVERSAL; Potency is already added, the crit has not retyped the
damage yet): when the player's hero holds I0HH, the holder's own damage that is neither Magical nor Physical Type nor
IsDamageAttack x 1.5, every other damage of the player x 0.5 (typed spells, attacks and code attacks, summons, the
Saberclaws dummy). `INC_MALLET(r, hero_plain)` in every class damage function, item damage (untyped item damage of
the hero x 1.5), the Fire Orb splash (x 1.5) and the Sulfuras splash (x 0.5); the ENHANCED echo is untouched.
Fixed with it: the Berserker's Surge of Toxins is DAMAGE_TYPE_DISEASE (PreDamage_Heroes) and no longer starts Blood
Violence / Sigil procs.

## Summon items: Dinokeeper's Warmace I0P2, Shugi's Swimsuit I0FF (2026-12-07; DK, Druid, Feral Druid, Hunter, Mage, Necromancer, Paladin)

Summons_Group (Summon_Spawns: any non-hero unit with max life >= 5 but a few dummy types; Primal Instinct adds the
Feral Druid himself):
- Dinokeeper's Warmace (Func002Func005Func012Func008): an IsDamageAttack of the holder, 25% x Luck, the group not
  empty, the player's 0.2 s cooldown: the summon with the most max life deals 1.6 x the holder's DCS to the target,
  NextDamageIsAttack (a summon attack: summon crit, Pet Damage %, it can proc the Swimsuit), untyped.
- Shugi's Swimsuit (Func002Func005Func016Func064): an IsDamageAttack of a unit in the group, 10% x Luck: that unit
  deals 75 to the target, untyped, not an attack.
Shared `inc_dino` / `inc_swim` (pending like the per-damage procs, flushed with them; one Dinokeeper per damage event
stands for the cooldown, attacks are slower than 0.2 s) and per class `cls_dino` / `cls_swim`:
DK: the ghoul (else a Bloodworm) while one is up, through the summon damage (plague flat, no Potency); Hunter: the
current pet (else another one up), pet damage rules; Druid: a treant while they are up (10 s after the cast);
Feral Druid: only with Primal Instinct, the hero himself is the biggest summon (a code attack through the class
damage) and gets the Swimsuit on his attacks (item damage). Fixtures re-frozen as model_fix.

## Mage: Part B, the direct path (2026-12-07)

Mage scoring was a compiled closed form over the whole fight. Part B (user choice "variant a") adds a direct path:
`mdeal` scores each damage event per kind and per dummy with that dummy's armour and pool, and feeds the shared layer
(inc_apoc, inc_bv / inc_bv_summon, inc_dealt, inc_on_attack, attack_heal). A build takes it when it has an
incoming-layer item, a pool / Voodoo item, armour penetration, Fire Orb, Sulfuras, Voidseeker, Iron Cleaver or the
Blood Violence / Hellfire glyphs; every other build keeps the compiled score, and `INC_OFF` replays all 2760 Part-A
fixtures bit-exact. Map fixes of the direct path: penetration only on auto attacks; Fire Orb splash 20 + 0.35 INT +
Potency per dummy; Sulfuras (INT + Potency) Magical Type with spell crit; Hellfire without penetration; the echo is
ENHANCED (no Potency, pool or Mallet); hydras are summons (no pool, Mallet x 0.5). The mage is an Intelligence hero,
so the model heal is its own (Bloodlord's Regalia stores all of it). Chromatic Hourglass acts on Living Bomb (Q).
CLS_SUMMONS: Dinokeeper's Warmace on the mage's auto attacks while a hydra is up (Lava Spawn fractions weigh it),
1.6 x DCS through the hydra rules; Shugi's Swimsuit on hydra attacks (not the cleave). The kernel has no hydra crit or
Pet Damage, so neither has these. Fixtures re-frozen (model_fix / incoming), 1626 of 2760 changed.

## Necromancer: Part B (2026-12-08)

Intelligence hero (own model heal). Health readers: Dark Bargain I0OL (CDR + 0.05 + 0.01 x missing% / 2 at the cast)
and Blood Sacrifice I057 (while life > 25%, each damage instance of the player: +0.5% max HP, x 1.25 Magical, and the
necro takes it from negm_0344). Self-damage (Corpse Explosion / Teeth 8% of current health, Blood Sacrifice) runs
taken_event like the DK spell cost. Heals (own Healing Type): Transfusion globe 15% max HP, Teeth 4% max HP per dummy,
Blood Reaper per Grim Scythe passive 10 + 10 x rank + 1% max HP + 3% max mana and Blood_Reaper_Magical every 1.00 s
(3% of the hero's magical damage, when hurt). The hero's damage takes a direct path (per dummy armour kind, pool,
Mallet, per-damage procs) when a build has a layer item, pool / Voodoo, penetration, Fire Orb, Sulfuras, Voidseeker,
Iron Cleaver or Blood Violence; otherwise the compiled Part-A arithmetic (INC_OFF replays all fixtures). Map fixes:
penetration only on attacks (auto MAGIC, Teeth PIERCE with NextDamageIsAttack, the Executor echo MAGIC); Fire Orb
20 + 0.35 INT + Potency per dummy; Sulfuras INT + Potency Magical with spell crit and the pool, the echo ENHANCED;
Blood Reaper x 0.88 and Blood Sacrifice on item damage too; the Corpse Explosion passive on any non-DISEASE damage of the
player (items included). Skeletons are summons (no item penetration, no pool, Mallet x 0.5); Dinokeeper / Swimsuit go
through the skeleton damage (Potency, Pet Damage, summon crit on attacks). Hourglass Q: Grim Scythe A0I6.

## Paladin: Part B (2026-12-08)

Strength hero (the model heal from an ally), H000 health 300 + 15 STR + item Health, armour 0.1 AGI + items. No class
effect reads the Paladin's health or the incoming hits; health matters only for the layer's items. Own heals: the
Crusader Strike hit 20 + 40 x rank + 4% max HP, Righteousness I0OT on Righteous Fury 25 + 7% max HP + 7% max mana.
Map fix independent of the layer: Infusion of Light I0ND (Healing Func014: a heal of the Paladin on a hero, 3% x Luck)
cuts every Strength ability's remaining cooldown by 20% of its base (expected value, at those two heals). The direct path
(same triggers as the other classes) scores per dummy; spells and the Paladin's code damage are ATTACK_TYPE_NORMAL (no
item penetration), the auto attack takes it; Fire Orb 20 + 0.35 STR + Potency per dummy, Sulfuras STR + Potency Magical
with spell crit and the pool, the echo ENHANCED; Divine Toll's weighted hammer gets Potency per instance. Hourglass Q:
Crusader Strike A0GE. INC_OFF replays all Part-A fixtures.

## Priest: Part B (2026-12-08)

Intelligence hero (own model heal), O009 health 230 + 15 STR + item Health, armour 0.1 AGI + items. Health reader:
Insanity I0PU (PreDamage_Increase Func020Func008: Magical Type x 1.15, x 1.30 while life% < 40; OnDamage_Heroes
stores 15% of the priest's Magical Type damage, the 1.00 s periodic deals it, at most 75% max HP, from negm_0344 to the
priest: a damage instance taken). Own heals (user decisions 2026-12-08): Renew on the priest (Renew_Instant on a
refresh 100 + 50 x rank + 0.6 INT + 5% max HP; Renew_Periodic ticks 20 + 10 x rank + 0.25 INT + 1.5% max HP every 1 s,
Holy 1 / (1.10 + 0.007 x Mastery), from one period after the first Renew; I0SF x (1 + 0.35 missing)), Radiance (allies
within 250 of the point: the priest by the dummies), the Discipline Naaru's Resonate heal (the lowest ally hero in 600:
the priest). The Naaru (o01O / o01P, 100 HP) is in Summons_Group: Dinokeeper / Swimsuit through it. Direct path
(same triggers as the other classes plus Insanity; no ESC timeline cache there, mode 1 = the fight): spells are
ATTACK_TYPE_NORMAL (no item penetration), Fire Orb 20 + 0.35 INT + Potency per dummy, Sulfuras INT + Potency Magical
with spell crit and the pool, the echo ENHANCED, Hellfire without penetration, Empyreal Blaze B007 an additive
DamageIncrease entry. Hourglass Q: Renew A0NC. INC_OFF replays all 2780 Part-A fixtures; 1727 changed (664 incoming,
1063 model_fix), 143 direct-path cases kept their DPS bit for bit (sources re-frozen for the summation order).

## Shaman: Part B (2026-12-14)

Intelligence hero (own model heal), O000 health 230 + 15 STR + item Health, armour 0.1 AGI + items (O000 udef unset: 0).
Class reader of the incoming hits: Lightning Shield (PreDamage_Enemies Func018: an attack against the shaman with B00O
and LightningShield_Timer done starts the 0.75 s timer, a charge hits the attacker, Magical, before evasion; user
decision 2026-12-14), so every build runs the direct path; INC_OFF replays all 2760 Part-A fixtures. Health reader:
Ancestral Touch I0EB (the shaman's heals + ((100 - life%) / 5)%). Feral Spirits and the totem are in Summons_Group
(user decision 2026-12-14): Dinokeeper while one is up, Swimsuit on spirit attacks and the Dinokeeper hit; summon damage
without Potency, penetration or pool entries except Elemental Fusion, Mallet x 0.5. Direct path: chains start at dummy 0;
item penetration and Iron Cleaver on the auto attack only, Voidseeker on Magical Type; Fire Orb 20 + 0.35 INT + Potency
per dummy with Glass Cannon and the pool, Sulfuras INT + Potency Magical with spell crit and the pool, the echo ENHANCED;
Elemental Fusion B08O is the DamageIncrease entry + 0.25 (PreDamage_Increase Func029Func020; was x 1.25); Thunderstorm
procs on every non-DISEASE damage of the player (hero, spirits, totem), itself DISEASE. Hourglass Q: Chain Lightning
A037. Fixtures: 929 incoming, 1368 model_fix, 463 bit-equal (234 with sources re-frozen).

## Warrior: Part B (2026-12-18)

Every build runs the direct path; INC_OFF replays all 2400 Part-A fixtures. Health readers (`inc_init(cls_hp=1)`):
Enraged Regeneration's damage (0.10, x 1.5 below 40% health, x 1.5 with Berserker Rage) and its regeneration while
Enraged (0.75% max HP/s, same amps; Titan's Breastplate disables it, Cursed Skull turns it into damage), Bloodthirst's
heal (60 - 20 + 0.5 DCS + 8% missing HP). Hit readers: Enraged Regeneration procs 6% x Luck on every damage instance the
warrior takes (PreDamage_Enemies, the `1==1` block, not attack-only), Bladestorm I07G takes 0.20 s off Whirlwind's
remaining cooldown per attack against the warrior. Berserker Rage I08M: every 1 s while at >= 10% health the warrior
takes 5 + 5 x level magic damage (a damage event: it can proc Enrage). Thirst for Battle I0HI: lifesteal + 0.08 and
+ (5 + 2% max HP) per attack (AfterDamage_Global). Demoralizing Shout's cripple B07G (5 s) counts for Voodoo.
Fixtures: 1748 incoming, 652 model_fix, 0 bit-equal.

## Rogue: Part B (2026-12-23)

Every build runs the direct path; INC_OFF replays all 1600 Part-A fixtures. Evasion: Stealth A007 is always learned,
PreDamage_Reduce multiplies the Rogue's hit chance by 0.70 (`cls_hit`), on top of the items. Hit reader: Vanish I0QG
(PreDamage_Reduce, an evaded attack): Stealth's cooldown ends and 10% max mana, Vanish_ResetTimer 4 s; the expected
evasions of the dummy attacks are gathered until one whole evade (Part A: a 30% accumulator every 0.2 s). No health
reader (the Vanish and Hidden Blades heals do not change damage). Voodoo Doll counts Vendetta's B04N on the Rogue's
target. Direct path: Fan of Knives, Hidden Blades and the splashes hit every dummy on its own; item penetration and
Iron Cleaver on attacks only, Voidseeker on Magical Type; Coup de Grace, the Vendetta release and the Sulfuras echo
are damage instances for the item procs. Hourglass Q: Shadowstep A04G. Fixtures: 428 incoming, 401 model_fix, 771
bit-equal (54 with sources re-frozen).

## Siren: Part B (2026-12-23)

Every build runs the direct path; INC_OFF replays all 2400 Part-A fixtures. Agility hero (model heal from an ally), N03T
health 230 + 15 STR + item Health, armour 0.1 AGI + items (udef unset). No class effect reads the hero's health or the
incoming hits; health matters for the layer's items only. Own heals: Song of the Siren every second 20 + 0.3 INT + 0.2
AGI (the image's copy x 0.5 x Reflection_Bonus), Seagrace Liquid Arrows 60% of the damage (the Siren taken as the
lowest unit); Healing Waters I0OY + 5% + 2% of the current mana Healing Power. Stone Gaze freezes the dummies 1.5 s
(Gorgon 2.5 s): their attacks wait, Ice Cleaver's 6% per freeze. Icy Quiver reads any Chill (Frost Orb, Ice Nova,
Coldspine) and its own Chills run Ice Cleaver. Voodoo Doll counts Chill, Snake Bite B06F and the freeze B011. Summons
(elementals, the image) are in Summons_Group: Dinokeeper through the one with the most max life (an image attack
brings the Siren's pierce hit), Swimsuit on their attacks; Mallet x 0.5; DamageIncrease entries that the map reads from
the OWNER count for them: Giantsbane, Crimson Fury / Immortal Gladiator's Mask at <= 40% health. The image's Siren hit
is an attack: every on-attack item effect runs on it. Longbow: both her attacks (ranged / code). Hourglass Q: Tidal
Shot A0ER. Scepter of Azshara's - 10% damage taken is not modelled (the hits have no reduction). Fixtures: 276 incoming,
644 model_fix, 1480 bit-equal.

## Tidewarrior: Part B (2026-12-23)

`farm/hybrid/tidewarrior_cl.py`. Kraken's Lair: every dummy attack on the hero (before evasion) rolls 10 + 0.5 x armour %
for a tentacle n02L at the attacker: 6 s, 7 + 1d1 + R2I(0.15 DCS) every 1.25 s (first after 0.25 s, assumption), its bash
stuns 0.5 s, which Ocean Pressure reads (x 1.30) as an expected share; the short stun does not delay the dummy's attacks.
Tail Slam's 1.5 s stun does. Wrath of Azshara: Attack_Increase + 0.40 and 12% lifesteal at <= 40% health. Ocean Shield:
each hit costs 1 + 1.5% of the damage in mana above 20% mana (it lowers DPS). Coral Trident heals on every attack. Ocean
Pressure x 1.10 also from Chill. No class evasion. Hourglass Q: Tidal Strike A0BT. Dinokeeper: a murloc strikes, with
Octopus, Angler and Coastal Swing. Fixtures: 415 incoming, 448 model_fix, 737 bit-equal.

## Tinker: Part B (2026-12-23)

`farm/hybrid/tinker_cl.py`. No class effect of an incoming hit and no class evasion (the armour stacks of Reinforce A0N2
change nothing here). Ion Grenade's 1.5 s stun holds the dummies' attacks. Heals of the Tinker: Reinforce_Periodic (4 x, 25 +
0.3 STR + 5% max mana, Exosuit x 1.12) and Field Repair (2% max health per dead goblin / sentry), only with a reader of
health. Ancient Voodoo Doll counts Ionized, Napalm, the stuns. Master Engineer rolls on every non-DISEASE damage of the
player, item damage and the Sulfuras echo included; Napalm, Wrist Launcher and Overclocking on the echo and the Deathblade's
stab. Master Gambler raises the Luck of the item procs too (s->lm). Hourglass Q: Homing Missiles A02T. Dinokeeper: a goblin,
else a sentry with its procs. The nanobots (A0BZ) run no item effect.

## Warlock: Part B (2026-12-23)

`farm/hybrid/warlock_cl.py`. No class evasion and no class effect of an incoming hit. The health layer is on whenever a policy
uses Life Tap (400 damage from negm: a damage-taken event for the items that read one), so health regeneration, Blood Violence and the item
heals pay for it. Heals of the Warlock (Healing Type): Demonwrath 0.6 x (200 + INT), Backdraft 12 + 0.25 DCS + 1.5% max
health per own attack (the auto attack, Chaos Bolt, the Sulfuras echo, the Deathblade's stab), Siphon Life (18 + 8% max
health) / 4 per tick. Chaos Bolt is a code attack: item procs, Longbow, Dinokeeper, echo. Agony, Backdraft and Havoc (magic
attack type) run on the echo; Agony and Backdraft on the stab. Affliction's flat bonus is on item and demon damage as well.
Ancient Voodoo Doll counts Haunt, Agony, Immolate, Chill. Hourglass Q: Haunt A0QW. Dinokeeper: a Felguard, else an imp, with
Agony, Backdraft and Demon Rage.

## Windmaster: Part B (2026-12-23)

`farm/hybrid/windmaster_cl.py`. Storm Cloud B010: hit chance 0 for 0.6 s after the cast. An evaded attack (Storm Cloud, item
evasion) starts Wind Shift again (I09N) and with Wintergrasp (I03S) heals 25 + 0.65 AGI + 1.4 STR (Healing Type) and restores
5% of max mana; the incoming hits run whenever one of the two talents is taken. Wintergrasp: + 10% lifesteal, x 1.5 on a
chilled target. Mistral's - 8% and Storm Cloud's passive - 15% damage taken are not modelled (a hit is always 5% of max
health). Chilling Winds: a chilled dummy freezes for 1.5 s (it does not attack) instead of a new Chill. Code attacks with
every item effect: Skyslash (Upheaval, Combat), Piercing Gust, Hurricane; the Longbow only on them (melee hero). The echo and
the stab take Skyslash, Charged Blade, Gathering Storm and Combat's Cyclone; Upheaval's rolls run on every damage, item
damage included. Ancient Voodoo Doll counts Chill and Shredding Wind. Hourglass Q: Skyslash A0KT. No summons (the Illusions
and the Tornado are not in Summons_Group).

## Witch Doctor: Part B (2026-12-23)

`farm/hybrid/witch_doctor_cl.py`. No class evasion modelled (Horrify is ignored) and no class effect of an incoming hit; no
heals of the class (Healing Mantra, Voodoo Ward's Mend are not used). Spiritual Touch: + 12% healing received, + 20% above
75% mana. Hex counts the items' debuffs too (Chill, Curse, the faerie fires of Apocalypse); Hex and Grasp stand in the
DamageIncrease pool of every damage, item damage included. Every non-DISEASE damage of the player (items, the echo, the
summons) rolls the Poison Ward and shortens Poison Dart. Poison Dart is a code attack with every item effect of an attack,
without the per-damage procs (DISEASE) and without item penetration. Dinokeeper: the Soul, else a Spider, a Cobra, n01F.
Hourglass Q: Plague Toad A0PK. Mark of the Wild: Spiders get 100 mana, the units without mana + 7 crit. Skyfeather's mana for
the Spiders is not modelled.

## Map audit of every GPU class (2026-12-23)

All 16 GPU classes of that day (Tidewarrior, Tinker, Warlock, Windmaster and Witch Doctor were built on it later); INC_OFF=1 (the Part-A replay) is unchanged bit for bit. **Where a class section above or below says
otherwise, this section is right.** Checked against maps/patched/war3map.j.

- **Attacks have no damage type.** An auto attack has udg_DamageEventType 0, a code attack without NextDamageType 1
  (TYPE_CODE), Physical is 3, Magical 5; nothing sets the type later (only Skull Split turns its attack into Physical).
  So PhysicalType_Bonus / MagicalType_Bonus (Glyph of Unsealed Power, Iron Cleaver, Gorehowl, Sulfuron Gloves,
  hemotoxin, Insanity, Mastery of the magic types, ...), the 3 armour of Iron Cleaver and Apocalypse's Faerie Fire do
  not reach auto attacks, Teeth, the Executor's second hit, the DH glaive and Chaos Eye Beam, Tigereye / the FB strike,
  Split Shot, the Razor Claws shares. Glass Cannon does (it multiplies every type but ENHANCED / UNIVERSAL). Warrior,
  Rogue and Siren had this already.
- **Attack_Increase** (one additive factor, every IsDamageAttack: autos and code attacks): I0BB + 0.10, ratc + 0.08,
  I052 Aruzal + 0.18 (target <= 25% health; it was an execute on all damage), sbok + 0.15 (standing target), I0NP
  + 0.12 x mana share, plus the class entries (`atk_inc`).
- **Rexxar's Hunting Guise I04A** gives the hero nothing: the aura A0EX targets non-heroes. The item reader had given
  every hero + 40% auto attack damage.
- **On-attack items on code attacks** (`inc_code`, `inc_code_flush`): Fire Orb I07O, Frost Orb, Ice Cleaver, attack
  mana, on-attack heals, Sulfuras splash and echo, Seraph's self damage, Frenzy. The echo is an IsDamageAttack: it runs
  the item effects too, but never echoes again (Sulfuras_Boo); 1.0 x DCS, ENHANCED.
- **Predaplant Thorn I05W**: Potency x 2 on every attack, code attacks and summons included.
- **Tiger's Visage schl**: hero DamageIncrease + 0.5 x Pet Damage (items and ESC points). **Skyfeather Gloves** up to
  + 10% Pet Damage by mana; **Dinokeeper's Axe I04Q** + 1% per attack, at most 25%.
- **Summons** (`inc_summon_dmg`; DK, Druid, Shaman, Mage, Hunter, Necromancer, Siren, Priest's Naaru): Potency,
  x (1 + Pet Damage), pool (Mark of the Wild + 0.18, Rexxar + 0.50 on attacks, Giantsbane, I024 / arsc at <= 40% hero
  health), Glass Cannon, crit 0 + Beastfury 25 + Mark of the Wild 7, x (2 + 0.20 Thorn), attack speed Packleader's
  + 25%, Huntmaster's + 15%; no item penetration.
- **Hydra cleave / Burning Fury**: 20% of the damage dealt, ENHANCED (no armour of its own).
- **Glass Cannon and Potency** on untyped damage (Marksmanship, Pyroblast, DH untyped, Plaguebearer, splashes).
- **ESC points**: Health + 30 max health, Healing + 1% Healing Power, Pet Damage + 1% now reach the sheets.
- **"+N Health per second"** is no longer read as max health (`class_cl.health_lines`).

- **The class's own on-attack effects** (PreDamage_Heroes / OnDamage_Heroes run on every IsDamageAttack; hook
  `cls_on_code`, called by `inc_code_flush` before the item effects). For the Sulfuras echo and the Sinister Deathblade's
  stab in every class; for the class's own code attacks where the class code did not do it: Berserker axes (Venomous Axes,
  Surge of Toxins, Way of the Snake, Blood Fury's self-damage), Feral Druid shares (Fresh Meat, Strength of the Wild,
  Rake, Feral Frenzy), Hunter Split Shot / piercing Multi-Shot crits (Marksmanship, Lock and Load, the pet's speed).
  Others: Death Knight Razorice, Demon Hunter Immolation Aura / Seething Power / fury, Dragon Sentinel Burnout and Drake
  Sword, Monk Celestial attacks, Necromancer Grim Scythe, Paladin Zeal / Righteous Fury / Crusade, Rogue Combat Potency and
  Coup de Grace, Shaman Lesser Chain Lightning and Spirit Call, Siren Liquid Arrows / Snake Bite / bow, Tidewarrior, Tinker,
  Warlock, Windmaster, Warrior cleave and Enrage. Mage, Priest, the caster Druid and the Witch Doctor have none. The echo is ENHANCED: it never crits, so nothing
  that needs a critical strike (Silent Messenger, Magic Shiv x 2) comes from it.
- **Iron Cleaver**'s 3 armour skips attacks in Warrior, Rogue and Siren too.
- **Beastfury I0OH** is in the glyph pools of Death Knight, Druid, Mage, Shaman (Restoration, Enhancement), Hunter, Necromancer, Siren, Tidewarrior, Tinker,
  Warlock and Witch Doctor (`farm/top.py` GLYPH_INCLUDE, user decision 2026-12-23).

Not modelled: the list at the end of this file.

## Open item gaps found 2026-12-04 (all classes)

Item effects that no class kernel modelled (stats only), all done for the incoming-layer classes since: Progenitor
Mallet I0HH, Saberclaws I06K, Dinokeeper's Warmace I0P2, Shugi's Swimsuit I0FF, Apocalypse I07U, Glyph of Blood
Violence I0H6 (see the sections above). Mage, Necromancer, Paladin, Priest and Shaman get them with their Part B.

## Armour by damage type (2026-12-23, all classes)

The engine reduces only DAMAGE_TYPE_NORMAL by the armour value; every other type ignores it. The map agrees: its combat
text legend says Spell Damage "ignores enemy Armor amount", the tooltip of Havoc says the same, and PreDamage_Increase
Func041 multiplies DAMAGE_TYPE_DISEASE (Attrition) by the armour itself because the engine does not.

| Damage type | Armour | Where |
|---|---|---|
| NORMAL | yes, with penetration | attacks, almost every ability, Fire Orb, Saberclaws, Longbow, Regalia, Ice Cleaver, Sunstrider, Dragonscale, the Swarm aura |
| DISEASE | yes, the plain armour (the trigger), no penetration | Blood Violence, Sigil of Al'ar, Scourgelord, Deathblade, the Swarm proc, Plaguebearer, Burnout, Pyroblast, Corpse Explosion, Poison Dart |
| ENHANCED | no (it copies damage that already lost armour, except the echo: 1.0 x DCS) | Sulfuras echo, Whirlwind cleave, Coastal Swing, hydra cleave, Havoc, Demon Rage, Vendetta, Coup de Grace |
| MAGIC | no; Potency, the pool and Glass Cannon still apply | Black Raven, Shield of Death, Chaos Shard, evade damage (I07C, I0BM), Noxious Venom, Toxic Bite |
| native Spiked Carapace / Thorns Aura | no | ability damage types other than NORMAL |

Kernels: `INC_ENH(armour)` for ENHANCED, `item_magic` for the items' MAGIC damage. INC_OFF keeps the frozen Part A model.
I0BM's 50 damage has no NextDamageType: untyped (it was Magical).

## Item effects (2026-12-23, all classes)

The audit of 2026-12-23 found about 90 pool items whose stats were counted and whose effect was not. They are in
`incoming_cl.py` now (INC_BITS3 / INC_BITS4: one line per item with the map's numbers; `inc_sheet_ex`, `inc_dyn`, `inc_cast`,
`inc_x_attack`, `inc_periodic`, `inc_x_flush`), and in every kernel. A build without any of them is unchanged bit for bit.
Numbers are the map's (triggers, object data), not the tooltip's: Endurance Aura gives 12%, Stormpike 5 / 10 / 15% Haste.

- **Multipliers and auras**: Void Hunter, Unstable Energy Rod, Runic Gauntlets, War Drums, General's Warhelm, Witchcraft Relic,
  Soothing Harp, Jade Forest Sabatons, Staff of Dark Rituals, Belt of the Warchief, Cenarion Helm, Archdruid's Cowl, Progenitor
  Orb, Hand of Hatred (solo + 5%), Echo of the Night Forest, Soulcrown, Butterfly, Hammer of Twillight, Stormpike, Thorim's
  Hand, Windseeker, Jade Wolf Statue. Timed ones change the row's Haste, attack speed, Mastery, typed damage and Luck during
  the fight (`inc_dyn`, once per event); chances are expectations.
- **Armour of the target** (`inc_arm`): Dread Aura - 2 on every dummy (The Shadow Seal, Shroud of the Nathrezim: one aura), Claw of
  Soggoth - 5 and Phantom's Blade - 3 on the attacked dummy. Only NORMAL and DISEASE damage gain, summons too.
- **On attack**: Emerald Sword, Cinderblade, Eredar's Grasp, Aruthar's Warblade, Viper, Band of Flame, Claw of N'zoth, Armageddon's
  Blade, Sunfire Sword, Windcutter, The White Ram, Darkflayer, on every IsDamageAttack; the native orbs (Stormforged Axe,
  Tidebringer, Arcane Reaper) and bashes (Bonecrackers, Mechanical Mace, Lightbringer, Ogre Warclub) on real attacks only.
- **On cast**: Faerie Charm, Skull of Ravius, Staff of the Magister, both Witchwood Swords, both Raging Core Pendants, Darkflayer
  Skull, Soulchain Talisman, Eye of Discord, Skyfeather Crown, Serpent Staff, The Hive Ring, the Thunder of I08T. What a button is
  for the map (Q, cast on an enemy, damage type, base cooldown) is in `SPELLS`, read off CDR_Cast_And_Spell_Types and w3a.
- **On their own**: Arcane Ring, Vane's Fate, Deranged Cannon, Silver Bow, the immolation A0KH of four items (one ability: it does
  not stack), Radiation Gauntlets.
- **Stores and cooldowns**: Sanguine Gaze, Dinokeeper's Rod, Mok'Nathal Vestment, Dragonscale Leggings, Colossal Sledgehammer,
  Convergence of Fates, Temporal Manipulator, Vial of Arcpower, Frostwolf Insignia, Beads of Madness, Ocean Chestplate, Robes of
  Azshara.
- **Class items**: Priest I0SE, I0SG, I0SH, I0SI; Feral Druid I0RX.
- **Glyph of Thunder I0H5** in every class (17 kernels had it as "no effect"): 18% x Luck, untyped with armour. Priest and Mage had
  it as Magical Type with spell crit and without Luck.
- **Forbidden Seal**: every seal gives the fourth talent (HasForbiddenSeal), like the Mind Amplifier.

Map anomalies, done as on the map: Thorim's Hand multiplies (10 + 20% of all stats) by 40% of Attack Damage for the Intelligence
hero and adds it for the other two (PreDamage_Dummies n06E); Mok'Nathal Vestment looks for summons of the attacker's owner, so the
hero always strikes itself; Scepter of Tides I07S has no trigger at all: only its stats count; Glyph of Thunder with Amplifying
Bracers (Physical) gets the type without the x 1.5.

ASSUMPTIONS: the dummies have mana (Arcane Reaper); the - 5 / - 3 armour debuffs of attacks are always up on dummy 0; Runic
Gauntlets and Skyfeather Crown are bound to one spell for the whole fight (`SPELLS`, B); Vial of Arcpower is used as soon as the Q
cools down; the Feral Druid enters its form as the fight begins (I0RX: 10 s); one instance of Dinokeeper's Rod adds at most the
hero's DCS; an armour debuff over a mixture of armour states (Apocalypse) acts on the mean factor.

Ledger names (`EX_SOURCES`): attack procs, casts, periodic, stores, extra attacks, helpers, hits without procs.

## Use buttons, second audit, glyphs (2026-12-24, all classes)

The rest of the "Not modelled" list of 2026-12-23 and what a second audit of the pool found (INC_BITS5 in `incoming_cl.py`,
`inc_use`, `inc_dcs_want`, `inc_start`). A build without any of it is unchanged bit for bit.

- **Use buttons**: pressed as soon as they are ready, from 0 s on, without a cast time (ASSUMPTION).
  - Damage: Trident of Atal'ai and Drough's Scimitar (one ability: 300 spell damage to every dummy), Frozen Crystal (200 / 100),
    Stormwarden's Vigil (30% of the current mana, stun 3 s), Sheep Stick (3 + 3 x 40% x Luck sheep of 200).
  - Summons: Scepter of Azjol-Nerub (48 every 1.2 s), Shugi Staff (4 x 32 every 1.4 s, cleave 30%), Manual of Dark Arts and
    I0DR (55 every 1.35 s + Feedback 3), Nether Orb (64 every 1.6 s). They have Potency, Pet Damage, the summon items (speed,
    crit, Mark of the Wild, Rexxar, War Drums), the target's armour. The attack intervals the map does not override are the
    game's own (UnitWeapons.slk: nfel 1.35, nvdw 1.6).
  - Attack damage: Northsea Anchor x 1.5 (8 of 20 s), Pirate Hat + 20% of base + attribute damage (10 of 35 s), Armlets of
    Harren + 15 and 20% lifesteal (15 s). Bloodhowl: halves the health, 8 of 20 s + 10% Haste, attacks and Physical + 1% per 40
    health lost. Mechanical Mace: + 25% attack speed on the hero itself for good.
  - Mana: Sorceress Power Staff, Eredar Skull, Heart of Darkness: + 200 when there is room for it.
- **Second audit**: Maelstrom's Fury, Infinity Breaker, Orb of Unstable Magic, Earthshaper, Staff of Kil'jaeden, Blackwater
  Cutlass, Tome of Supreme Power, Band of Malygos, Belt of Ulduar, Gorehowl, Dragonslayer (+ 50 attack damage), Tol'vir Belt
  of Life. Earthshaper as in the triggers: a cast that ends the wait leaves 4 s - the excess over the timer it restarts.
- **A spell on a friendly hero** goes on the hero itself in solo (`SPELLS`, flag S: Lifebinder, Renewing Mist, Transfusion, Renew,
  Lightning Shield, Serpentine Fury): Springheaven Wand, Cleric Rod, the + 2 Potency of Staff of Dark Rituals.
- **Healing, mana, defence**: Glyph of Renewal and I08T, 10% of the damage back (Shroud of the Nathrezim, Blood Knight's
  Greatsword), Lightbringer's sprites, Runesword, Moonglade Crown, Emerald Keeper, Tol'vir Gloves, Greatstaff of Elune, Gurubashi
  Warcrown, Orb of Light; Eye of Discord's 40% weaker blows, Beads of Madness 15% more attacks. They change damage only through
  mana, health thresholds, Bloodlord's Regalia or attack speed.
- **Glyphs**: Arc Striking I0EN in every class (each attack: the Q - 0.25 s - 8% of the rest; Q casts refund 40% of the cost; x 1.4
  with Maelstrom's Fury, x 1.4 under the Q charge of Runic Gauntlets); Hellfire I0H3 in the 19 classes that had it as "no effect";
  Renewal I0H4 and Class Mastery I0HB, both in the search pool since 2026-12-24 (user decision).
- **Class stuns** for Colossal Sledgehammer in every class that has them (`inc_stunned`): Blazing Shield, Obsidian Worldbreaker,
  Blessed Hammer, Hellscream, Zap, Mind Spike, Niuzao's Power Strike, Cheap Shot, Starfire on a rooted target; Darkspear Vestment
  I0U3 and Cenarion Guardian's Stave I0UZ also hold the dummies.
- **Scenarios**: `FARM_SCENARIO=boss`, `moving` or both (`tools/run_opencl.py --scenario`): Dragonslayer x 1.15, Stone of Jordan
  + 25%, Gladiator's Warmace + 13% against a boss; Motion-powered Enhancer Cape x 1.12 while moving. Off by default: the training
  dummies are no bosses and the hero stands. Other boss rules of the map (e.g. Soulstealer x 0.35) are not switched.

Fixed on the way: the timed buffs of 2026-12-23 worked on the sheet before the class's last additions (Primalist Ring, Tiger's
Visage and class bonuses fell out of builds with such a buff); a stun of 3 s and more pushed a dummy's next attack off the grid of
the hit stream and it never attacked again.

## Last audit: every class, spec, talent, item (2026-12-24)

Every pool item with an effect line, every talent of every spec outside its pool, and the strongest builds of all 59 specs (a
climb over items, talents, glyphs and points) were read against the triggers. Fixed:

- **0.2 s timers** (`inc_lock`): Darkflayer, Dinokeeper's Warmace and the Berserker's Axe Mastery fired once per event instead of
  once per 0.2 s; builds that hit very often were up to 40% too strong.
- **Paladin**: Blessed Hammer stuns only with the talent Judgement (it did for everyone for one day).
- **Priest**: the talent Dark Evangelism (8% x Luck per heal on the hero: Mind Spike + 10%, at most 10 charges).
- **Hit stream**: Sand Aura (Tol'vir Desert Ring) 15% and Frost Aura (Frostguard) 18% fewer enemy attacks, the Curse of Oblivion's
  Edge (2.5 s of misses).
- **Healing**: Queen's Scepter, Living Wand, Robes of the Lifebinder, Blood Mage Orb (a Blood Globe per Q, taken at once; the
  Necromancer's globes with their own effects), Witchwood Staff.

Seen and left as on the map (user decision 2026-12-24): Thorim's Hand for the Intelligence heroes multiplies where the tooltip adds: 10000+ DPS in a full
build. Sanguine Gaze drops the damage above 6000; the kernel keeps it (under 1%).

The kind of a hero is a constant of the class (`CLS_INT_HERO`, `CLS_AGI_HERO`; fixed 2026-12-25). It was read off the stats
(primary value == Intelligence value), so a Strength or Agility hero whose Intelligence happened to equal the primary got the Intelligence
version of Thorim's Hand (a Paladin with Harness of Beyond came out at 13 900 DPS; the best right build has 6 626) and the mana of Class Mastery. One-slot tables are the same.

## Hero level (2026-12-25, all classes)

- The level is a setting (`FARM_LEVEL`, default 15). Attributes: `level_stats(level)` of every kernel module; everything else through the
  build options `-DLEVEL`, `-DCLS_LVL_HP` (`class_cl.level_opts`).
- Per level-up the map also adds (R00D, R009, R00B/R00G/R00C/R00A; missing here before): +2 attack damage, +10 max mana, and health:
  Strength +10, Intelligence +25, ranged Agility +35, melee Agility +50. At level 15: +28 damage, +140 mana, +140 / 350 / 490 / 700 health.
- Level terms that were constants: Fortitude 4 + 2 x level, Monk's Fists cap 50 x level and spell cost 13 + level mana (was 12), Berserker's
  Blood Craze +15 / 30 / 45 at levels 1-5 / 6-10 / 11+ (was 30 at 15), Feral Bear Form health 180 + 20 x level, Dragon Sentinel's Burning Heart,
  Death Knight and Necromancer stacks 25 x level, Nightborne Pendant I003 +2 Mastery a level, Clover Necklace I095 5% + 1% Luck a level.
- ASSUMPTION: every ability of the class is learned, at rank 1, at every level.
- Arcpower Stone: every code stacks in full with another one, +25 primary (the wearer's) and +30 of its own attribute a copy.

## Not modelled (2026-12-24)

- By the map they give the wearer nothing in solo: Tribal Feather Crown I0VC (another healed hero), the button of Sarthas
  I0HU (allies only), I07F's discharge (casts of other heroes), Berserker I0U4 (kills), Shaman I0QO (Chain Heal is not cast).
- Healing, armour and invulnerability buttons, the freeze of Cap of the Frozen Tundra (needs mitigated damage), taunts, trophies on kills, the 3 health per second of Pirate Hat.
- Glyphs outside the search pool other than Renewal and Class Mastery (Bloodthirst, Commandership, Trepidation, Devotion).
- Siren's Viper Sting stun: the dummies stay above 50% mana.
