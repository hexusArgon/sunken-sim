"""Incoming-hit effects of the kernels against hand-computed values of the map formulas.

    python3.11 -m unittest farm.hybrid.test_incoming

Model (docs/defense-model.md): N dummies, dummy j attacks at 0.2 * (j % 5 + 1) + k s (k = 0, 1, ...) while
< 30 s, dummies j < round(N * 122 / 176) melee; a hit is 5% of max HP. Bare Berserker targets have armor 15:
the armor factor is 1 - 0.6 / 1.6 = 0.625.
"""

from __future__ import annotations

import unittest

import numpy as np

ARMOR = 1.0 - (15.0 * 0.04) / (1.0 + 0.04 * 15.0)


def hits(targets: int, melee_only: bool = False) -> int:
    melee = (2 * targets * 122 + 176) // 352
    total = 0
    for j in range(targets):
        if melee_only and j >= melee:
            continue
        t = 0.2 * (j % 5 + 1)
        while t < 30.0 - 1e-9:
            total += 1
            t += 1.0
    return total


def _same_host_reading(cases: list) -> list:
    """Frozen Part-A fights without the items whose tooltip is read differently since 2026-12-23 (not a kernel change:
    "+ N Health per second" is not max health, Rexxar's Hunting Guise gives the hero no auto attack damage)."""
    import re

    from sunken_sim import library

    changed = {i.rawcode for i in library.load_items() if re.search(r"\+\d+ (?:Maximum )?(?:Health|HP) per", i.tip or "", re.I)}
    changed |= {"I04A", "I003", "I095", *library.ARCPOWER, *library.SHOP_FORMS}  # stats by level, + 30 secondary, not in the pools
    return [c for c in cases if not set(c["items"]) & changed]


class BerserkerIncoming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import berserker_cl as BC, class_cl as C

        space, items = C.full_space("berserker", "Berserker", BC.TALENT_NAMES)
        cls.engines = {t: BC.BerserkerCL(space, items, R.source_map(items), t, None, "headhunter") for t in (5, 1, 7)}

    def per(self, rep, name):
        return rep["sources"].get(name, 0.0)

    def test_hit_counts(self) -> None:
        self.assertEqual((hits(5), hits(5, True), hits(1), hits(1, True), hits(7, True)), (149, 90, 30, 30, 149))

    def test_spiked_carapace(self) -> None:
        for t in (5, 1, 7):
            rep = self.engines[t].report(("stre",))
            want = hits(t, True) * 0.10 * 0.05 * rep["stats"]["hp"]  # native ability damage: no armour
            self.assertAlmostEqual(self.per(rep, "Отражение урона"), want, places=6, msg=t)

    def test_spiked_and_thorns_stack(self) -> None:
        rep = self.engines[5].report(("I0BC", "I0JK"))
        self.assertAlmostEqual(self.per(rep, "Отражение урона"), hits(5, True) * 0.20 * 0.05 * rep["stats"]["hp"], places=6)

    def test_same_ability_does_not_stack(self) -> None:
        rep = self.engines[5].report(("I0BC", "stre"))
        self.assertAlmostEqual(self.per(rep, "Отражение урона"), hits(5, True) * 0.10 * 0.05 * rep["stats"]["hp"], places=6)

    def test_evasion_scales_landed_hits(self) -> None:
        rep = self.engines[5].report(("I0DL", "I0JK"))
        self.assertAlmostEqual(self.per(rep, "Отражение урона"), hits(5, True) * 0.82 * 0.10 * 0.05 * rep["stats"]["hp"], places=6)

    def test_sunstrider_all_attacks_magical(self) -> None:
        rep = self.engines[5].report(("I04M",))
        want = hits(5) * 0.15 * 0.05 * rep["stats"]["hp"] * ARMOR * (1.0 + rep["stats"]["magic_add"])
        self.assertAlmostEqual(self.per(rep, "Sunstrider Crown"), want, places=6)

    def test_shield_of_death(self) -> None:
        rep = self.engines[5].report(("I0B5",))
        want = hits(5) * 125.0 * 0.08 * (1.0 + rep["stats"]["luck"])  # MAGIC: no armour
        self.assertAlmostEqual(self.per(rep, "Shield of Death"), want, places=6)

    def test_nerubian_stun_reduces_hits(self) -> None:
        plain = self.engines[5].report(("I0BC",))
        stun = self.engines[5].report(("I0BC", "I06N"))
        ratio = self.per(stun, "Отражение урона") / stun["stats"]["hp"] / (self.per(plain, "Отражение урона") / plain["stats"]["hp"])
        self.assertLess(ratio, 1.0)
        self.assertGreater(ratio, 0.95)

    def test_bloodlord_stores_ally_healing(self) -> None:
        # the model heal (75% max HP every 3 s, Healing Type from an ally: 20% stored, +10% received from the
        # Regalia itself) at 3, 6, ..., 27 s; each burst right after it: 20% x stored x (1 + 0.06 x 15) per target
        rep = self.engines[5].report(("I05V",))
        hp = rep["stats"]["hp"]
        burst = 0.20 * (0.20 * 0.75 * hp * 1.10) * (1.0 + 0.06 * 15)
        self.assertAlmostEqual(self.per(rep, "Bloodlord's Regalia"), 9 * 5 * burst * ARMOR, places=6)

    def test_no_incoming_effects_no_new_sources(self) -> None:
        rep = self.engines[5].report(("I0BR",))
        for name in ("Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard"):
            self.assertNotIn(name, rep["sources"])


class DeathKnightIncoming(unittest.TestCase):
    """Death Knight: shared layer through the DK kernel and the DK healing (HP cost, Blood Strike, Blood Feast)."""

    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, death_knight_cl as DK

        space, items = C.full_space("death_knight", "DeathKnight", DK.TALENT_NAMES)
        src = R.source_map(items)
        cls.eng = {(spec, t): DK.DeathKnightCL(space, items, src, t, None, spec)
                   for spec in ("frost", "blood", "unholy") for t in (5, 1)}

    def src(self, rep, name):
        return rep["sources"].get(name, 0.0)

    def test_evasion_scales_reflects(self) -> None:
        # Cloak of Revan 18% evasion: reflects land on 82% of the attacks (its +7 stats move the frozen windows
        # of dummy 0 a little, hence the tolerance)
        for t in (5, 1):
            plain = self.eng["frost", t].report(("I0BC",))
            ev = self.eng["frost", t].report(("I0BC", "I0DL"))
            ratio = (self.src(ev, "Отражение урона") / ev["stats"]["hp"]) / (self.src(plain, "Отражение урона") / plain["stats"]["hp"])
            self.assertAlmostEqual(ratio, 0.82, delta=0.82 * 0.15 * 0.2, msg=t)

    def test_reflect_abilities_stack_once_each(self) -> None:
        one = self.eng["frost", 5].report(("I0BC",))
        same = self.eng["frost", 5].report(("I0BC", "stre"))
        both = self.eng["frost", 5].report(("I0BC", "I0JK"))
        # (each reflect instance also gets the Blood Plague flat on plagued dummies, hence 1% tolerance)
        r1 = self.src(one, "Отражение урона") / one["stats"]["hp"]
        self.assertAlmostEqual(self.src(same, "Отражение урона") / same["stats"]["hp"] / r1, 1.0, delta=0.01)
        self.assertAlmostEqual(self.src(both, "Отражение урона") / both["stats"]["hp"] / r1, 2.0, delta=0.02)

    def test_shield_of_death_on_every_attack(self) -> None:
        # 125 x 8% x Luck per attack started (before evasion); dummy 0 is the frozen target (+15%) at times
        rep = self.eng["blood", 5].report(("I0B5",))
        base = hits(5) * 125.0 * 0.08 * (1.0 + rep["stats"]["luck"])  # MAGIC: no armour
        got = self.src(rep, "Shield of Death")
        self.assertGreaterEqual(got, base * (1.0 - 1e-12))
        self.assertLessEqual(got, base * (1.0 + 0.15 * 30 / hits(5)))

    def test_bloodlord_stores_ally_and_blood_strike_heals(self) -> None:
        # Frost, no talents: the store per 3 s window = ally model heal (20%) + Blood Strike heals (100%,
        # 20 + 10% max HP, max HP +1 per Blood Strike), x 1.10 (the Regalia's own +10% received); the burst
        # after each model heal is 20% x stored x 1.9 to every dummy, +15% on dummy 0 while it is frozen.
        rep = self.eng["frost", 5].report(("I05V",))
        hp0 = rep["stats"]["hp"]
        acts = rep["actions"]
        total = 0.0
        for k in range(1, 10):
            t = 3.0 * k
            bonus_now = sum(1 for c, n in acts if n == "Blood Strike" and c <= t)
            stored = 0.20 * 0.75 * (hp0 + bonus_now) * 1.10
            for i, (c, n) in enumerate(acts):
                if n == "Blood Strike" and t - 3.0 < c <= t:
                    before = sum(1 for c2, n2 in acts[:i] if n2 == "Blood Strike")
                    stored += (20.0 + 0.10 * (hp0 + before)) * 1.10
            frozen = any(n == "Frost Strike" and c <= t <= c + 0.15 + 1.5 for c, n in acts)
            burst = 0.20 * stored * (1.0 + 0.06 * 15)
            total += burst * ARMOR * (4.0 + (1.15 if frozen else 1.0))
        # the hand formula leaves out the Blood Plague flat each burst instance gets on plagued dummies (< 0.5%)
        self.assertAlmostEqual(self.src(rep, "Bloodlord's Regalia") / total, 1.0, delta=0.005)

    def test_blood_feast_worms_and_blood_spec_feed_bloodlord(self) -> None:
        base = self.eng["frost", 5].report(("I05V",))
        feast = self.eng["frost", 5].report(("I05V",), talents=("I0CU",))
        worms = self.eng["frost", 5].report(("I05V",), talents=("I03W",))
        blood = self.eng["blood", 5].report(("I05V",))
        b = self.src(base, "Bloodlord's Regalia")
        self.assertGreater(self.src(feast, "Bloodlord's Regalia"), b * 1.05)
        self.assertGreater(self.src(worms, "Bloodlord's Regalia"), b)
        self.assertGreater(self.src(blood, "Bloodlord's Regalia"), b)
        # without Bloodlord's Regalia or health-dependent items healing does not change the fight
        bare = self.eng["frost", 5].report(())
        self.assertEqual(self.eng["frost", 5].report((), talents=("I0CU",))["dps"], bare["dps"])

    def test_hp_cost_feeds_health_items(self) -> None:
        # The Furnace: + missing% / 500 to the DamageIncrease pool; spells cost 10-15% of current health
        for spec in ("frost", "blood", "unholy"):
            bare = self.eng[spec, 5].report(())
            furn = self.eng[spec, 5].report(("I079",))
            self.assertGreater(furn["dps"], bare["dps"], spec)

    def test_presence_mana_from_hits(self) -> None:
        # Plasma-Core Belt +3 mana per attack against the hero: Frost / Unholy presence turn the mana into damage,
        # Blood has neither presence (its gain is the belt's stats only)
        gain = {}
        for spec in ("frost", "unholy", "blood"):
            gain[spec] = self.eng[spec, 5].report(("I0F2",))["dps"] - self.eng[spec, 5].report(())["dps"]
        self.assertGreater(gain["frost"], gain["blood"] + 1.0)
        self.assertGreater(gain["unholy"], gain["blood"] + 1.0)

    def test_armor_penetration_only_on_attacks(self) -> None:
        # ArmorDamage_Increase: item penetration only for attack types other than Spells (the hero's attacks);
        # the Shadow Orb (6) does not change Death Grip / Blood Strike / Frost Strike
        bare = self.eng["frost", 5].report(())
        orb = self.eng["frost", 5].report(("I0NT",))
        def per_cast(rep, spell):
            return rep["sources"][spell] / sum(1 for _c, n in rep["actions"] if n == spell)

        for spell in ("Death Grip", "Blood Strike"):
            ratio = per_cast(orb, spell) / per_cast(bare, spell)
            self.assertLess(ratio, 1.10, spell)  # +6 strength only; 6 armour less would be x1.34
        auto = (orb["sources"]["Автоатака"] / bare["sources"]["Автоатака"])
        self.assertGreater(auto, 1.25)

    def test_ice_cleaver_chills_and_freezes(self) -> None:
        # 3% max mana per chill, 6% per freeze (Frost Strike freezes dummy 0 on every cast)
        rep = self.eng["frost", 1].report(("lgdh",))
        fs = sum(1 for _c, n in rep["actions"] if n == "Frost Strike")
        mana = rep["stats"]["mana_max"]
        self.assertGreater(rep["sources"]["Ice Cleaver"], fs * 0.06 * mana * ARMOR * 0.9)

    def test_dk_no_incoming_effects_no_new_sources(self) -> None:
        rep = self.eng["unholy", 5].report(("I0BR",))
        for name in ("Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard", "Bloodlord's Regalia"):
            self.assertNotIn(name, rep["sources"])


class DemonHunterIncoming(unittest.TestCase):
    """Demon Hunter: Demon Spikes, Demonsurge, Bloodlet and the class evasion through the shared layer."""

    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, demon_hunter_cl as DH

        space, items = C.full_space("demon_hunter", "DemonHunter", DH.TALENT_NAMES)
        src = R.source_map(items)
        cls.eng = {(spec, t): DH.DemonHunterCL(space, items, src, t, None, spec)
                   for spec in ("havoc", "vengeance", "devourer") for t in (5, 1)}

    def test_demon_spikes_on_every_attack(self) -> None:
        # 4 + 10% STR + 10% AGI per attack (before evasion), x2 for 6 s after each Demon Spikes cast (B05N),
        # once more on every evaded attack (Inner Demon learned: 12% evasion); untyped, armour 15, no talents
        for t in (5, 1):
            rep = self.eng["vengeance", t].report(())
            st = rep["stats"]
            raw = 4.0 + 0.10 * st["str"] + 0.10 * st["agi"]
            casts = [c + 0.15 for c, n in rep["actions"] if n == "Demon Spikes"]
            total = 0.0
            for j in range(t):
                when = 0.2 * (j % 5 + 1)
                while when < 30.0 - 1e-9:
                    on = any(c < when < c + 6.0 for c in casts)  # the spikes buff from the cast's hit
                    total += 1.0 + (1.0 if on else 0.0) + 0.12
                    when += 1.0
            self.assertAlmostEqual(rep["sources"]["Demon Spikes"] / (raw * ARMOR * total), 1.0, places=9, msg=t)

    def test_reflects_land_on_88_percent(self) -> None:
        # Devourer (no Potency bonus): The Blockade 10% of 5% max HP per melee attack that lands (Inner Demon 12% evasion)
        rep = self.eng["devourer", 5].report(("I0BC",))
        want = hits(5, melee_only=True) * 0.10 * 0.05 * rep["stats"]["hp"] * 0.88
        self.assertAlmostEqual(rep["sources"]["Отражение урона"] / want, 1.0, places=9)

    def test_demonsurge_ends_metamorphosis(self) -> None:
        # Vengeance heals itself on every hit it deals (2 + 0.3% max HP): every 130 healed -> +1 Fury, and Fury above 0
        # drains in Metamorphosis until the form ends (trigger Fury)
        rep = self.eng["vengeance", 5].report(())
        self.assertIn("Meta ends", [n for _c, n in rep["actions"]])

    def test_bloodlet_feast_on_blood(self) -> None:
        bare = self.eng["vengeance", 5].report(())
        blood = self.eng["vengeance", 5].report((), talents=("I05S",))
        self.assertGreater(blood["dps"], bare["dps"] + 10.0)
        # without hits and heals (Havoc, no healing items) nothing reaches 40% max HP
        self.assertEqual(self.eng["havoc", 5].report((), talents=("I05S",))["dps"], self.eng["havoc", 5].report(())["dps"])

    def test_dh_no_incoming_effects_no_new_sources(self) -> None:
        rep = self.eng["havoc", 5].report(("I0BR",))
        for name in ("Отражение урона", "Sunstrider Crown", "Shield of Death", "Shado-Pan Faceguard", "Bloodlord's Regalia"):
            self.assertNotIn(name, rep["sources"])


def attack_times(targets: int) -> list:
    out = []
    for j in range(targets):
        t = 0.2 * (j % 5 + 1)
        while t < 30.0 - 1e-9:
            out.append(t)
            t += 1.0
    return sorted(out)


class DragonSentinelIncoming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, dragon_sentinel_cl as DS

        space, items = C.full_space("dragon_sentinel", "DragonSentinel", DS.TALENT_NAMES)
        src = R.source_map(items)
        cls.DS = DS
        cls.engines = {(spec, t): DS.DragonSentinelCL(space, items, src, t, None, spec)
                       for spec in ("ruby", "emerald") for t in (1, 5)}

        class Off(DS.DragonSentinelCL):
            KERNEL = "#define INC_OFF 1\n" + DS.KERNEL

        cls.off = Off(space, items, src, 5, None, "ruby")

    @staticmethod
    def windows(rep, name, length):
        """[cast, cast + 0.15 + length) of every cast of `name` (the kernel applies the cast's effects when it starts)"""
        return [(t, t + 0.15 + length) for t, n in rep["actions"] if n == name]

    def test_blazing_shield_answers_every_attack(self) -> None:
        for t in (1, 5):
            rep = self.engines[("ruby", t)].report(())
            st = rep["stats"]
            strength = float(int(st["str"]))
            molten = self.windows(rep, "Blazing Shield", 5.0)
            form = self.windows(rep, "Dragon Form", 12.0)
            want = 0.0
            for now in attack_times(t):
                on = any(a <= now < b for a, b in molten)
                chance = (10.0 + 0.10 * strength if on else 0.0) + (15.0 if any(a <= now < b for a, b in form) else 0.0)
                raw = 5.0 + 0.50 * (st["armor"] + (2.0 if on else 0.0))
                want += (raw + st["potency"]) * (1.0 + st["magic_add"]) * ARMOR * (1.0 + min(1.0, chance * (1.0 + st["luck"]) / 100.0))
            got = rep["sources"]["Blazing Shield (отражение)"]
            self.assertAlmostEqual(got, want, delta=1e-9 * want, msg=t)

    def test_backfire_on_attackers_under_dragonfire(self) -> None:
        for t in (1, 5):
            rep = self.engines[("ruby", t)].report((), ("I0HQ",))
            st = rep["stats"]
            strike = [(a, a + 0.15 + 5.0) for a, n in rep["actions"] if n == "Dragon Strike"]
            form = self.windows(rep, "Dragon Form", 12.0)
            want = 0.0
            for now in attack_times(t):
                fire = any(a <= now <= b for a, b in strike)
                claw = any(a <= now <= b and any(fa <= a + 0.15 < fb for fa, fb in form) for a, b in strike)
                want += (6.0 + 0.30 * float(int(st["str"])) + st["potency"]) * (1.0 + st["magic_add"]) * ARMOR * (fire + claw)
            self.assertAlmostEqual(rep["sources"]["Backfire"], want, delta=1e-9 * want, msg=t)

    def test_penetration_only_on_the_auto_attack(self) -> None:
        rep = self.engines[("emerald", 5)].report(("I0QN",))
        st = rep["stats"]
        form = self.windows(rep, "Dragon Form", 12.0)
        want = 0.0
        for a, n in rep["actions"]:
            if n == "Dragon Strike":
                f = 1.25 if any(fa <= a + 0.15 < fb for fa, fb in form) else 1.0
                want += ((60.0 + 0.03 * st["hp"]) * f + st["potency"]) * (1.0 + st["magic_add"]) * ARMOR * 5
        self.assertGreater(st["armor_pen"], 0.0)
        self.assertAlmostEqual(rep["sources"]["Dragon Strike"], want, delta=1e-9 * want)

    def test_ysera_heals_feed_emerald_procs(self) -> None:
        base = self.engines[("emerald", 5)].report(())
        ysera = self.engines[("emerald", 5)].report((), ("I0JE",))
        self.assertGreater(ysera["sources"]["Cleansing Fire (от лечения)"], base["sources"]["Cleansing Fire (от лечения)"])
        self.assertEqual(self.engines[("ruby", 5)].report((), ("I0JE",))["dps"], self.engines[("ruby", 5)].report(())["dps"])

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        """INC_OFF (no hits, no health) is the kernel before the incoming model: frozen fights without changed items."""
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "dragon_sentinel.json").read_text(encoding="utf-8"))
        skip = self.DS.MODEL_FIX_ITEMS | self.DS.INCOMING_ITEMS
        cases = [c for c in data["cases"] if c["spec"] == "ruby" and c["targets"] == 5
                 and not set(c["items"]) & skip and not set(c["talents"]) & self.DS.INCOMING_TALENTS]
        cases = _same_host_reading(cases)
        e = self.off
        dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                 [e.glyph_mask(c["glyphs"]) for c in cases], [[c["points"][a] for a in ESC_ATTRS] for c in cases])
        self.assertGreater(len(cases), 20)
        self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])


class DruidIncoming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, druid_cl as DR

        space, items = C.full_space("druid", "Druid", DR.TALENT_NAMES)
        src = R.source_map(items)
        cls.DR = DR
        cls.engines = {spec: DR.DruidCL(space, items, src, 5, None, spec) for spec in ("restoration", "balance")}

        class Off(DR.DruidCL):
            KERNEL = "#define INC_OFF 1\n" + DR.KERNEL

        cls.off = Off(space, items, src, 5, None, "balance")

    def test_penetration_only_on_the_auto_attack(self) -> None:
        bare = self.engines["balance"].report(())
        pen = self.engines["balance"].report(("I0QN",))
        self.assertGreater(pen["stats"]["armor_pen"], 0.0)
        for name in ("Starfire", "Starfall", "Mass Entanglement", "Wisp Guardian"):
            self.assertEqual(pen["sources"][name], bare["sources"][name], name)
        self.assertGreater(pen["sources"]["Автоатака"], bare["sources"]["Автоатака"])

    def test_mana_from_own_heals(self) -> None:
        e = self.engines["balance"]
        base, k5 = e.report(()), e.report((), ("I0K5",))
        both = e.report((), ("I0K5", "I08Q"))
        self.assertGreater(k5["mana_left"], base["mana_left"])
        self.assertGreaterEqual(both["mana_left"], k5["mana_left"])
        self.assertEqual(e.report((), ("I08Q",))["dps"], base["dps"])  # heals without I0K5 / health items: nothing

    def test_bloodlord_stores_own_model_heal(self) -> None:
        rep = self.engines["restoration"].report(("I05V",))
        self.assertGreater(rep["sources"].get("Bloodlord's Regalia", 0.0), 0.0)

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "druid.json").read_text(encoding="utf-8"))
        skip = self.DR.MODEL_FIX_ITEMS | self.DR.INCOMING_ITEMS
        cases = [c for c in data["cases"] if c["spec"] == "balance" and c["targets"] == 5
                 and not set(c["items"]) & skip and not set(c["talents"]) & self.DR.INCOMING_TALENTS]
        cases = _same_host_reading(cases)
        e = self.off
        dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                 [e.glyph_mask(c["glyphs"]) for c in cases], [[c["points"][a] for a in ESC_ATTRS] for c in cases])
        self.assertGreater(len(cases), 20)
        self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])


class FeralDruidIncoming(unittest.TestCase):
    """The Feral Druid O00R (not the caster Druid)."""

    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, feral_druid_cl as FD

        space, items = C.full_space("feral_druid", "FeralDruid", FD.TALENT_NAMES)
        src = R.source_map(items)
        cls.FD = FD
        cls.engines = {(spec, t): FD.FeralDruidCL(space, items, src, t, None, spec)
                       for spec in ("primal", "guardian") for t in (1, 5)}

        class Off(FD.FeralDruidCL):
            KERNEL = "#define INC_OFF 1\n#define SI_OFF 1\n" + FD.KERNEL

        cls.off = Off(space, items, src, 5, None, "primal")

    def test_survival_instincts_evasion(self) -> None:
        # Shado-Pan Faceguard: 100 spell damage (no armour) per evaded attack; hit chance 0.87 x (1 - (0.02 + 0.01 x 10% STR))
        for t in (1, 5):
            rep = self.engines["primal", t].report(("I07C",))
            hit = 0.87 * (1.0 - (0.02 * 1.0 + 0.01 * (0.10 * int(rep["stats"]["str"]))))
            want = sum(100.0 * (1.0 - hit) for _ in attack_times(t)) / 30.0
            self.assertAlmostEqual(rep["sources"]["Shado-Pan Faceguard"] / 30.0, want, places=9)

    def test_penetration_only_on_attacks(self) -> None:
        # the same build with the item penetration column zeroed: spells unchanged, attacks lower
        from farm import runner as R
        from farm.hybrid import class_cl as C

        FD = self.FD
        space, items = C.full_space("feral_druid", "FeralDruid", FD.TALENT_NAMES)

        class NoPen(FD.FeralDruidCL):
            def tables(self, space, items, sources):
                t = super().tables(space, items, sources)
                u = t["uniq"].reshape(len(space.pieces), -1).copy()
                u[:, 3] = 0.0
                t["uniq"] = np.ascontiguousarray(u.reshape(-1))
                return t

        nopen = NoPen(space, items, R.source_map(items), 5, None, "primal")
        pen, flat = self.engines["primal", 5].report(("I0NT",)), nopen.report(("I0NT",))
        self.assertGreater(pen["stats"]["armor_pen"], 0.0)
        self.assertEqual(flat["stats"]["armor_pen"], 0.0)
        self.assertEqual(pen["sources"]["Savage Bite"], flat["sources"]["Savage Bite"])
        self.assertGreater(pen["sources"]["Автоатака"], flat["sources"]["Автоатака"])

    def test_fire_orb_splash_uses_agility(self) -> None:
        # 20 + 0.35 AGI per dummy and attack, armour 15, no Potency points, no glass: a whole number of attacks
        rep = self.engines["primal", 5].report(("I07O",))
        each = (20.0 + 0.35 * rep["stats"]["agi"]) * 5 * (1.0 - 0.6 / 1.6)
        n = rep["sources"]["Всплеск огня"] / each
        self.assertAlmostEqual(n, round(n), places=9)
        self.assertGreater(round(n), 10)

    def test_sulfuras_splash_gets_potency(self) -> None:
        e = self.engines["primal", 5]
        zero = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                               "mastery", "luck", "pet_damage")}
        a = e.report(("I0BR",), points=zero)
        b = e.report(("I0BR",), points=dict(zero, potency=10))
        self.assertGreater(b["sources"]["Sulfuras"], a["sources"]["Sulfuras"])
        self.assertEqual(b["sources"]["Sulfuras (удар)"], a["sources"]["Sulfuras (удар)"])

    def test_no_incoming_effects_no_change(self) -> None:
        for spec in ("primal", "guardian"):
            e = self.engines[spec, 5]
            self.assertEqual(e.report((), ("I0AE",))["dps"], self.off_dps(spec, (), ("I0AE",)))

    def off_dps(self, spec, codes, talents):
        return _engine("feral_druid", spec, 5, head=LEVELED + "#define SI_OFF 1\n").report(codes, talents)["dps"]

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "feral_druid.json").read_text(encoding="utf-8"))
        skip = self.FD.MODEL_FIX_ITEMS | self.FD.INCOMING_ITEMS
        cases = [c for c in data["cases"] if c["spec"] == "primal" and c["targets"] == 5
                 and not set(c["items"]) & skip and not set(c["talents"]) & self.FD.INCOMING_TALENTS]
        cases = _same_host_reading(cases)
        e = self.off
        dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                 [e.glyph_mask(c["glyphs"]) for c in cases], [[c["points"][a] for a in ESC_ATTRS] for c in cases])
        self.assertGreater(len(cases), 50)
        self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])

    def test_survival_instincts_cast(self) -> None:
        # Dreamwalker + Savage Roar: pressing Survival Instincts just before the Roar bloodlust ends keeps it 7 s more
        FD = self.FD
        from farm import runner as R
        from farm.hybrid import class_cl as C

        space, items = C.full_space("feral_druid", "FeralDruid", FD.TALENT_NAMES)

        class NoSI(FD.FeralDruidCL):
            KERNEL = "#define SI_OFF 1\n" + FD.KERNEL

        e = self.engines["primal", 5]
        off = NoSI(space, items, R.source_map(items), 5, None, "primal")
        rep = e.report((), ("I0KN", "I0MN"))
        self.assertEqual(rep["survival_instincts"], "extend Stampeding Roar")
        self.assertGreater(rep["dps"], off.report((), ("I0KN", "I0MN"))["dps"])
        # nothing that a cast could change: never pressed, the old fight
        plain = e.report((), ("I0MN",))
        self.assertEqual(plain["survival_instincts"], "never")
        self.assertEqual(plain["dps"], off.report((), ("I0MN",))["dps"])

    def test_primal_instinct(self) -> None:
        # Cat / Bear Form: the Feral Druid deals damage as a summon: x (1 + Pet Damage) x 0.90; nothing in Primal (O00R)
        zero = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                               "mastery", "luck", "pet_damage")}
        from farm import runner as R
        from farm.hybrid import class_cl as C

        space, items = C.full_space("feral_druid", "FeralDruid", self.FD.TALENT_NAMES)
        savage = self.FD.FeralDruidCL(space, items, R.source_map(items), 5, None, "savage")
        a = savage.report((), ("I0RS",), (), zero)["sources"]
        b = savage.report((), ("I0RS",), (), dict(zero, pet_damage=20))["sources"]
        for name in ("Swipe", "Savage Bite", "Rake", "Автоатака"):
            self.assertAlmostEqual(b[name] / a[name], 1.30, places=9, msg=name)
        e = self.engines["primal", 5]
        self.assertEqual(e.report((), ("I0RS",))["dps"], e.report((), ())["dps"])


class HunterIncoming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, hunter_cl as HU

        space, items = C.full_space("hunter", "Hunter", HU.TALENT_NAMES)
        src = R.source_map(items)
        cls.HU, cls.space, cls.items, cls.src = HU, space, items, src
        cls.engines = {spec: HU.HunterCL(space, items, src, 5, None, spec) for spec in ("marksmanship", "beast_mastery")}

        class Off(HU.HunterCL):
            KERNEL = "#define INC_OFF 1\n" + HU.KERNEL

        cls.off = Off(space, items, src, 5, None, "beast_mastery")

    def test_penetration_only_on_attacks(self) -> None:
        # the same build with the item penetration column zeroed: spells and pets unchanged, attacks lower
        HU = self.HU

        class NoPen(HU.HunterCL):
            def tables(self, space, items, sources):
                t = super().tables(space, items, sources)
                u = t["uniq"].reshape(len(space.pieces), -1).copy()
                u[:, 3] = 0.0
                t["uniq"] = np.ascontiguousarray(u.reshape(-1))
                return t

        nopen = NoPen(self.space, self.items, self.src, 5, None, "beast_mastery")
        pen, flat = self.engines["beast_mastery"].report(("I0NT",)), nopen.report(("I0NT",))
        self.assertGreater(pen["stats"]["armor_pen"], 0.0)
        for name in ("Serpent Sting", "Steel Trap", "Spike"):
            self.assertEqual(pen["sources"][name], flat["sources"][name], name)
        self.assertGreater(pen["sources"]["Автоатака"], flat["sources"]["Автоатака"])

    def test_sulfuras_splash_gets_potency(self) -> None:
        e = self.engines["marksmanship"]
        zero = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                               "mastery", "luck", "pet_damage")}
        a = e.report(("I0BR",), points=zero)
        b = e.report(("I0BR",), points=dict(zero, potency=10))
        self.assertGreater(b["sources"]["Sulfuras"], a["sources"]["Sulfuras"])
        self.assertEqual(b["sources"]["Sulfuras (удар)"], a["sources"]["Sulfuras (удар)"])

    def test_on_evade_damage_without_class_evasion(self) -> None:
        # Shado-Pan Faceguard alone: hit chance 0.87, 100 untyped x Aspect +10% per evaded attack, armour 15 under no
        # Sting / wound on the attackers it answers (dummy j), no Potency points
        rep = self.engines["marksmanship"].report(("I07C",))
        self.assertGreater(rep["sources"]["Shado-Pan Faceguard"], 0.0)

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "hunter.json").read_text(encoding="utf-8"))
        skip = self.HU.MODEL_FIX_ITEMS | self.HU.INCOMING_ITEMS
        cases = [c for c in data["cases"] if c["spec"] == "beast_mastery" and c["targets"] == 5
                 and not set(c["items"]) & skip]
        cases = _same_host_reading(cases)
        e = self.off
        dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                 [e.glyph_mask(c["glyphs"]) for c in cases], [[c["points"][a] for a in ESC_ATTRS] for c in cases])
        self.assertGreater(len(cases), 50)
        self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])

    def test_aspect_of_the_eagle_at_attack_range(self) -> None:
        # Dark Ranger's Longbow +150 range: 650 / 50 / 100 = 13% instead of 10% on every damage of the Hunter's units
        HU = self.HU

        class NoBow(HU.HunterCL):
            def tables(self, space, items, sources):
                t = super().tables(space, items, sources)
                t["pmask"] = t["pmask"] & ~np.uint64(1 << 23)
                return t

        e = HU.HunterCL(self.space, self.items, self.src, 5, None, "beast_mastery")
        nobow = NoBow(self.space, self.items, self.src, 5, None, "beast_mastery")
        a, b = e.report(("I08J",)), nobow.report(("I08J",))
        for name in ("Автоатака", "Serpent Sting", "Multi-Shot", "Spike"):
            self.assertAlmostEqual(a["sources"][name] / b["sources"][name], 1.13 / 1.10, places=9, msg=name)

    def test_longbow_arrows(self) -> None:
        # ranged crits fire 2 arrows (40% DCS each): Hunter yes; arrows only on critical attacks
        rep = self.engines["beast_mastery"].report(("I08J",))
        self.assertGreater(rep["sources"]["Dark Ranger's Longbow"], 0.0)
        zero = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                               "mastery", "luck", "pet_damage")}
        self.assertGreater(self.engines["beast_mastery"].report(("I08J",), points=zero)["sources"]["Dark Ranger's Longbow"], 0.0)


class MonkIncoming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, monk_cl as MO

        space, items = C.full_space("monk", "Monk", MO.TALENT_NAMES)
        src = R.source_map(items)
        cls.MO, cls.space, cls.items, cls.src = MO, space, items, src
        cls.engines = {spec: MO.MonkCL(space, items, src, 5, None, spec) for spec in ("windwalker", "brewmaster", "mistweaver")}

        class Off(MO.MonkCL):
            KERNEL = "#define INC_OFF 1\n" + MO.KERNEL

        cls.off = {spec: Off(space, items, src, 5, None, spec) for spec in ("windwalker", "mistweaver")}
        cls.zero = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                                   "mastery", "luck", "pet_damage")}

    def test_tigereye_counter_per_evade(self) -> None:
        # every evaded attack: Faceguard 100 spell damage (no armour); Tigereye 40% x Luck Fist of the White Tiger, 1 x AGI physical attack
        # with the attack crit (x 2 + rating) on armour 15: the two sources keep the exact ratio
        rep = self.engines["mistweaver"].report(("I07C",), ("I0KY",), points=self.zero)
        st = rep["stats"]
        crit = min(100.0, max(0.0, st["crit"])) / 100.0
        want = 0.40 * (1.0 + st["luck"]) * int(st["agi"]) * (1.0 + crit * (2.0 + st["rating"] - 1.0)) * ARMOR / 100.0
        got = rep["sources"]["Tigereye Brew (контратака)"] / rep["sources"]["Shado-Pan Faceguard"]
        self.assertAlmostEqual(got, want, places=9)

    def test_brewmaster_evades_more(self) -> None:
        # Brewmaster: + 4% + 0.2% Mastery and every Celestial attack since the last evade lowers the hit chance
        b = self.engines["brewmaster"].report(("I07C",), points=self.zero)["sources"]["Shado-Pan Faceguard"]
        m = self.engines["mistweaver"].report(("I07C",), points=self.zero)["sources"]["Shado-Pan Faceguard"]
        self.assertGreater(b, 1.2 * m)

    def test_shado_pan_takes_stagger(self) -> None:
        on = self.engines["windwalker"].report((), ("I09U",), points=self.zero)
        off = self.off["windwalker"].report((), ("I09U",), points=self.zero)
        self.assertGreater(on["sources"]["Power Strike"], off["sources"]["Power Strike"])
        self.assertEqual(off["dps"], self.off["windwalker"].report((), (), points=self.zero)["dps"])

    def test_fists_of_fury_gains_from_healing(self) -> None:
        # Mistweaver: Renewing Mist ticks and the Shoulderpads heal feed Fists of Fury (10% of the Monk's healing)
        on = self.engines["mistweaver"].report(("I0UD",), ("I0KX",), points=self.zero)
        off = self.off["mistweaver"].report(("I0UD",), ("I0KX",), points=self.zero)
        self.assertGreater(on["dps"], off["dps"])

    def test_penetration_only_on_attacks(self) -> None:
        MO = self.MO

        class NoPen(MO.MonkCL):
            def tables(self, space, items, sources):
                t = super().tables(space, items, sources)
                u = t["uniq"].reshape(len(space.pieces), -1).copy()
                u[:, 3] = 0.0
                t["uniq"] = np.ascontiguousarray(u.reshape(-1))
                return t

        nopen = NoPen(self.space, self.items, self.src, 5, None, "brewmaster")
        pen = self.engines["brewmaster"].report(("I0NT",), points=self.zero)
        flat = nopen.report(("I0NT",), points=self.zero)
        self.assertGreater(pen["stats"]["armor_pen"], 0.0)
        self.assertEqual(pen["sources"]["Power Strike"], flat["sources"]["Power Strike"])
        self.assertGreater(pen["sources"]["Автоатака"], flat["sources"]["Автоатака"])

    def test_fire_orb_splash_strength_and_potency(self) -> None:
        # per dummy (20 + 0.35 STR + Potency) x armour 15 per attack: 10 Potency adds 10 / (20 + 0.35 STR)
        e = self.engines["brewmaster"]
        a = e.report(("I07O",), points=self.zero)
        b = e.report(("I07O",), points=dict(self.zero, potency=20))
        self.assertEqual(len(a["actions"]), len(b["actions"]))
        want = 10.0 / (20.0 + 0.35 * a["stats"]["str"])
        self.assertAlmostEqual(b["sources"]["Всплеск огня"] / a["sources"]["Всплеск огня"] - 1.0, want, places=9)

    def test_sulfuras_splash_gets_potency(self) -> None:
        e = self.engines["brewmaster"]
        a = e.report(("I0BR",), points=self.zero)
        b = e.report(("I0BR",), points=dict(self.zero, potency=10))
        self.assertGreater(b["sources"]["Sulfuras"], a["sources"]["Sulfuras"])
        self.assertEqual(b["sources"]["Sulfuras (удар)"], a["sources"]["Sulfuras (удар)"])

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "monk.json").read_text(encoding="utf-8"))
        skip = self.MO.MODEL_FIX_ITEMS | self.MO.INCOMING_ITEMS
        cases = [c for c in data["cases"] if c["spec"] == "windwalker" and c["targets"] == 5
                 and not set(c["items"]) & skip and not set(c["talents"]) & self.MO.MODEL_FIX_TALENTS]
        cases = _same_host_reading(cases)
        e = self.off["windwalker"]
        dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                 [e.glyph_mask(c["glyphs"]) for c in cases], [[c["points"][a] for a in ESC_ATTRS] for c in cases])
        self.assertGreater(len(cases), 50)
        self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])


class MageIncoming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, mage_cl as MA

        space, items = C.full_space("mage", "Mage", MA.TALENT_NAMES)
        src = R.source_map(items)
        cls.MA, cls.space, cls.items, cls.src = MA, space, items, src
        cls.engines = {spec: MA.MageCL(space, items, src, 5, None, spec) for spec in ("fire", "arcane")}

        class Off(MA.MageCL):
            KERNEL = "#define INC_OFF 1\n" + MA.KERNEL

        cls.off = {spec: Off(space, items, src, 5, None, spec) for spec in ("fire", "arcane")}
        cls.zero = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                                   "mastery", "luck", "pet_damage")}

    def test_compiled_path_without_triggers(self) -> None:
        # a build without a direct-path trigger and without hydras keeps the compiled score
        on = self.engines["arcane"].report(("I07R",), points=self.zero)
        off = _engine("mage", "arcane", 5, head=LEVELED).report(("I07R",), points=self.zero)
        self.assertEqual(on["dps"], off["dps"])

    def test_penetration_only_on_attacks(self) -> None:
        MA = self.MA

        class NoPen(MA.MageCL):
            def tables(self, space, items, sources):
                t = super().tables(space, items, sources)
                u = t["uniq"].reshape(len(space.pieces), -1).copy()
                u[:, 3] = 0.0
                t["uniq"] = np.ascontiguousarray(u.reshape(-1))
                return t

        nopen = NoPen(self.space, self.items, self.src, 5, None, "arcane")
        pen = self.engines["arcane"].report(("I0NT", "I07O"), points=self.zero)
        flat = nopen.report(("I0NT", "I07O"), points=self.zero)
        self.assertGreater(pen["stats"]["armor_pen"], 0.0)
        self.assertEqual(pen["sources"]["Arcane Blast"], flat["sources"]["Arcane Blast"])
        self.assertGreater(pen["sources"]["Автоатака"], flat["sources"]["Автоатака"])

    def test_fire_orb_splash_intelligence_and_potency(self) -> None:
        # per dummy (20 + 0.35 INT + Potency) x armour 15: 10 Potency adds 10 / (20 + 0.35 INT)
        e = self.engines["fire"]
        a = e.report(("I07O",), points=self.zero)
        b = e.report(("I07O",), points=dict(self.zero, potency=20))
        self.assertEqual(len(a["actions"]), len(b["actions"]))
        want = 10.0 / (20.0 + 0.35 * a["stats"]["int"])
        self.assertAlmostEqual(b["sources"]["Всплеск огня"] / a["sources"]["Всплеск огня"] - 1.0, want, places=9)

    def test_summon_items_through_hydras(self) -> None:
        e = self.engines["fire"]
        self.assertGreater(e.report(("I0P2",), ("I0QA",), points=self.zero)["sources"]["Dinokeeper's Warmace"], 0.0)
        self.assertGreater(e.report(("I0FF",), ("I0QA",), points=self.zero)["sources"]["Shugi's Swimsuit"], 0.0)

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "mage.json").read_text(encoding="utf-8"))
        cases = [c for c in data["cases"] if c["spec"] == "fire" and c["targets"] == 5]
        cases = _same_host_reading(cases)
        e = self.off["fire"]
        dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                 [e.glyph_mask(c["glyphs"]) for c in cases], [[c["points"][a] for a in ESC_ATTRS] for c in cases])
        self.assertGreater(len(cases), 50)
        self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])


class NecromancerIncoming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, necromancer_cl as NM

        space, items = C.full_space("necromancer", "Necromancer", NM.TALENT_NAMES)
        src = R.source_map(items)
        cls.NM, cls.space, cls.items, cls.src = NM, space, items, src
        cls.engines = {spec: NM.NecromancerCL(space, items, src, 5, None, spec) for spec in ("bone", "blood")}

        class Off(NM.NecromancerCL):
            KERNEL = "#define INC_OFF 1\n" + NM.KERNEL

        cls.off = {"bone": Off(space, items, src, 5, None, "bone")}
        cls.zero = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                                   "mastery", "luck", "pet_damage")}

    def test_compiled_path_without_triggers(self) -> None:
        on = self.engines["bone"].report(("I07R",), ("I0LB",), points=self.zero)
        off = _engine("necromancer", "bone", 5, head=LEVELED).report(("I07R",), ("I0LB",), points=self.zero)
        self.assertEqual(on["dps"], off["dps"])

    def test_penetration_only_on_attacks(self) -> None:
        NM = self.NM

        class NoPen(NM.NecromancerCL):
            def tables(self, space, items, sources):
                t = super().tables(space, items, sources)
                u = t["uniq"].reshape(len(space.pieces), -1).copy()
                u[:, 3] = 0.0
                t["uniq"] = np.ascontiguousarray(u.reshape(-1))
                return t

        nopen = NoPen(self.space, self.items, self.src, 5, None, "blood")
        pen = self.engines["blood"].report(("I0NT", "I0HR"), points=self.zero)
        flat = nopen.report(("I0NT", "I0HR"), points=self.zero)
        self.assertGreater(pen["stats"]["armor_pen"], 0.0)
        self.assertEqual(pen["sources"]["Grim Scythe"], flat["sources"]["Grim Scythe"])
        self.assertGreater(pen["sources"]["Автоатака"], flat["sources"]["Автоатака"])

    def test_fire_orb_splash_intelligence_and_potency(self) -> None:
        e = self.engines["bone"]
        a = e.report(("I07O",), points=self.zero)
        b = e.report(("I07O",), points=dict(self.zero, potency=20))
        self.assertEqual(len(a["actions"]), len(b["actions"]))
        want = 10.0 / (20.0 + 0.35 * a["stats"]["int"])
        self.assertAlmostEqual(b["sources"]["Всплеск огня"] / a["sources"]["Всплеск огня"] - 1.0, want, places=9)

    def test_summon_items_through_skeletons(self) -> None:
        e = self.engines["bone"]
        self.assertGreater(e.report(("I0P2",), points=self.zero)["sources"]["Dinokeeper's Warmace"], 0.0)
        self.assertGreater(e.report(("I0FF",), points=self.zero)["sources"]["Shugi's Swimsuit"], 0.0)

    def test_dark_bargain_reads_incoming_hits(self) -> None:
        on = self.engines["bone"].report((), ("I0OL",), points=self.zero)
        off = self.off["bone"].report((), ("I0OL",), points=self.zero)
        self.assertNotEqual(on["dps"], off["dps"])

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "necromancer.json").read_text(encoding="utf-8"))
        cases = [c for c in data["cases"] if c["spec"] == "bone" and c["targets"] == 5]
        cases = _same_host_reading(cases)
        e = self.off["bone"]
        dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                 [e.glyph_mask(c["glyphs"]) for c in cases], [[c["points"][a] for a in ESC_ATTRS] for c in cases])
        self.assertGreater(len(cases), 50)
        self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])


class PaladinIncoming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, paladin_cl as PM

        space, items = C.full_space("paladin", "Paladin", PM.TALENT_NAMES)
        src = R.source_map(items)
        cls.PM, cls.space, cls.items, cls.src = PM, space, items, src
        cls.engines = {spec: PM.PaladinCL(space, items, src, 5, None, spec) for spec in ("retribution",)}

        class Off(PM.PaladinCL):
            KERNEL = "#define INC_OFF 1\n" + PM.KERNEL

        cls.off = {"retribution": Off(space, items, src, 5, None, "retribution")}
        cls.zero = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                                   "mastery", "luck", "pet_damage")}

    def test_compiled_path_without_triggers(self) -> None:
        on = self.engines["retribution"].report(("I07R",), ("I04C",), points=self.zero)
        off = _engine("paladin", "retribution", 5, head=LEVELED).report(("I07R",), ("I04C",), points=self.zero)
        self.assertEqual(on["dps"], off["dps"])

    def test_penetration_only_on_attacks(self) -> None:
        PM = self.PM

        class NoPen(PM.PaladinCL):
            def tables(self, space, items, sources):
                t = super().tables(space, items, sources)
                u = t["uniq"].reshape(len(space.pieces), -1).copy()
                u[:, 3] = 0.0
                t["uniq"] = np.ascontiguousarray(u.reshape(-1))
                return t

        nopen = NoPen(self.space, self.items, self.src, 5, None, "retribution")
        pen = self.engines["retribution"].report(("I0NT", "I0HR"), points=self.zero)
        flat = nopen.report(("I0NT", "I0HR"), points=self.zero)
        self.assertGreater(pen["stats"]["armor_pen"], 0.0)
        self.assertEqual(pen["sources"]["Blessed Hammer"], flat["sources"]["Blessed Hammer"])
        self.assertGreater(pen["sources"]["Автоатака"], flat["sources"]["Автоатака"])

    def test_fire_orb_splash_strength_and_potency(self) -> None:
        e = self.engines["retribution"]
        a = e.report(("I07O",), points=self.zero)
        b = e.report(("I07O",), points=dict(self.zero, potency=20))
        self.assertEqual(len(a["actions"]), len(b["actions"]))
        want = 10.0 / (20.0 + 0.35 * a["stats"]["str"])
        self.assertAlmostEqual(b["sources"]["Всплеск огня"] / a["sources"]["Всплеск огня"] - 1.0, want, places=9)

    def test_infusion_of_light_cuts_cooldowns(self) -> None:
        on = self.engines["retribution"].report((), ("I0ND",), points=dict(self.zero, luck=20))
        off = self.off["retribution"].report((), ("I0ND",), points=dict(self.zero, luck=20))
        self.assertGreater(len(on["actions"]), len(off["actions"]))

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "paladin.json").read_text(encoding="utf-8"))
        cases = [c for c in data["cases"] if c["spec"] == "retribution" and c["targets"] == 5]
        cases = _same_host_reading(cases)
        e = self.off["retribution"]
        dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                 [e.glyph_mask(c["glyphs"]) for c in cases], [[c["points"][a] for a in ESC_ATTRS] for c in cases])
        self.assertGreater(len(cases), 50)
        self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])


class PriestIncoming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, priest_cl as PR

        space, items = C.full_space("priest", "Priest", PR.TALENT_NAMES)
        src = R.source_map(items)
        cls.PR, cls.space, cls.items, cls.src = PR, space, items, src
        cls.engines = {spec: PR.PriestCL(space, items, src, 5, None, spec) for spec in ("shadow", "holy")}

        class Off(PR.PriestCL):
            KERNEL = "#define INC_OFF 1\n" + PR.KERNEL

        cls.off = {"shadow": Off(space, items, src, 5, None, "shadow")}
        cls.zero = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                                   "mastery", "luck", "pet_damage")}

    def test_score_events_without_triggers(self) -> None:
        on = self.engines["shadow"].report(("I07R",), ("I0HL",), points=self.zero)
        off = _engine("priest", "shadow", 5, head=LEVELED).report(("I07R",), ("I0HL",), points=self.zero)
        self.assertEqual(on["dps"], off["dps"])

    def test_penetration_only_on_attacks(self) -> None:
        PR = self.PR

        class NoPen(PR.PriestCL):
            def tables(self, space, items, sources):
                t = PR.tables(space, items, sources)
                u = t["uniq"].reshape(len(space.pieces), -1).copy()
                u[:, 3] = 0.0
                t["uniq"] = np.ascontiguousarray(u.reshape(-1))
                return t

        nopen = NoPen(self.space, self.items, self.src, 5, None, "shadow")
        pen = self.engines["shadow"].report(("I0NT",), points=self.zero)
        flat = nopen.report(("I0NT",), points=self.zero)
        self.assertGreater(pen["stats"]["armor_pen"], 0.0)
        self.assertEqual(pen["sources"]["Mind Spike"], flat["sources"]["Mind Spike"])
        self.assertGreater(pen["sources"]["Автоатака"], flat["sources"]["Автоатака"])

    def test_insanity_doubles_below_40_percent(self) -> None:
        # the old model: x 1.15 always; the direct path: x 1.30 while the self-damage keeps health below 40%
        on = self.engines["shadow"].report((), ("I0PU",), points=self.zero)
        off = _engine("priest", "shadow", 5, head=LEVELED).report((), ("I0PU",), points=self.zero)
        self.assertEqual(len(on["actions"]), len(off["actions"]))
        ratio = on["sources"]["Mind Spike"] / off["sources"]["Mind Spike"]
        self.assertGreater(ratio, 1.0 + 1e-6)
        self.assertLessEqual(ratio, 1.30 / 1.15 + 1e-12)

    def test_radiance_heals_the_priest(self) -> None:
        # Bloodlord's Regalia stores the priest's own healing: Holy casts Radiance only with Empyreal Blaze
        e = self.engines["holy"]
        base = e.report(("I05V",), points=self.zero)["sources"]["Bloodlord's Regalia"]
        blaze = e.report(("I05V",), ("I0MJ",), points=self.zero)["sources"]["Bloodlord's Regalia"]
        self.assertGreater(blaze, base)

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "priest.json").read_text(encoding="utf-8"))
        cases = [c for c in data["cases"] if c["spec"] == "shadow" and c["targets"] == 5]
        cases = _same_host_reading(cases)
        e = self.off["shadow"]
        dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                 [e.glyph_mask(c["glyphs"]) for c in cases], [[c["points"][a] for a in ESC_ATTRS] for c in cases])
        self.assertGreater(len(cases), 50)
        self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])


class ShamanIncoming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, shaman_cl as SH

        space, items = C.full_space("shaman", "Shaman", SH.TALENT_NAMES)
        src = R.source_map(items)
        cls.SH, cls.space, cls.items, cls.src = SH, space, items, src
        cls.engines = {(spec, tg): SH.ShamanCL(space, items, src, tg, None, spec)
                       for spec in ("enhancement",) for tg in (1, 5)}

        class Off(SH.ShamanCL):
            KERNEL = "#define INC_OFF 1\n" + SH.KERNEL

        cls.off = {tg: Off(space, items, src, tg, None, "enhancement") for tg in (1, 5)}
        cls.zero = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                                   "mastery", "luck", "pet_damage")}

    def test_shield_answers_dummy_attacks(self) -> None:
        # one dummy attacks once a second (the old stream: every 0.2 s with the 0.75 s timer): fewer charges land
        on = self.engines[("enhancement", 1)].report((), points=self.zero)
        off = _engine("shaman", "enhancement", 1, head=LEVELED).report((), points=self.zero)
        self.assertLess(on["sources"]["Lightning Shield"], off["sources"]["Lightning Shield"])
        self.assertEqual(on["sources"]["Автоатака"], off["sources"]["Автоатака"])

    def test_penetration_only_on_the_auto_attack(self) -> None:
        on = self.engines[("enhancement", 5)].report(("I0NT",), points=self.zero)
        off = _engine("shaman", "enhancement", 5, head=LEVELED).report(("I0NT",), points=self.zero)
        self.assertEqual(on["sources"]["Автоатака"], off["sources"]["Автоатака"])
        for name in ("Chain Lightning", "Lightning Shield", "Feral Spirit"):
            self.assertLess(on["sources"][name], off["sources"][name])

    def test_summon_items_need_spirits(self) -> None:
        rep = self.engines[("enhancement", 5)].report(("I0P2", "I0FF"), points=self.zero)
        self.assertGreater(rep["sources"]["Dinokeeper's Warmace"], 0.0)
        self.assertGreater(rep["sources"]["Shugi's Swimsuit"], 0.0)

    def test_ancestral_touch_heals_more(self) -> None:
        # Bloodlord's Regalia stores the shaman's own healing: Ancestral Touch raises it
        e = self.engines[("enhancement", 5)]
        base = e.report(("I05V",), points=self.zero)["sources"]["Bloodlord's Regalia"]
        touch = e.report(("I05V",), ("I0EB",), points=self.zero)["sources"]["Bloodlord's Regalia"]
        self.assertGreater(touch, base)

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "shaman.json").read_text(encoding="utf-8"))
        cases = [c for c in data["cases"] if c["spec"] == "enhancement" and c["targets"] == 5]
        cases = _same_host_reading(cases)
        e = self.off[5]
        dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                 [e.glyph_mask(c["glyphs"]) for c in cases], [[c["points"][a] for a in ESC_ATTRS] for c in cases])
        self.assertGreater(len(cases), 50)
        self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])


class WarriorIncoming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, warrior_cl as WR

        space, items = C.full_space("warrior", "Warrior", WR.TALENT_NAMES)
        src = R.source_map(items)
        cls.engines = {spec: WR.WarriorCL(space, items, src, 5, None, spec) for spec in ("arms", "fury")}

        class Off(WR.WarriorCL):
            KERNEL = "#define INC_OFF 1\n" + WR.KERNEL

        cls.off = {spec: Off(space, items, src, 5, None, spec) for spec in ("arms", "fury")}
        cls.zero = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                                   "mastery", "luck", "pet_damage")}

    def test_enrage_from_damage_taken(self) -> None:
        # Enraged Regeneration: 6% x Luck on every damage the warrior takes raises every source
        on = self.engines["arms"].report((), points=self.zero)
        off = self.off["arms"].report((), points=self.zero)
        self.assertEqual(on["actions"][:3], off["actions"][:3])
        self.assertGreater(on["sources"]["Bloodthirst"], off["sources"]["Bloodthirst"])

    def test_bladestorm_needs_attacks_on_the_warrior(self) -> None:
        on = self.engines["arms"].report((), ("I07G",), points=self.zero)
        off = self.off["arms"].report((), ("I07G",), points=self.zero)
        ww = lambda rep: sum(1 for _t, name in rep["actions"] if name == "Whirlwind")  # noqa: E731
        self.assertGreater(ww(on), ww(off))

    def test_penetration_only_on_attacks(self) -> None:
        on = self.engines["fury"].report(("I0NT",), points=self.zero)
        base = self.engines["fury"].report((), points=self.zero)
        self.assertGreater(on["sources"]["Автоатака"], base["sources"]["Автоатака"])
        self.assertEqual(on["stats"]["armor_pen"], 6.0)

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "warrior.json").read_text(encoding="utf-8"))
        cases = [c for c in data["cases"] if c["spec"] == "arms" and c["targets"] == 5]
        cases = _same_host_reading(cases)
        e = self.off["arms"]
        dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                 [e.glyph_mask(c["glyphs"]) for c in cases], [[c["points"][a] for a in ESC_ATTRS] for c in cases])
        self.assertGreater(len(cases), 50)
        self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])


class RogueIncoming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, rogue_cl as RG

        space, items = C.full_space("rogue", "Rogue", RG.TALENT_NAMES)
        src = R.source_map(items)
        cls.engines = {spec: RG.RogueCL(space, items, src, 5, None, spec) for spec in ("subtlety", "combat")}

        class Off(RG.RogueCL):
            KERNEL = "#define INC_OFF 1\n" + RG.KERNEL

        cls.off = {spec: Off(space, items, src, 5, None, spec) for spec in ("subtlety", "combat")}
        cls.zero = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                                   "mastery", "luck", "pet_damage")}

    def test_vanish_resets_stealth_on_evaded_dummy_attacks(self) -> None:
        stealth = lambda rep: sum(1 for _t, name in rep["actions"] if name == "Stealth")  # noqa: E731
        with_vanish = self.engines["subtlety"].report((), ("I0QG",), points=self.zero)
        without = self.engines["subtlety"].report((), points=self.zero)
        self.assertGreater(stealth(with_vanish), stealth(without))

    def test_no_reader_keeps_the_fight(self) -> None:
        on = self.engines["combat"].report((), points=self.zero)
        off = _engine("rogue", "combat", 5, head=LEVELED).report((), points=self.zero)
        # only Vendetta (ENHANCED) differs: it lost its armour factor
        for name in off["sources"]:
            want = off["sources"][name] / (ARMOR if name == "Vendetta" else 1.0)
            self.assertAlmostEqual(on["sources"].get(name, 0.0), want, delta=1e-9 * off["dps"] * 30.0, msg=name)
        self.assertEqual(on["actions"], off["actions"])

    def test_cases_without_layer_readers_replay(self) -> None:
        import json
        from pathlib import Path

        from farm.hybrid.incoming_cl import EX_ITEMS
        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "rogue.json").read_text(encoding="utf-8"))
        cases = [c for c in data["cases"] if c["spec"] == "subtlety" and c["targets"] == 5
                 and "ignores armour" in str(c.get("incoming"))
                 and not set(c["items"]) & EX_ITEMS and "I0H5" not in c["glyphs"]]
        cases = _same_host_reading(cases)
        # the fights only Vendetta's armour changed (2026-12-23): with it back they replay the Python == GPU values
        e = _engine("rogue", "subtlety", 5, ArmourByDamageTypeTest.OLD, "#define LVL_OFF 1\n")
        dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                 [e.glyph_mask(c["glyphs"]) for c in cases], [[c["points"][a] for a in ESC_ATTRS] for c in cases])
        self.assertGreater(len(cases), 30)
        self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])


class SirenIncoming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, siren_cl as SR

        space, items = C.full_space("siren", "Siren", SR.TALENT_NAMES)
        src = R.source_map(items)

        class Off(SR.SirenCL):
            KERNEL = "#define INC_OFF 1\n" + SR.KERNEL

        cls.on = SR.SirenCL(space, items, src, 5, None, "watershaper")
        cls.off = Off(space, items, src, 5, None, "watershaper")
        cls.zero = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                                   "mastery", "luck", "pet_damage")}

    def dps(self, engine, items=(), talents=(), glyphs=()):
        return engine.report(items, talents, glyphs, points=self.zero)

    def test_no_reader_keeps_the_fight(self) -> None:
        on, off = self.dps(self.on), self.dps(_engine("siren", "watershaper", 5, head=LEVELED))
        self.assertAlmostEqual(on["dps"], off["dps"], delta=1e-9 * off["dps"])
        self.assertEqual(on["actions"], off["actions"])

    def test_big_batch_equals_small_batches(self) -> None:
        # a big batch once overflowed the stack of the CPU driver (one huge work-group); class_cl._launch bounds it
        big = [float(v) for v in self.on.bare(10**9, 4000)[0]]
        small = [float(v) for i in range(0, 4000, 500) for v in self.on.bare(10**9 + i, 500)[0]]
        self.assertEqual(big, small)

    def test_image_hit_runs_attack_items(self) -> None:
        # the Siren's pierce hit behind the image is an attack: the Fire Orb splashes on it too, so it splashes more
        # often than she swings
        rep = self.dps(self.on, ("I07O",))
        splash = rep["sources"]["Всплеск огня"]
        self.assertGreater(rep["sources"]["Mirror Image (Siren)"], 0.0)
        self.assertGreater(splash, 0.0)

    def test_flow_of_the_ocean_speeds_summons(self) -> None:
        a, b = self.dps(self.on, talents=("I0MY",)), self.dps(self.on)
        self.assertGreater(a["sources"]["Sea Elemental"], b["sources"]["Sea Elemental"])
        self.assertGreater(a["sources"]["Mirror Image"], b["sources"]["Mirror Image"])
        self.assertEqual(a["actions"], b["actions"])

    def test_icy_quiver_reads_item_chills(self) -> None:
        self.assertGreater(self.dps(self.on, ("I0NS",), ("I0AQ",))["dps"], self.dps(self.off, ("I0NS",), ("I0AQ",))["dps"])

    def test_summon_items(self) -> None:
        self.assertGreater(self.dps(self.on, ("I0P2",))["sources"]["Dinokeeper's Warmace"], 0.0)
        self.assertGreater(self.dps(self.on, ("I0FF",))["sources"]["Shugi's Swimsuit"], 0.0)

    def test_glass_cannon_on_every_source(self) -> None:
        a, b = self.dps(self.on, glyphs=("I0JA",)), self.dps(self.on)
        for name in ("Автоатака", "Sea Elemental", "Mirror Image", "Stone Gaze", "Liquid Arrows"):
            self.assertAlmostEqual(a["sources"][name], 1.15 * b["sources"][name], delta=1e-6 * b["sources"][name])


class TidewarriorIncoming(unittest.TestCase):
    ZERO = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                           "mastery", "luck", "pet_damage")}

    @classmethod
    def setUpClass(cls) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, tidewarrior_cl as TW

        space, items = C.full_space("tidewarrior", "Tidewarrior", TW.TALENT_NAMES)
        src = R.source_map(items)

        class Off(TW.TidewarriorCL):
            KERNEL = "#define INC_OFF 1\n" + TW.KERNEL

        cls.TW = TW
        cls.on = {s: TW.TidewarriorCL(space, items, src, 5, None, s) for s in TW.SPECS}
        cls.off = {s: Off(space, items, src, 5, None, s) for s in TW.SPECS}
        cls.one = TW.TidewarriorCL(space, items, src, 1, None, "guardian")

    def rep(self, engine, items=(), talents=(), glyphs=(), **points):
        return engine.report(items, talents, glyphs, points=dict(self.ZERO, **points))

    def test_no_reader_keeps_the_fight(self) -> None:
        for spec in self.on:
            on, off = self.rep(self.on[spec]), self.rep(_engine("tidewarrior", spec, 5, head=LEVELED))
            self.assertAlmostEqual(on["dps"], off["dps"], delta=1e-9 * off["dps"])
            self.assertEqual(on["actions"], off["actions"])

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "tidewarrior.json").read_text(encoding="utf-8"))
        cases = _same_host_reading([c for c in data["cases"] if c["targets"] == 5 and c["spec"] == "guardian"])
        e = _engine("tidewarrior", "guardian", 5, head="#define INC_OFF 1\n")
        dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                 [e.glyph_mask(c["glyphs"]) for c in cases], [[c["points"][a] for a in ESC_ATTRS] for c in cases])
        self.assertGreater(len(cases), 100)
        self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])

    def test_tail_slam_formula(self) -> None:
        # level 15: STR 62 + 5, DCS 23 + 0.75 x 67 + 28 (level-ups); Tail Slam 20 + 1.4 DCS + 0.6 STR, armour 15
        rep = self.rep(self.on["guardian"])
        power = 23.0 + 0.75 * 67.0 + 28.0
        casts = sum(1 for _t, name in rep["actions"] if name == "Tail Slam")
        self.assertAlmostEqual(rep["sources"]["Tail Slam"], casts * 5 * (20.0 + 1.4 * power + 0.6 * 67.0) * ARMOR, places=6)

    def test_guardian_penetration_on_summon_attacks_only(self) -> None:
        # feared targets: the murlocs' attacks ignore 4 armour, their Amplify Damage (Spells) does not
        old = ("(attack && SP_GUARD && now < s->fear_until) ? 4.0 : 0.0", "0.0")
        a, b = (_report(_engine("tidewarrior", "guardian", 5, *e))["sources"] for e in ((), (old,)))
        self.assertGreater(a["Мурлоки"], b["Мурлоки"])
        self.assertEqual(a["Amplify Damage"], b["Amplify Damage"])

    def test_coastal_swing_is_enhanced(self) -> None:
        # ENHANCED: no crit bonus of its own, no Magical / Physical bonus, no armour of its own: 0.17 x dealt x 4 dummies
        rep = self.rep(self.on["myrmidon"], talents=("I0MO",))["sources"]
        attacks = rep["Автоатака"] + rep["Мурлоки"]
        want = 0.17 * 4 * attacks
        self.assertGreater(rep["Coastal Swing"], want)  # + the passive Tidal Strike attacks (scaled apart)
        self.assertLess(rep["Coastal Swing"], want + 0.17 * 4 * 1.5 * rep["Tidal Strike (доп. атака)"])

    def test_health_and_hit_talents(self) -> None:
        for spec in self.on:
            bare = self.rep(self.on[spec])["dps"]
            kraken = self.rep(self.on[spec], talents=("I05R",))
            self.assertGreater(kraken["sources"]["Kraken's Lair"], 0.0)
            self.assertGreater(kraken["dps"], bare)
            self.assertGreater(self.rep(self.on[spec], talents=("I0LG",))["dps"], bare)  # Wrath of Azshara
            self.assertLessEqual(self.rep(self.on[spec], talents=("I05P",))["dps"], bare)  # Ocean Shield only pays mana

    def test_pressure_reads_tentacle_stuns(self) -> None:
        a = self.rep(self.on["guardian"], talents=("I05R", "I0LJ"))["sources"]
        b = self.rep(self.on["guardian"], talents=("I0LJ",))["sources"]
        self.assertGreater(a["The One From Below"], b["The One From Below"])

    def test_treasures_count_relics(self) -> None:
        one = self.rep(self.on["myrmidon"], ("I0BB",), ("I04N",))["stats"]["mastery"]
        two = self.rep(self.on["myrmidon"], ("I0BB", "I0QN"), ("I04N",))["stats"]["mastery"]
        base = self.rep(self.on["myrmidon"], ("I0BB",))["stats"]["mastery"]
        more = self.rep(self.on["myrmidon"], ("I0BB", "I0QN"))["stats"]["mastery"]
        self.assertEqual((one - base, two - more), (18.0, 26.0))

    def test_summon_items(self) -> None:
        e = self.on["myrmidon"]
        self.assertGreater(self.rep(e, ("I0P2",))["sources"]["Dinokeeper's Warmace"], 0.0)
        self.assertGreater(self.rep(e, ("I0FF",))["sources"]["Shugi's Swimsuit"], 0.0)

    def test_glass_cannon_on_every_source(self) -> None:
        a, b = self.rep(self.on["guardian"], glyphs=("I0JA",)), self.rep(self.on["guardian"])
        for name in ("Автоатака", "Tidal Strike", "Tail Slam", "Мурлоки", "Amplify Damage", "The One From Below"):
            self.assertAlmostEqual(a["sources"][name], 1.15 * b["sources"][name], delta=1e-6 * b["sources"][name])


class TinkerIncoming(unittest.TestCase):
    """docs/tinker.md; level 15: STR 57 + 4, INT 38 + 4 without items."""

    POWER = 13.0 + 0.75 * 61.0 + 28.0
    OFF = ("#ifndef INC_OFF\n#define INC_OFF 0\n#endif\n#define MAXA", "#define INC_OFF 1\n#define MAXA")
    LEVELED = (OFF[0], "#define INC_OFF 1\n#define LVL_OFF 0\n#define MAXA")

    @staticmethod
    def rep(spec, items=(), talents=(), glyphs=(), targets=5, edit=(), **points):
        return _report(_engine("tinker", spec, targets, edit), items, talents, glyphs, **points)

    def test_no_reader_keeps_the_fight(self) -> None:
        for spec in ("engineering", "demolitions", "nanotech"):
            on, off = self.rep(spec), self.rep(spec, edit=self.LEVELED)
            self.assertAlmostEqual(on["dps"], off["dps"], delta=1e-9 * off["dps"])
            self.assertEqual(on["actions"], off["actions"])

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "tinker.json").read_text(encoding="utf-8"))
        for spec in ("engineering", "demolitions", "nanotech"):
            cases = _same_host_reading([c for c in data["cases"] if c["targets"] == 5 and c["spec"] == spec])
            e = _engine("tinker", spec, 5, self.OFF)
            dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                     [e.glyph_mask(c["glyphs"]) for c in cases],
                                     [[c["points"][a] for a in ESC_ATTRS] for c in cases])
            self.assertGreater(len(cases), 100)
            self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])

    def test_homing_missiles_are_the_heros(self) -> None:
        # Engineering: Physical Type damage of the Tinker (no Pet Damage, no Repeater Cannon); the sentries' missiles are theirs
        raw = 15.0 + 0.20 * self.POWER + 0.15 * 61.0
        rep = self.rep("engineering")
        landed = sum(1 for t, name in rep["actions"] if name == "Homing Missiles" and t + 0.15 + 1.8 < 30.0)
        self.assertAlmostEqual(rep["sources"]["Homing Missiles"], landed * 5 * raw * ARMOR, places=6)
        more = self.rep("engineering", pet_damage=20)["sources"]
        self.assertEqual(more["Homing Missiles"], rep["sources"]["Homing Missiles"])
        self.assertGreater(more["Ракеты турелей"], rep["sources"]["Ракеты турелей"])

    def test_sentry_missiles_do_not_cut_ion_grenade(self) -> None:
        # more sentry missiles (Target Locking), the same grenades
        a, b = (sum(1 for _t, n in self.rep("engineering", talents=t)["actions"] if n == "Ion Grenade") for t in ((), ("I0N8",)))
        self.assertEqual(a, b)

    def test_suicide_goblin(self) -> None:
        # bare: 5 goblins at 0 s, 5 more after 21 s, plus Master Engineer's; the explosion hits the pack, the 1 damage hit one
        s = self.rep("demolitions")["sources"]
        self.assertAlmostEqual(s["Suicide Goblin"] / s["Suicide Goblin (удар)"], 5 * (20.0 + self.POWER) / 1.0, delta=1e-6)
        self.assertGreater(s["Suicide Goblin"], 10 * 5 * (20.0 + self.POWER) * ARMOR)

    def test_napalm_is_expected(self) -> None:
        # one target, only the auto attack applies it (everything else off): the burning share stays below 1
        s = self.rep("demolitions", targets=1)
        self.assertGreater(s["sources"]["Napalm"], 0.0)
        self.assertGreater(self.rep("demolitions", talents=("I0Q3",))["sources"]["Napalm"], 1.2 * self.rep("demolitions")["sources"]["Napalm"])

    def test_ion_grenade_takes_the_nanobots_mana(self) -> None:
        a = self.rep("nanotech")["sources"]
        b = self.rep("nanotech", talents=("I0N3",))["sources"]  # Battery Pack: a larger pool, Reinforce x 1.5
        self.assertGreater(b["Ion Grenade"], a["Ion Grenade"])
        self.assertEqual(b["Наноботы"], a["Наноботы"])

    def test_nanobots_run_no_item_effects(self) -> None:
        # Shugi's Swimsuit: the sentries set it off, the nanobots (A0BZ) do not; they do take Overclocking
        old = ("  if (bot) return;", "")
        a, b = (self.rep("nanotech", ("I0FF",), edit=e)["sources"]["Shugi's Swimsuit"] for e in ((), old))
        self.assertGreater(b, 1.3 * a)
        self.assertGreater(self.rep("nanotech", talents=("I0S2",))["sources"]["Наноботы"], self.rep("nanotech")["sources"]["Наноботы"])

    def test_exosuit_is_chosen(self) -> None:
        self.assertIn("Exosuit", [n for _t, n in self.rep("nanotech")["actions"]])
        self.assertGreater(self.rep("nanotech", talents=("I0Q1",))["sources"]["Electric Discharge"], 0.0)

    def test_master_gambler_reaches_the_items(self) -> None:
        a, b = (self.rep("nanotech", ("I0BR",), t)["sources"]["Sulfuras (удар)"] for t in ((), ("I0S0",)))
        self.assertGreater(b, 1.1 * a)

    def test_glass_cannon_on_every_source(self) -> None:
        for spec in ("engineering", "demolitions", "nanotech"):
            a, b = self.rep(spec, glyphs=("I0JA",))["sources"], self.rep(spec)["sources"]
            for name, v in b.items():
                self.assertAlmostEqual(a[name], 1.15 * v, delta=1e-6 * max(v, 1.0), msg=name)

    def test_beastfury(self) -> None:
        a, b = self.rep("engineering", glyphs=("I0OH",))["sources"], self.rep("engineering")["sources"]
        self.assertAlmostEqual(a["Гоблины"], 1.25 * b["Гоблины"], delta=1e-6 * b["Гоблины"])
        self.assertEqual(a["Zap"], b["Zap"])


class WarlockIncoming(unittest.TestCase):
    """docs/warlock.md; level 15: INT 69 + 4, STR 28 + 4 without items; DCS 18 + 0.75 x INT + 28 (level-ups)."""

    INT = 73.0
    POWER = 18.0 + 0.75 * 73.0 + 28.0
    SPECS = ("demonology", "destruction", "affliction")
    OFF = ("#ifndef INC_OFF\n#define INC_OFF 0\n#endif\n#define MAXA", "#define INC_OFF 1\n#define MAXA")
    LEVELED = (OFF[0], "#define INC_OFF 1\n#define LVL_OFF 0\n#define MAXA")

    @staticmethod
    def rep(spec, items=(), talents=(), glyphs=(), targets=5, edit=(), **points):
        return _report(_engine("warlock", spec, targets, edit), items, talents, glyphs, **points)

    def test_no_reader_keeps_the_fight(self) -> None:
        for spec in self.SPECS:
            on, off = self.rep(spec), self.rep(spec, edit=self.LEVELED)
            self.assertAlmostEqual(on["dps"], off["dps"], delta=1e-9 * off["dps"])
            # Life Tap may fall elsewhere: with the health layer the Warlock also regenerates health
            strip = lambda rep: [a for a in rep["actions"] if a[1] != "Life Tap"]  # noqa: E731
            self.assertEqual(strip(on)[:6], strip(off)[:6])

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "warlock.json").read_text(encoding="utf-8"))
        for spec in self.SPECS:
            cases = _same_host_reading([c for c in data["cases"] if c["targets"] == 5 and c["spec"] == spec])
            e = _engine("warlock", spec, 5, self.OFF)
            dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                     [e.glyph_mask(c["glyphs"]) for c in cases],
                                     [[c["points"][a] for a in ESC_ATTRS] for c in cases])
            self.assertGreater(len(cases), 100)
            self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])

    def test_incinerate_is_one_magic_hit_per_target(self) -> None:
        # 8 Immolate ticks at once on every target; the first cast has neither Haunt nor Demonwrath
        rep = self.rep("destruction", talents=("I043",))
        casts = sum(1 for _t, n in rep["actions"] if n == "Summon Felguard")
        low = casts * 5 * 8.0 * (5.0 + 0.10 * self.POWER) * ARMOR
        self.assertGreaterEqual(rep["sources"]["Incinerate"], low * (1 - 1e-9))
        self.assertLess(rep["sources"]["Incinerate"], 1.4 * low)

    def test_fortitude_gives_intellect(self) -> None:
        # Acquire_Glyph: the primary attribute, 4 + 2 per level
        a, b = self.rep("affliction", glyphs=("I07B",))["sources"], self.rep("affliction")["sources"]
        self.assertGreater(a["Siphon Life"], 1.1 * b["Siphon Life"])

    def test_wrathguard_is_chaos(self) -> None:
        a, b = self.rep("destruction", talents=("I0M2",))["sources"], self.rep("destruction")["sources"]
        self.assertAlmostEqual(a["Felguard"], 1.25 * b["Felguard"], delta=1e-6 * b["Felguard"])

    def test_havoc_reads_the_haunted_targets(self) -> None:
        s = self.rep("destruction", talents=("I0M3",))["sources"]
        self.assertGreater(s["Havoc"], 0.0)
        self.assertLess(s["Havoc"], 0.12 * 5 * (s["Автоатака"] + s["Chaos Bolt"]))

    def test_affliction_has_no_backdraft(self) -> None:
        s = self.rep("affliction", talents=("I0PM", "I0TQ"))["sources"]
        self.assertEqual(s.get("Backdraft", 0.0), 0.0)
        self.assertEqual(self.rep("destruction")["sources"].get("Agony", 0.0), 0.0)

    def test_implosion_is_expected(self) -> None:
        # an imp enters with a probability: more Luck, more imps, no steps
        got = [self.rep("demonology", talents=("I040",), luck=n)["sources"]["Imp"] for n in (0, 5, 10)]
        self.assertGreater(got[1], got[0])
        self.assertGreater(got[2], got[1])

    def test_life_tap_costs_real_health(self) -> None:
        # with a reader of health (The Furnace) Life Tap is paid from the tracked health
        items = ("I0TS", "fgun")
        names = [n for _t, n in self.rep("demonology", items)["actions"]]
        self.assertIn("Haunt", names)
        self.assertGreater(self.rep("demonology", ("I0TS",))["dps"], self.rep("demonology")["dps"])

    def test_life_tap_is_damage_taken(self) -> None:
        # negm deals it: Warlord's Battlemask I0GE reads it
        a = self.rep("demonology", ("I0GE",))["dps"]
        b = self.rep("demonology", ("I0GE",), edit=("if (s.direct) taken_event(r, &s, moment, 1.0, 0.0);", ""))["dps"]
        self.assertGreaterEqual(a, b)

    def test_chaos_bolt_is_a_code_attack(self) -> None:
        # Destruction: the bolt sets off the on-attack items (Fire Orb: a splash per attack), Demonology has none
        s = self.rep("destruction", ("I0BR",))["sources"]
        self.assertGreater(s["Sulfuras (удар)"], 0.0)
        self.assertGreater(s["Chaos Bolt"], 0.0)

    def test_glass_cannon_on_every_source(self) -> None:
        for spec in self.SPECS:
            a, b = self.rep(spec, glyphs=("I0JA",))["sources"], self.rep(spec)["sources"]
            for name, v in b.items():
                self.assertAlmostEqual(a[name], 1.15 * v, delta=1e-6 * max(v, 1.0), msg=name)

    def test_beastfury(self) -> None:
        a, b = self.rep("demonology", glyphs=("I0OH",))["sources"], self.rep("demonology")["sources"]
        self.assertAlmostEqual(a["Felguard"], 1.25 * b["Felguard"], delta=1e-6 * b["Felguard"])
        self.assertEqual(a["Автоатака"], b["Автоатака"])


class WindmasterIncoming(unittest.TestCase):
    """docs/windmaster.md; level 15: AGI 62 + 4 without items; DCS 36 + 0.75 x AGI + 2 per Tornado stack."""

    AGI = 66.0
    SPECS = ("upheaval", "storm", "combat")
    OFF = ("#ifndef INC_OFF\n#define INC_OFF 0\n#endif\n#define MAXA", "#define INC_OFF 1\n#define MAXA")
    LEVELED = (OFF[0], "#define INC_OFF 1\n#define LVL_OFF 0\n#define MAXA")

    @staticmethod
    def rep(spec, items=(), talents=(), glyphs=(), targets=5, edit=(), **points):
        return _report(_engine("windmaster", spec, targets, edit), items, talents, glyphs, **points)

    def test_no_reader_keeps_the_fight(self) -> None:
        for spec in self.SPECS:
            on, off = self.rep(spec), self.rep(spec, edit=self.LEVELED)
            self.assertAlmostEqual(on["dps"], off["dps"], delta=1e-9 * off["dps"])
            self.assertEqual(on["actions"], off["actions"])

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "windmaster.json").read_text(encoding="utf-8"))
        for spec in self.SPECS:
            cases = _same_host_reading([c for c in data["cases"] if c["targets"] == 5 and c["spec"] == spec])
            e = _engine("windmaster", spec, 5, self.OFF)
            dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                     [e.glyph_mask(c["glyphs"]) for c in cases],
                                     [[c["points"][a] for a in ESC_ATTRS] for c in cases])
            self.assertGreater(len(cases), 100)
            self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])

    def test_windstorm_ticks(self) -> None:
        # Storm, 4 s form, tick 0.5 s: (3 + 7 x 15 + 0.6 AGI + 0.2 DCS) x 1.05 x 0.5; Raging Storm x 1.12 and 15% to strike twice
        a, b = self.rep("storm")["sources"], self.rep("storm", talents=("I0L5",))["sources"]
        self.assertAlmostEqual(b["Windstorm"], 1.12 * 1.15 * a["Windstorm"], delta=1e-6 * b["Windstorm"])
        casts = sum(1 for t, n in self.rep("storm")["actions"] if n == "Windstorm" and t < 25.0)
        low = (108.0 + 0.6 * self.AGI + 0.2 * (36.0 + 0.75 * self.AGI)) * 1.05 * 0.5 * ARMOR
        self.assertGreater(a["Windstorm"], casts * 8 * 5 * low)
        self.assertLess(a["Windstorm"], (casts + 1) * 8 * 5 * 1.1 * low)

    def test_upheaval_casts_windstorm_again_in_the_form(self) -> None:
        rep = self.rep("upheaval")
        casts = [t for t, n in rep["actions"] if n == "Windstorm"]
        self.assertGreater(len(casts), 5)  # without the resets: 12 s, three casts
        self.assertTrue(any(3.0 < b - a < 4.2 for a, b in zip(casts, casts[1:])), casts)
        # Tornado is not locked in the form O01K
        self.assertTrue(any(n == "Tornado" and any(c < t < c + 4.0 for c in casts) for t, n in rep["actions"]))

    def test_upheaval_is_smooth_in_luck(self) -> None:
        dps = [self.rep("upheaval", luck=n)["dps"] for n in range(0, 13, 3)]
        for x, y in zip(dps, dps[1:]):  # four stratified runs: a small step back is possible
            self.assertGreater(y, 0.998 * x)
        self.assertGreater(dps[-1], 1.01 * dps[0])

    def test_attack_items_reach_piercing_gust(self) -> None:
        # Piercing Gust: attacks of the form, their code attacks set off Sulfuras' echo
        a, b = (self.rep("upheaval", ("I0BR",), talents)["sources"] for talents in ((), ("I0DK",)))
        self.assertGreater(b["Sulfuras (удар)"], 1.5 * a["Sulfuras (удар)"])

    def test_hurricane_does_not_chain_cyclones(self) -> None:
        # Combat: Hurricane's Cyclones are melee attacks, they do not start another Cyclone
        a, b = self.rep("combat")["sources"], self.rep("combat", talents=("I03R",))["sources"]
        self.assertGreater(b["Cyclone (атаки)"], 0.0)
        self.assertLess(b["Cyclone"], a["Cyclone"])

    def test_storm_cloud_evades_and_feeds_wind_shift(self) -> None:
        # the dummies' attacks miss for 0.6 s after each Storm Cloud: Wind Shift again
        on, off = self.rep("combat", talents=("I09N",)), self.rep("combat", talents=("I09N",), edit=self.OFF)
        self.assertGreater(on["dps"], 1.01 * off["dps"])

    def test_wintergrasp_only_with_a_health_reader(self) -> None:
        self.assertAlmostEqual(self.rep("combat", talents=("I03S",))["dps"], self.rep("combat")["dps"], delta=1e-6)
        a, b = (self.rep("combat", ("I05V",), talents)["dps"] for talents in ((), ("I03S",)))
        self.assertGreater(b, a)

    def test_glass_cannon_on_every_source(self) -> None:
        for spec in self.SPECS:
            a, b = self.rep(spec, glyphs=("I0JA",))["sources"], self.rep(spec)["sources"]
            for name, v in b.items():
                self.assertAlmostEqual(a[name], 1.15 * v, delta=1e-6 * max(v, 1.0), msg=name)


class WitchDoctorIncoming(unittest.TestCase):
    """docs/witch_doctor.md; level 15: INT 64 + 4, AGI 31 + 4 without items; DCS 11 + 0.75 x INT."""

    INT, AGI = 68.0, 35.0
    POWER = 11.0 + 0.75 * 68.0 + 28.0
    SPECS = ("voodoo", "poison")
    OFF = ("#ifndef INC_OFF\n#define INC_OFF 0\n#endif\n#define MAXA", "#define INC_OFF 1\n#define MAXA")
    LEVELED = (OFF[0], "#define INC_OFF 1\n#define LVL_OFF 0\n#define MAXA")

    @staticmethod
    def rep(spec, items=(), talents=(), glyphs=(), targets=5, edit=(), **points):
        return _report(_engine("witch_doctor", spec, targets, edit), items, talents, glyphs, **points)

    def test_no_reader_keeps_the_fight(self) -> None:
        for spec in self.SPECS:
            on, off = self.rep(spec), self.rep(spec, edit=self.LEVELED)
            # only Noxious Venom and Toxic Bite (MAGIC) differ: they lost their armour factor
            for name in off["sources"]:
                want = off["sources"][name] / (ARMOR if name in ("Noxious Venom", "Toxic Bite") else 1.0)
                self.assertAlmostEqual(on["sources"].get(name, 0.0), want, delta=1e-9 * off["dps"] * 30.0, msg=name)
            self.assertEqual(on["actions"], off["actions"])

    def test_inc_off_replays_part_a_fixtures(self) -> None:
        import json
        from pathlib import Path

        from sunken_sim.esc import ESC_ATTRS

        data = json.loads((Path(__file__).resolve().parent / "fixtures" / "witch_doctor.json").read_text(encoding="utf-8"))
        for spec in self.SPECS:
            cases = _same_host_reading([c for c in data["cases"] if c["targets"] == 5 and c["spec"] == spec])
            e = _engine("witch_doctor", spec, 5, self.OFF)
            dps, _g, status = e.pick([e.picks_of(c["items"]) for c in cases], [e.talent_mask(c["talents"]) for c in cases],
                                     [e.glyph_mask(c["glyphs"]) for c in cases],
                                     [[c["points"][a] for a in ESC_ATTRS] for c in cases])
            self.assertGreater(len(cases), 100)
            self.assertEqual([c["items"] for c, d, s in zip(cases, dps, status) if s or float(d).hex() != c["dps"]], [])

    def test_plague_toad(self) -> None:
        # a toad per enemy, each deals 1 / N of 80 + 1.65 INT to the whole pack
        rep = self.rep("voodoo")
        landed = sum(1 for t, n in rep["actions"] if n == "Plague Toad" and t + 0.5 < 30.0)
        self.assertAlmostEqual(rep["sources"]["Plague Toad"], landed * 5 * (80.0 + 1.65 * self.INT) * ARMOR, places=6)
        # Potency on every one of the N hits
        more = self.rep("voodoo", potency=10)["sources"]["Plague Toad"] - rep["sources"]["Plague Toad"]
        self.assertAlmostEqual(more, landed * 5 * 5 * 5.0 * ARMOR, places=6)

    def test_fortitude_gives_intellect(self) -> None:
        a, b = self.rep("voodoo", glyphs=("I07B",))["sources"], self.rep("voodoo")["sources"]
        self.assertAlmostEqual(a["Plague Toad"] / b["Plague Toad"], (80.0 + 1.65 * (self.INT + 34)) / (80.0 + 1.65 * self.INT),
                               delta=1e-9)

    def test_possessed_soul_copies_the_median_monster(self) -> None:
        rep = self.rep("voodoo")
        starts = [t + 0.15 for t, n in rep["actions"] if n == "Soul Possession"]
        hits = sum(1 for s in starts for k in range(10) if s + 1.3 * k < min(30.0, s + 12.0))
        self.assertAlmostEqual(rep["sources"]["Одержимая душа"], hits * 110.0 * 0.5 * ARMOR, places=6)

    def test_poison_ward_only_in_poison(self) -> None:
        self.assertEqual(self.rep("voodoo")["sources"].get("Poison Ward", 0.0), 0.0)
        a, b = self.rep("poison")["sources"], self.rep("poison", talents=("I0AK",))["sources"]
        self.assertGreater(a["Кобры"], 0.0)
        self.assertGreater(b["Poison Ward"], a["Poison Ward"])  # Venom Rush: more procs from the units

    def test_tribal_warding_speeds_the_attacks(self) -> None:
        rep = self.rep("voodoo", talents=("I012",))
        self.assertIn("Voodoo Ward", [n for _t, n in rep["actions"]])
        self.assertGreater(rep["sources"]["Автоатака"], 1.05 * self.rep("voodoo")["sources"]["Автоатака"])

    def test_poison_dart_is_a_code_attack(self) -> None:
        # it sets off the on-attack items (Sulfuras' echo) and is not Blood Violence's damage
        a, b = (self.rep("voodoo", ("I0BR",), talents)["sources"] for talents in ((), ("I0FN",)))
        self.assertGreater(b["Sulfuras (удар)"], 1.2 * a["Sulfuras (удар)"])

    def test_hex_counts_the_items_debuffs(self) -> None:
        # Dark Ranger's Longbow curses: one more buff for Hex
        a = self.rep("voodoo", ("I0NS",), ("I0M8",))["sources"]["Plague Toad"]
        b = self.rep("voodoo", ("I0NS",), ("I0M8",), edit=self.OFF)["sources"]["Plague Toad"]
        self.assertGreaterEqual(a, b)

    def test_glass_cannon_on_every_source(self) -> None:
        for spec in self.SPECS:
            a, b = self.rep(spec, glyphs=("I0JA",))["sources"], self.rep(spec)["sources"]
            for name, v in b.items():
                self.assertAlmostEqual(a[name], 1.15 * v, delta=1e-6 * max(v, 1.0), msg=name)

    def test_beastfury(self) -> None:
        a, b = self.rep("voodoo", glyphs=("I0OH",))["sources"], self.rep("voodoo")["sources"]
        self.assertAlmostEqual(a["Vile Spider"], 1.25 * b["Vile Spider"], delta=1e-6 * b["Vile Spider"])
        self.assertEqual(a["Plague Toad"], b["Plague Toad"])


class RogueSulfurasSpellCrit(unittest.TestCase):
    def test_splash_crits_with_a_spell_crit_item(self) -> None:
        from farm import runner as R
        from farm.hybrid import class_cl as C, rogue_cl as RG

        space, items = C.full_space("rogue", "Rogue", RG.TALENT_NAMES)
        e = RG.RogueCL(space, items, R.source_map(items), 5, None, "subtlety")
        zero = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                               "mastery", "luck", "pet_damage")}
        low = e.report(("I0BR", "I04F"), points=zero)
        high = e.report(("I0BR", "I04F"), points=dict(zero, crit=20))
        self.assertGreater(high["sources"]["Sulfuras"], low["sources"]["Sulfuras"])


_CACHE: dict = {}


LEVELED = "#define INC_OFF 1\n#define LVL_OFF 0\n"  # no incoming layer, but the damage, mana and health of the level-ups


def _engine(hero: str, spec: str, targets: int, edit: tuple = (), head: str = ""):
    """The hero's engine; edit: (old, new) texts of the kernel source replaced to switch one mechanic off; head: defines."""
    import importlib

    from farm import runner as R
    from farm.hybrid import class_cl as C
    from farm.catalog import with_pieces
    from farm.hybrid.test_fixtures import ENGINES
    from sunken_sim import library

    key = (hero, spec, targets, edit, head)
    if key not in _CACHE:
        class_name, modname, clsname = ENGINES[hero]
        mod = importlib.import_module(modname)
        space, items = C.full_space(hero, class_name, mod.TALENT_NAMES)
        # frozen fights also wear the codes the pools leave out
        space, items = with_pieces(space, items, {*library.ARCPOWER, *library.SHOP_FORMS})
        base = getattr(mod, clsname)
        if edit:
            if base.KERNEL.count(edit[0]) != 1:
                raise ValueError(f"{hero}: {edit[0]!r}")
            base = type("Edited", (base,), {"KERNEL": base.KERNEL.replace(*edit)})
        if head:
            base = type("Headed", (base,), {"KERNEL": head + base.KERNEL})
        _CACHE[key] = base(space, items, R.source_map(items), targets, None, spec)
    return _CACHE[key]


def _report(engine, items=(), talents=(), glyphs=(), **points):
    zero = {a: 0 for a in ("health", "mana", "healing_power", "haste", "attack_speed", "damage", "crit", "potency",
                           "mastery", "luck", "pet_damage")}
    return engine.report(tuple(items), tuple(talents), tuple(glyphs), points=dict(zero, **points))


class MapItemFixes(unittest.TestCase):
    """2026-12-23, every class: ESC health / healing points, the Health line, Attack_Increase items, the item effects of
    code attacks, the summon items (docs/defense-model.md)."""

    AUTO = "Автоатака"

    def test_health_line(self) -> None:
        from farm.hybrid.class_cl import health_lines

        self.assertEqual(health_lines("+330 Health\n+15 Health per second"), [330.0])
        self.assertEqual(health_lines("+4 Health per second\n+9 Health per Second"), [])

    def test_health_points(self) -> None:
        # Outbreak and the health-based spells of the Death Knight; Blood Fury's agility from max health (Berserker)
        for hero, spec in (("death_knight", "blood"), ("berserker", "headhunter")):
            e = _engine(hero, spec, 5)
            self.assertGreater(_report(e, health=20)["dps"], _report(e)["dps"], hero)

    def test_healing_points(self) -> None:
        # Bloodlord's Regalia bursts for the healing it stored
        e = _engine("paladin", "holy", 5)
        a, b = _report(e, ("I05V",), healing_power=20)["sources"], _report(e, ("I05V",))["sources"]
        self.assertEqual([k for k in a if a[k] > b[k] * (1.0 + 1e-9)], ["Bloodlord's Regalia"])

    def test_aruzal_only_on_attacks(self) -> None:
        old = "target_hp(now) <= 0.25) d += 0.18;"
        for hero, spec in (("mage", "frost"), ("priest", "shadow"), ("druid", "balance"), ("death_knight", "frost"),
                           ("paladin", "retribution")):
            on = _report(_engine(hero, spec, 5), ("I052",))["sources"]
            off = _report(_engine(hero, spec, 5, (old, "target_hp(now) <= 0.25) d += 0.0;")), ("I052",))["sources"]
            for name in off:
                if name == self.AUTO:
                    self.assertGreater(on[name], off[name], hero)
                    self.assertLess(on[name], 1.18 * off[name], hero)
                else:
                    self.assertAlmostEqual(on[name], off[name], delta=1e-9 * off[name] + 1e-9, msg=f"{hero} {name}")

    def test_rexxar_not_on_the_hero(self) -> None:
        # the aura A0EX skips heroes: a class without summons only gets the stat lines
        from sunken_sim import library

        item = {it.rawcode: it for it in library.load_items()}
        self.assertEqual((item["I04A"].auto_pct, item["I0BB"].auto_pct, item["ratc"].auto_pct), (0.0, 0.10, 0.08))

    def test_attacks_have_no_damage_type(self) -> None:
        # + 50% Magical and Physical Type damage: the auto attacks do not change
        from farm.hybrid.test_fixtures import ENGINES
        import importlib
        import re

        for hero, spec in (("berserker", "headhunter"), ("death_knight", "frost"), ("demon_hunter", "havoc"),
                           ("dragon_sentinel", "ruby"), ("druid", "balance"), ("feral_druid", "savage"),
                           ("hunter", "marksmanship"), ("mage", "frost"), ("monk", "windwalker"),
                           ("necromancer", "essence"), ("paladin", "retribution"), ("priest", "shadow"),
                           ("shaman", "elemental"), ("warrior", "arms"), ("rogue", "combat"), ("siren", "sharpshooter"),
                           ("tidewarrior", "myrmidon"), ("tinker", "engineering"),
                           ("warlock", "destruction"), ("windmaster", "combat"),
                           ("witch_doctor", "poison")):
            mod = importlib.import_module(ENGINES[hero][1])
            kernel = getattr(mod, ENGINES[hero][2]).KERNEL
            line = re.search(r"\n.*r->(?:magic_add|mag_sum) = .*", kernel).group(0)
            more = re.sub(r"= (magic_add|phys_add|mag_sum|phys_sum|phy_sum);", r"= \1 + 0.5;", line)
            on = _report(_engine(hero, spec, 5, (line, more)))["sources"]
            off = _report(_engine(hero, spec, 5))["sources"]
            self.assertAlmostEqual(on[self.AUTO], off[self.AUTO], delta=1e-9 * off[self.AUTO], msg=hero)
            self.assertGreater(sum(on.values()), 1.05 * sum(off.values()), hero)

    def test_class_effects_on_code_attacks(self) -> None:
        """PreDamage_Heroes / OnDamage_Heroes run on every IsDamageAttack: the hook cls_on_code (own code attacks the class
        did not handle, the Sulfuras echo, the Deathblade's stab) on and off."""
        off = ("    cls_on_code(r, s, t, when, p - stab, e, stab, share, extra);\n", "")
        sulf = ("I0BR",)
        for hero, spec, items, talents, source in (
            ("berserker", "headhunter", (), ("I0LO", "I0PF"), "Venomous Axes"),
            ("berserker", "headhunter", (), ("I0LO", "I0PG"), "Way of the Snake"),
            ("demon_hunter", "havoc", sulf, (), "Immolation Aura"),
            ("necromancer", "essence", sulf, (), "Grim Scythe (пассив)"),
            ("shaman", "enhancement", sulf, (), "Lesser Chain Lightning"),
            ("warrior", "arms", sulf, (), "Whirlwind (cleave)"),
            ("hunter", "marksmanship", (), (), "Marksmanship"),
        ):
            on, no = (_report(_engine(hero, spec, 5, *e), items, talents)["sources"] for e in ((), (off,)))
            self.assertGreater(on[source], no[source], (hero, source))

    def test_echo_never_crits(self) -> None:
        # ENHANCED damage skips the crit roll: no Silent Messenger attack speed from the echo
        text = "ap_attack_w(&s->ap, when, (echo == 1) ? 0.0 : chance, n);"
        from farm.hybrid.incoming_cl import INC_C1

        self.assertEqual(INC_C1.count(text), 1)

    def test_beastfury_in_the_pools(self) -> None:
        from farm.top import GLYPH_INCLUDE

        for hero, spec, talent in (("death_knight", "unholy", "I03W"), ("druid", "balance", "I0P7"),
                                   ("druid", "restoration", "I0P7"), ("mage", "frost", "I0UP"), ("mage", "fire", "I0NZ"),
                                   ("shaman", "enhancement", "I0ME"), ("shaman", "restoration", "I0ME"),
                                   *((h, s, None) for h, ss in (
                                       ("hunter", ("marksmanship", "beast_mastery", "survival")),
                                       ("necromancer", ("bone", "blood", "essence")),
                                       ("siren", ("sharpshooter", "watershaper", "seagrace")),
                                       ("tidewarrior", ("myrmidon", "guardian")),
                                       ("tinker", ("engineering", "demolitions", "nanotech")),
                                       ("warlock", ("demonology", "destruction", "affliction")),
                                       ("witch_doctor", ("voodoo", "poison"))) for s in ss)):
            self.assertIn("I0OH", GLYPH_INCLUDE[hero, spec])
            e = _engine(hero, spec, 5)
            t = (talent,) if talent else ()
            self.assertGreater(_report(e, (), t, ("I0OH",))["dps"], _report(e, (), t)["dps"], (hero, spec))

    def test_items_on_code_attacks(self) -> None:
        # the whole inc_code off: only the item sources differ
        off = ("  if (INC_OFF || !s->ca_on || n <= 0.0 || when >= FIGHT) return;", "  if (1) return;")
        for hero, spec, talents in (("warrior", "arms", ()), ("rogue", "combat", ()), ("berserker", "headhunter", ("I0LO",)),
                                    ("demon_hunter", "havoc", ()), ("hunter", "survival", ()),
                                    ("necromancer", "essence", ())):
            on, no = (_report(e, ("I07O",), talents) for e in (_engine(hero, spec, 5), _engine(hero, spec, 5, off)))
            more = {k for k in on["sources"] if on["sources"][k] > no["sources"].get(k, 0.0) * (1.0 + 1e-9)}
            # Vendetta, the Corpse Explosion passive and the Fury of the Demon Hunter read the extra damage; the code attacks
            # of the Berserker and the Hunter run class effects too (test_class_effects_on_code_attacks)
            if hero in ("warrior", "rogue"):
                self.assertLessEqual(more - {"Vendetta"}, {"Всплеск огня"}, (hero, more))
            self.assertIn("Всплеск огня", more, hero)
        on, no = (_report(e, ("I0BR",)) for e in (_engine("warrior", "arms", 5), _engine("warrior", "arms", 5, off)))
        # Bloodthirst's strike echoes too (the splash waits for a cast: the same count)
        self.assertGreater(on["sources"]["Sulfuras (удар)"], no["sources"]["Sulfuras (удар)"])

    SUMMONS = (("druid", "balance", ("I0P7",), "Treants", 12.0), ("death_knight", "unholy", ("I0CS",), "Army of the Dead", 0.0),
               ("shaman", "enhancement", (), "Feral Spirit", 0.0), ("mage", "fire", (), "Hydra", 0.0),
               ("hunter", "beast_mastery", (), "Grylls", 0.0), ("necromancer", "bone", (), "Skeletal Warrior", 0.0))

    def test_pet_damage_points(self) -> None:
        # x (1 + 1.5% per point) on every summon
        for hero, spec, talents, name, _raw in self.SUMMONS:
            e = _engine(hero, spec, 1)
            a, b = _report(e, (), talents, pet_damage=10)["sources"], _report(e, (), talents)["sources"]
            key = next((k for k in b if name in k and b[k] > 0.0), None) or max(
                b, key=lambda k: a[k] / b[k] if b[k] else 0.0)
            self.assertAlmostEqual(a[key], 1.15 * b[key], delta=1e-6 * b[key], msg=f"{hero} {key}")

    def test_glass_cannon_on_summons(self) -> None:
        for hero, spec, talents, name, _raw in self.SUMMONS:
            e = _engine(hero, spec, 1)
            a, b = _report(e, (), talents, ("I0JA",))["sources"], _report(e, (), talents)["sources"]
            for k in b:
                if b[k] > 0.0:
                    self.assertAlmostEqual(a[k], 1.15 * b[k], delta=1e-6 * b[k], msg=f"{hero} {k}")

    def test_mark_of_the_wild_treants(self) -> None:
        # (12 + 4 Potency) x (1 + 16% Pet Damage) x (1 + 0.18) x (1 + 7% crit x 1.0) against 12
        e = _engine("druid", "balance", 1)
        a, b = _report(e, ("I06B",), ("I0P7",))["sources"]["Treants"], _report(e, (), ("I0P7",))["sources"]["Treants"]
        self.assertAlmostEqual(a / b, (12.0 + 4.0) / 12.0 * 1.16 * 1.18 * 1.07, delta=1e-9)

    def test_summon_attack_speed_items(self) -> None:
        for hero, spec, talents, name, _raw in self.SUMMONS:
            e = _engine(hero, spec, 1)
            base = _report(e, (), talents, pet_damage=10)["sources"]
            fast = _report(e, ("I0GQ",), talents)["sources"]  # + 15% Pet Damage, + 25% attack speed
            grew = max((fast[k] / base[k] for k in base if base[k] > 0.0 and k in fast), default=0.0)
            self.assertGreater(grew, 1.1, hero)


class ArmourByDamageTypeTest(unittest.TestCase):
    """The engine takes armour off DAMAGE_TYPE_NORMAL only, the map off DISEASE (docs/defense-model.md): every class
    against the same kernel with the armour put back on ENHANCED and MAGIC damage."""

    OLD = ("#define INC_NO_ARMOUR (!INC_OFF)", "#define INC_NO_ARMOUR 0")
    # code -> its source; Black Raven, Shield of Death, the Sulfuras echo
    FREE = (("I0HR", "Black Raven"), ("I0B5", "Shield of Death"), ("I0BR", "Sulfuras (удар)"))

    def test_armour_free_sources(self) -> None:
        # the kernels differ in how item_dmg reaches the armour; all 21 classes passed on 2026-12-23
        for hero, spec in (("berserker", "fury"), ("demon_hunter", "havoc"), ("dragon_sentinel", "emerald"),
                           ("druid", "balance"), ("mage", "arcane"), ("rogue", "combat"), ("witch_doctor", "poison")):
            new, old = _engine(hero, spec, 1), _engine(hero, spec, 1, self.OLD)
            for code, name in self.FREE:
                a, b = (_report(e, (code,))["sources"].get(name, 0.0) for e in (new, old))
                self.assertGreater(b, 0.0, (hero, name))
                # 1 / m(15) = 1.6, a little less where the class lowers the armour itself
                self.assertGreater(a / b, 1.35, (hero, name))
                self.assertLess(a / b, 1.6 * (1.0 + 1e-9), (hero, name))
            # NORMAL (the Fire Orb splash) and DISEASE (Sigil of Al'ar) damage keep the armour
            a, b = (_report(e, ("I07O", "I09E"))["sources"] for e in (new, old))
            for name in ("Всплеск огня", "Sigil of Al'ar"):
                if b.get(name):
                    self.assertAlmostEqual(a[name] / b[name], 1.0, delta=0.02, msg=(hero, name))



class ItemEffectsTest(unittest.TestCase):
    """2026-12-23: the item effects behind the stats (docs/defense-model.md, "Item effects") against the map's formulas.
    Bare fights: no crit on spells, no pool, armour 15."""

    def src(self, rep, key):
        from farm.hybrid.incoming_cl import EX_SOURCES

        return rep["sources"].get(EX_SOURCES["ACPSTUR".index(key)], 0.0)

    def test_every_class_counts_a_periodic_item(self) -> None:
        """Arcane Ring: 20 + Potency spell damage every 0.5 s (59 ticks in 30 s), no armour."""
        from farm.hybrid.test_fixtures import ENGINES

        for hero in ("tidewarrior", "druid", "monk"):
            import importlib

            spec = list(importlib.import_module(ENGINES[hero][1]).SPECS)[0]
            rep = _report(_engine(hero, spec, 5), ["I029"])
            self.assertAlmostEqual(self.src(rep, "P"), 59 * (20.0 + rep["stats"]["potency"]), places=6, msg=hero)

    def test_immolation_is_one_ability(self) -> None:
        """The four immolation items carry one ability A0KH: 20 per second to every dummy, whatever their number."""
        e = _engine("tidewarrior", "myrmidon", 5)
        for items in (["sor8"], ["sor8", "I0IO", "I0DR"]):
            rep = _report(e, items)
            self.assertAlmostEqual(self.src(rep, "P"), 29 * 5 * (20.0 + rep["stats"]["potency"]), places=6)

    def test_dread_aura_and_claw_of_soggoth(self) -> None:
        """- 2 armour around the hero (two auras do not stack), - 5 on the attacked dummy."""
        one = _engine("tidewarrior", "myrmidon", 1)
        off = _engine("tidewarrior", "myrmidon", 1, ("  r->x_arm_on = (r->x_arm0 + r->x_arm) > 0.0;", "  r->x_arm_on = 0;"))
        m = lambda a: 1.0 / (1.0 + 0.04 * a)
        for items, armour in ((["I0IA"], 13.0), (["I0IA", "I0NF"], 13.0), (["I0DE"], 10.0), (["I0DE", "I007", "I0IA"], 5.0)):
            a, b = (_report(x, items)["sources"]["Tail Slam"] for x in (one, off))
            self.assertAlmostEqual(a / b, m(armour) / m(15.0), places=9, msg=str(items))

    def test_dread_aura_in_every_class(self) -> None:
        """The armour debuff reaches the armour factor of every kernel: the auto attack grows by m(13) / m(15)."""
        import importlib

        from farm.hybrid.test_fixtures import ENGINES

        for hero, (_n, modname, _c) in ENGINES.items():
            spec = list(importlib.import_module(modname).SPECS)[0]
            on = _engine(hero, spec, 5)
            off = _engine(hero, spec, 5, ("  r->x_arm_on = (r->x_arm0 + r->x_arm) > 0.0;", "  r->x_arm_on = 0;"))
            a, b = (_report(x, ["I0IA"])["sources"] for x in (on, off))
            ratio = a["Автоатака"] / b["Автоатака"]
            # more where the class lowers the armour itself (Wisp Guardian - 3, Serpent Sting - 4, Haunt - 2, ...)
            self.assertGreater(ratio, 1.6 / 1.52 - 1e-9, hero)
            self.assertLess(ratio, 1.32 / 1.24, hero)

    def test_void_hunter(self) -> None:
        """+ 25% on the marked dummy 0, x 0.95 on the others."""
        for hero, spec, name in (("tidewarrior", "myrmidon", "Tail Slam"), ("warrior", "arms", "Whirlwind")):
            edit = ("    if (X3(r, X3_I02N) && i == 0) d += 0.25;", "    if (0) d += 0.25;")
            got = [_report(_engine(hero, spec, 1, x), ["I02N"])["sources"][name] for x in ((), edit)]
            self.assertAlmostEqual(got[0] / got[1], 1.25, places=9)

    def test_endurance_aura_does_not_stack(self) -> None:
        e = _engine("tidewarrior", "myrmidon", 5)
        base = _report(e, ["I0TY"])["stats"]["attack_speed"]
        self.assertAlmostEqual(_report(e, ["I0TY", "nflg"])["stats"]["attack_speed"]
                               - _report(e, ["nflg"])["stats"]["attack_speed"], base - _report(e, [])["stats"]["attack_speed"] - 0.12,
                               places=9)

    def test_thunder_glyph_and_mantle(self) -> None:
        """18% x Luck per cast: 35 + 2 x primary to every dummy (untyped, armour); I08T and the glyph are one roll."""
        e = _engine("tidewarrior", "myrmidon", 5)
        rep = _report(e, (), (), ["I0H5"])
        casts = len(rep["actions"])
        self.assertAlmostEqual(self.src(rep, "C"), casts * 0.18 * 5 * (35.0 + 2.0 * rep["stats"]["str"]) * ARMOR, places=6)
        a, b = self.src(_report(e, ["I08T"]), "C"), self.src(_report(e, ["I08T"], (), ["I0H5"]), "C")
        self.assertAlmostEqual(a, b, places=9)

    def test_thorims_hand_multiplies_for_intelligence_heroes(self) -> None:
        """PreDamage_Dummies n06E: + 0.40 x DCS for Agility and Strength heroes, x (0.40 x DCS) for the Intelligence one."""
        rep = _report(_engine("warlock", "destruction", 5), ["I0IQ"])
        twin = _report(_engine("tidewarrior", "myrmidon", 5), ["I0IQ"])
        self.assertGreater(self.src(rep, "A"), 5 * self.src(twin, "A"))

    def test_convergence_of_fates(self) -> None:
        """- 1.5 s on base cooldowns of 10 s and more only: Call of the Sea 10, Tail Slam 9."""
        e = _engine("tidewarrior", "myrmidon", 1, ("  return (X4(r, X4_I07L) ? 1.5 : 0.0)", "  return (X4(r, X4_I07L) ? 9.4 : 0.0)"))
        few = [n for _t, n in _report(_engine("tidewarrior", "myrmidon", 1), ["I07L"])["actions"]]
        many = [n for _t, n in _report(e, ["I07L"])["actions"]]
        self.assertGreater(many.count("The One From Below"), few.count("The One From Below"))

    # ---- 2026-12-24: the Use buttons, Arc Striking, Renewal, Class Mastery, the second audit ----
    def test_use_wave_in_every_class(self) -> None:
        """Trident of Atal'ai / Drough's Scimitar: 300 native spell damage to every dummy, once (one ability, 50 s)."""
        import importlib

        from farm.hybrid.test_fixtures import ENGINES

        for hero, (_n, modname, _c) in ENGINES.items():
            e = _engine(hero, list(importlib.import_module(modname).SPECS)[0], 5)
            got = [self.src(_report(e, items), "P") for items in (["I01R"], ["I01R", "I0F8"])]
            self.assertGreater(got[0], 1500.0 - 1e-6, hero)  # more with the class's own multipliers
            self.assertLess(got[0], 1500.0 * 1.35, hero)
            self.assertLess(got[1], 1500.0 * 1.35, hero)

    def test_frozen_crystal_and_stormwarden(self) -> None:
        e = _engine("tidewarrior", "myrmidon", 5)
        self.assertAlmostEqual(self.src(_report(e, ["I0DQ"]), "P"), 200.0 + 4 * 100.0, places=6)
        rep = _report(e, ["I094"])
        self.assertAlmostEqual(self.src(rep, "P"), 5 * 0.30 * rep["stats"]["mana_max"] * ARMOR, places=6)

    def test_item_summons(self) -> None:
        """nnwl 45 + 1d5 every 1.2 s; four nmtw of 32 every 1.4 s with a 30% cleave on the four others."""
        def hits(gap):
            n, at = 0, gap
            while at < 30.0 - 1e-6:
                n, at = n + 1, at + gap
            return n

        e = _engine("tidewarrior", "myrmidon", 5)
        rep = _report(e, ["I02P"])
        self.assertAlmostEqual(self.src(rep, "U"), hits(1.2) * (48.0 + rep["stats"]["potency"]) * ARMOR, places=6)
        self.assertAlmostEqual(self.src(_report(e, ["rots"]), "U"), hits(1.4) * 4 * 32.0 * ARMOR * (1.0 + 4 * 0.30), places=6)

    def test_pain_aura_reads_the_timed_attack_damage(self) -> None:
        """10 + 0.15 x DCS Physical every 1.25 s, three times to one dummy; Northsea Anchor: DCS x 1.5 in 0-8 and 20-28 s."""
        for items in (["I07K"], ["I07K", "I0EQ"]):
            rep = _report(_engine("tidewarrior", "myrmidon", 1), items)
            st = rep["stats"]
            dcs = 23.0 + 0.75 * st["str"] + st["damage"]
            want = 0.0
            for k in range(1, 24):
                at = 1.25 * k
                x = dcs * (1.5 if "I0EQ" in items and (at < 8.0 or 20.0 <= at < 28.0) else 1.0)
                want += 3.0 * (10.0 + 0.15 * x + st["potency"]) * 1.13 * ARMOR
            self.assertAlmostEqual(self.src(rep, "P"), want, places=6, msg=str(items))

    def test_earthshaper(self) -> None:
        """Every 4 s 30 + 1.5 x DCS Physical; a cast - 1 s (- 2 s Physical), one that ends the wait shortens the next one."""
        from farm.hybrid.incoming_cl import SPELLS

        e = _engine("tidewarrior", "myrmidon", 5)
        rep = _report(e, ["I0AL"])
        st, names = rep["stats"], list(e.ACTION_NAMES)
        nxt, per, n = 4.0, 4.0, 0
        for at, name in list(rep["actions"]) + [(30.0, None)]:
            while nxt < min(at, 30.0):
                n, nxt, per = n + 1, nxt + per, 4.0
            if name is None:
                break
            cut = 2.0 if "P" in SPELLS["tidewarrior"][names.index(name)].split()[0] else 1.0
            if nxt - at <= cut:
                nxt, per = at + 0.01, 4.0 - (cut - 0.01)
            else:
                nxt -= cut
        hit = (30.0 + 1.5 * (23.0 + 0.75 * st["str"] + st["damage"])) * 1.10 * ARMOR
        self.assertAlmostEqual(self.src(rep, "P") / hit, n, places=6)

    def test_orb_of_unstable_magic(self) -> None:
        """Every third Magical cast: 0.20 x primary per second of the three base cooldowns (Tail Slam: 9 s)."""
        rep = _report(_engine("tidewarrior", "myrmidon", 5), ["I04J"])
        n = sum(name == "Tail Slam" for _t, name in rep["actions"]) // 3
        self.assertGreater(n, 0)
        self.assertAlmostEqual(self.src(rep, "C"), n * 0.20 * 27.0 * rep["stats"]["str"] * 1.10 * ARMOR, places=6)

    def test_springheaven(self) -> None:
        """A spell on a friendly hero (Serpentine Fury on the Tidewarrior): 12 s, every later cast 1.4 x primary x (1 + 1% per
        Mastery)."""
        rep = _report(_engine("tidewarrior", "myrmidon", 5), ["I0QU"])
        until, n = -1.0, 0
        for at, name in rep["actions"]:
            n += at < until
            if name == "Serpentine Fury":
                until = at + 12.0
        st = rep["stats"]
        self.assertGreater(n, 3)
        self.assertAlmostEqual(self.src(rep, "C"), n * 1.40 * st["str"] * (1.0 + 0.01 * st["mastery"]) * ARMOR, places=6)

    def test_arc_striking(self) -> None:
        """Attacks shorten the cooldown of the Q: more Tidal Strikes and Toxic Sacks; - 0.25 s - 8% of the rest per attack."""
        for hero, spec, q in (("tidewarrior", "myrmidon", "Tidal Strike"), ("berserker", "headhunter", "Toxic Sack")):
            count = lambda e, g=("I0EN",), items=(): sum(n == q for _t, n in _report(e, items, (), g)["actions"])
            e = _engine(hero, spec, 5)
            off = _engine(hero, spec, 5, ("(0.25 + 0.08 * left)", "(0.0 * left)"))
            self.assertGreater(count(e), count(e, ()), hero)
            self.assertEqual(count(off), count(off, ()), hero)
            self.assertGreaterEqual(count(e, ("I0EN",), ["I02T"]), count(e, (), ["I02T"]), hero)

    def test_glyph_of_renewal(self) -> None:
        """40% x Luck per cast: 40 + 1.3 x primary Healing Type, stored by Bloodlord's Regalia."""
        e = _engine("tidewarrior", "myrmidon", 5)
        blood = lambda g: next(v for k, v in _report(e, ["I05V"], (), g)["sources"].items() if "Bloodlord" in k)
        self.assertGreater(blood(["I0H4"]), blood([]) * 1.05)

    def test_hellfire_in_every_class(self) -> None:
        """Every 1.25 s 3 + 3 x level to each of five dummies x 0.5, armour, no type: 24 ticks, 60 DPS."""
        import importlib

        from farm.hybrid.test_fixtures import ENGINES

        for hero, (_n, modname, _c) in ENGINES.items():
            e = _engine(hero, list(importlib.import_module(modname).SPECS)[0], 5)
            gain = _report(e, (), (), ["I0H3"])["dps"] - _report(e)["dps"]
            self.assertGreater(gain, 55.0, hero)  # Rogue: not in Stealth
            self.assertLess(gain, 150.0, hero)

    def test_timed_buffs_start_from_the_final_sheet(self) -> None:
        """Primalist Ring's Physical Type comes after inc_sheet_ex: a timed buff must not drop it."""
        edit = ("  r->x_base = 0;  /* taken again", "  r->x_base = 1;  /* taken again")
        items = ["I0P3", "I07K", "I0T1"]
        a, b = (self.src(_report(_engine("tidewarrior", "myrmidon", 5, x), items), "P") for x in ((), edit))
        self.assertGreater(a, 1.02 * b)

    def test_darkflayer_timer(self) -> None:
        """2 x DCS at most once per 0.2 s, whatever the number of hits: 5 procs a second is the ceiling."""
        rep = _report(_engine("berserker", "headhunter", 5), ["I0GJ", "I00J", "I07O", "I065"], (), ["I0EN"], luck=20)
        st = rep["stats"]
        crit = 1.0 + min(1.0, st["crit"] * (1.0 + st["luck"]) / 100.0) * (1.0 + st["rating"] + 1.0)
        dcs = 30.0 + 0.75 * st["agi"] + st["damage"] + 0.01 * st["hp"]
        self.assertLess(self.src(rep, "R"), 150 * 2.0 * dcs * crit * 1.6)

    def test_paladin_hammers_stun_with_judgement_only(self) -> None:
        e = _engine("paladin", "retribution", 5)
        extra = lambda t: self.src(_report(e, ["I0E4"], t), "A")
        self.assertEqual(extra(()), 0.0)
        self.assertGreater(extra(("I0OS",)), 0.0)

    def test_dark_evangelism(self) -> None:
        """Heals of the Priest on himself: 8% x Luck a charge, Mind Spike + 10% each."""
        e = _engine("priest", "shadow", 5)
        a, b = (_report(e, (), t)["sources"]["Mind Spike"] for t in ((), ("I0PT",)))
        self.assertGreater(b, a)
        self.assertLess(b, 1.3 * a)

    def test_enemy_attack_speed_auras_and_curse(self) -> None:
        """Sand Aura 15% and Frost Aura 18% fewer attacks, Oblivion's Edge lets the cursed dummy miss: less for the
        Mok'Nathal Vestment and for what an attack triggers."""
        e = _engine("tidewarrior", "myrmidon", 5)
        base = self.src(_report(e, ["I0NH"]), "S")
        for item in ("I0II", "I08L"):
            self.assertLess(self.src(_report(e, ["I0NH", item]), "S") / base, 0.95, item)

    def test_class_mastery(self) -> None:
        """DamageIncrease + 0.20 for 4 s after the Q: Agility heroes; everyone with Spark of the Titans."""
        for hero, spec, items, more in (("tidewarrior", "myrmidon", [], False), ("tidewarrior", "myrmidon", ["I0VB"], True),
                                        ("berserker", "headhunter", [], True)):
            e = _engine(hero, spec, 5)
            ratio = _report(e, items, (), ["I0HB"])["dps"] / _report(e, items)["dps"]
            self.assertAlmostEqual(ratio, 1.0, delta=0.21)
            self.assertEqual(ratio > 1.02, more, f"{hero} {items} {ratio}")

    def test_sledgehammer_hears_the_class_stuns(self) -> None:
        """100 per stun: every Swipe with Cenarion Guardian's Stave stuns the five dummies."""
        rep = _report(_engine("feral_druid", "savage", 5), ["I0E4", "I0UZ"])
        swipes = sum(n == "Swipe" for _t, n in rep["actions"])
        self.assertAlmostEqual(self.src(rep, "A"), swipes * 5 * 100.0 * ARMOR, places=6)

    def test_a_long_stun_keeps_the_dummies_attacking(self) -> None:
        """Stormwarden's Vigil holds them for 3 s, not for the rest of the fight (the end of the half-second grid)."""
        e = _engine("rogue", "combat", 5)
        a, b = (self.src(_report(e, items), "S") for items in (["I0NH"], ["I0NH", "I094"]))
        self.assertGreater(b, 0.55 * a)

    def test_scenarios(self) -> None:
        """FARM_SCENARIO: Dragonslayer x 1.15 and Stone of Jordan + 0.25 against a boss, the Enhancer Cape x 1.12 moving."""
        import os

        from farm.hybrid.test_fixtures import ENGINES

        out = {}
        for name in ("", "boss", "moving"):
            _CACHE.pop(("tidewarrior", "myrmidon", 1, (), ""), None)
            os.environ["FARM_SCENARIO"] = name
            try:
                out[name] = _report(_engine("tidewarrior", "myrmidon", 1), ["I027", "I0GL", "I0HZ"])["dps"]
            finally:
                os.environ.pop("FARM_SCENARIO")
                _CACHE.pop(("tidewarrior", "myrmidon", 1, (), ""), None)
        self.assertIn("tidewarrior", ENGINES)
        self.assertAlmostEqual(out["moving"] / out[""], 1.12, places=9)
        self.assertGreater(out["boss"] / out[""], 1.15)
        self.assertLess(out["boss"] / out[""], 1.15 * 1.25 + 1e-9)

    def test_ice_cold_builds_do_not_change(self) -> None:
        """No item effect: the ledger has none of the new sources."""
        rep = _report(_engine("tidewarrior", "myrmidon", 5), ["I0BB"])
        self.assertFalse([k for k in rep["sources"] if k.startswith("Предметы:") and rep["sources"][k]])


if __name__ == "__main__":
    unittest.main()
