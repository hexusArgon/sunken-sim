"""The hero / spec pairs with an exact OpenCL kernel: all of them.

Every fight of a job (bare scan, talents, glyphs, greedy ESC) runs in float64 on the class's kernel
(farm/hybrid/<hero>_cl.py). There is no other engine, so no opt-in and no opt-out: the old job fields
("backend", "opencl", "fire_backend") are accepted and ignored.
"""
from __future__ import annotations

SPECS = frozenset({
    ("mage", "fire"), ("mage", "frost"), ("mage", "arcane"),
    ("priest", "shadow"), ("priest", "discipline"), ("priest", "holy"),
    ("shaman", "restoration"), ("shaman", "enhancement"), ("shaman", "elemental"),
    ("paladin", "retribution"), ("paladin", "protection"), ("paladin", "holy"),
    ("druid", "restoration"), ("druid", "balance"),  # caster Druid only; feral_druid is another class
    ("berserker", "headhunter"), ("berserker", "poison"), ("berserker", "fury"),
    ("death_knight", "frost"), ("death_knight", "blood"), ("death_knight", "unholy"),
    ("demon_hunter", "havoc"), ("demon_hunter", "vengeance"), ("demon_hunter", "devourer"),
    ("dragon_sentinel", "ruby"), ("dragon_sentinel", "obsidian"), ("dragon_sentinel", "emerald"),
    ("feral_druid", "primal"), ("feral_druid", "guardian"), ("feral_druid", "savage"),
    ("hunter", "marksmanship"), ("hunter", "beast_mastery"), ("hunter", "survival"),
    ("monk", "windwalker"), ("monk", "brewmaster"), ("monk", "mistweaver"),
    ("necromancer", "bone"), ("necromancer", "blood"), ("necromancer", "essence"),
    ("warrior", "protection"), ("warrior", "arms"), ("warrior", "fury"),
    ("rogue", "subtlety"), ("rogue", "combat"),
    ("siren", "sharpshooter"), ("siren", "watershaper"), ("siren", "seagrace"),
    ("tidewarrior", "myrmidon"), ("tidewarrior", "guardian"),
    ("tinker", "engineering"), ("tinker", "demolitions"), ("tinker", "nanotech"),
    ("warlock", "demonology"), ("warlock", "destruction"), ("warlock", "affliction"),
    ("windmaster", "upheaval"), ("windmaster", "storm"), ("windmaster", "combat"),
    ("witch_doctor", "voodoo"), ("witch_doctor", "poison"),
})


def wanted(job: dict) -> bool:
    hero = str(job.get("hero", "")).strip().lower()
    spec = str(job.get("spec", "")).strip().lower()
    return (hero, spec) in SPECS
