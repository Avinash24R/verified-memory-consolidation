"""Experimental conditions (C0-C6). `episodes`/`notes` control what is shown at answer time."""

_G = dict(gate=True, provenance=True, contradiction=True, faith=True, regress=True, prune=True)

CONDITIONS = {
    "C0_none":          dict(episodes=False, notes=False, gate=False),
    "C1_episodic":      dict(episodes=True,  notes=False, gate=False),
    "C2_naive":         dict(episodes=False, notes=True,  gate=False),
    "C5_naive_ep":      dict(episodes=True,  notes=True,  gate=False),
    "C3_gated":         dict(episodes=True,  notes=True,  **_G),
    "C4a_no_replay":    dict(episodes=True,  notes=True,  **{**_G, "faith": False, "regress": False}),
    "C4b_no_contra":    dict(episodes=True,  notes=True,  **{**_G, "contradiction": False}),
    "C4c_no_prov":      dict(episodes=True,  notes=True,  **{**_G, "provenance": False}),
    "C4d_faith_only":   dict(episodes=True,  notes=True,  **{**_G, "regress": False}),
    "C4e_regress_only": dict(episodes=True,  notes=True,  **{**_G, "faith": False}),
    "C4f_no_prune":     dict(episodes=True,  notes=True,  **{**_G, "prune": False}),
    "C6_gated_noep":    dict(episodes=False, notes=True,  **_G),
}

MAIN = ["C0_none", "C1_episodic", "C2_naive", "C5_naive_ep", "C3_gated"]
ABLATIONS = ["C4a_no_replay", "C4b_no_contra", "C4c_no_prov", "C4d_faith_only",
             "C4e_regress_only", "C4f_no_prune", "C6_gated_noep"]
