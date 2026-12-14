# Referee pass checks (14 Dec 2026)

`check_ceiling_counterexample.py` recomputes the time count of the counterexample networks to the
sharp counting ceiling C2′ independently of the study CP and challenge code: a dense matrix
exponential of the joint (state, current) generator with the current window truncated at ±40,
steady start, and midpoint discretisation of the uniform moment (M = 400 to 1600).

    pip install numpy scipy
    python check_ceiling_counterexample.py counterexample-xK-1.json   # T = 1
    python check_ceiling_counterexample.py counterexample-K-1.json    # T = 2

Output (this pass): T = 1, readout (state, K) 1.149681, K alone 1.139682; T = 2, (state, K) 1.153565,
K alone 1.146847; detailed-balance residual 1.4e-14 (Σ = 0); Γ_max = 231.3, activity 63.9.
Both readouts exceed F0 = 1.14218, so C2′ is false. The event ceiling N_Poi(Γ_max T) ≈ 6.4 at T = 1
and the activity conjecture N_Poi(A T) ≈ 3.5 hold with a wide margin.
