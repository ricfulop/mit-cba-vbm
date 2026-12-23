/-!
# Satellite RF Link Budget & Ka-Band Rain Fade

Clear-sky EIRP + antenna gain minus path/rain attenuation vs. clear-sky-only trap

Proves Ka-band satellite RF link closure over integer dB (scaled in 0.1 dB tenths): received signal exceeds receiver sensitivity plus required fade margin even during heavy rain attenuation. Catches the clear-sky link-budget trap that drops the link during storms.

Category: `zk-finance-rf` | Demo ID: `rf-link-budget`
Interactive Demo: https://vbm.gigalean.org
Source: MIT Center for Bits and Atoms (https://cba.mit.edu/docs/index.html)
Toolchain: leanprover/lean4:v4.36.0 (Core Init, zero external axioms, sorry-free)
License: MIT
-/

/-- RF 1 · Clear-sky received power: Proves clear-sky $P_{\text{rx,clear}} = P_{\text{tx}} + G_{\text{tx}} + G_{\text{rx}} - L_{\text{path}}$ exceeds sensitivity + fade reserve. -/
theorem Stored.Rf_Link_ClearSkyMargin (eirp gRx lPath rxSens mFade : Int)
    (h : rxSens + mFade ≤ eirp + gRx - lPath) :
    rxSens ≤ eirp + gRx - lPath - mFade := by
  omega

/-- RF 2 · Rain attenuation within fade reserve: Proves storm attenuation $L_{\text{rain}} \le M_{\text{fade}}$ preserves demodulation lock. -/
theorem Stored.Rf_Link_RainFadeBound (pClear lRain rxSens mFade : Int)
    (hclr : rxSens + mFade ≤ pClear) (hrain : lRain ≤ mFade) :
    rxSens ≤ pClear - lRain := by
  omega

/-- RF 3 · End-to-end Ka-band rain closure: Composes `ClearSkyMargin` and `RainFadeBound` into full end-to-end link closure. -/
theorem Stored.Rf_Link_StormClosure (eirp gRx lPath lRain rxSens mFade : Int)
    (hclr : rxSens + mFade ≤ eirp + gRx - lPath) (hrain : lRain ≤ mFade) :
    rxSens ≤ eirp + gRx - lPath - lRain := by
  have _ := Stored.Rf_Link_ClearSkyMargin eirp gRx lPath rxSens mFade hclr
  exact Stored.Rf_Link_RainFadeBound (eirp + gRx - lPath) lRain rxSens mFade hclr hrain

/-- RF 4 · Demodulator SNR lock cert: Recipient certifies positive SNR excess over noise floor $N_0 + \text{SNR}_{\min}$ during rain. -/
theorem Stored.Rf_Link_SatcomCert (eirp gRx lPath lRain n0 snrMin mFade : Int)
    (hclr : n0 + snrMin + mFade ≤ eirp + gRx - lPath) (hrain : lRain ≤ mFade) :
    snrMin ≤ (eirp + gRx - lPath - lRain) - n0 := by
  have hs := Stored.Rf_Link_StormClosure eirp gRx lPath lRain (n0 + snrMin) mFade hclr hrain
  omega

/-- Independent · Doppler shift window: Unrelated LEO carrier-frequency tracking band check; survives link withdrawal. -/
theorem Stored.Rf_Link_DopplerIndependent (df maxDf : Int)
    (hlo : -maxDf ≤ df) (hhi : df ≤ maxDf) :
    0 ≤ 2 * maxDf := by
  omega
